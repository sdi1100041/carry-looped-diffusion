import math
import torch
from torch import Tensor
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from parcae_lm.models.config import AnyConfig

from parcae_lm.modules.utils import apply_rotary_emb_complex_like
from parcae_lm.attention_backends import flash_attn


def norm(x: Tensor) -> Tensor:
    """Purely functional rmsnorm with no learnable params."""
    return torch.nn.functional.rms_norm(x, (x.size(-1),))


def has_ve(layer_idx: int, n_layer: int) -> bool:
    """Returns True if layer should have Value Embedding (alternating, last layer always included)."""
    return layer_idx % 2 == (n_layer - 1) % 2


def depth_mix_values(
    q: Tensor, k: Tensor, v: Tensor, anchors: list, uniform: bool = False
) -> Tensor:
    """
    Depth attention (arXiv:2606.05014): mix VALUE states across depth before the
    ordinary token-axis attention runs.

    For every (token, kv-group) the current query scores the keys of a set of
    earlier-depth anchors plus the current layer's own key, softmaxes over the
    DEPTH axis, and returns the correspondingly weighted mixture of values.
    Keys are left untouched -- the paper's ablation has value-only 2.2115,
    key+value 2.2198, key-only 2.2354 vs vanilla 2.2348, i.e. mixing keys
    destroys the gain.

    Adds no parameters. `uniform=True` replaces the softmax with a flat average,
    which is the paper's Table-5 control (it already captures ~84% of the gain,
    so it is the cheap way to test whether adaptivity is doing any work here).

    Shapes: q [B,T,H,hd]; k, v [B,T,Hkv,hd]; anchors is a list of (k_d, v_d)
    each shaped like k/v. Returns v-like [B,T,Hkv,hd].
    """
    if not anchors:
        return v
    ks = torch.stack([a[0] for a in anchors] + [k], dim=0)  # [D+1,B,T,Hkv,hd]
    vs = torch.stack([a[1] for a in anchors] + [v], dim=0)
    if uniform:
        return vs.mean(dim=0).to(v.dtype)
    n_kv = k.shape[2]
    if q.shape[2] != n_kv:  # GQA: average the query heads inside each kv group
        B, T, H, hd = q.shape
        q = q.view(B, T, n_kv, H // n_kv, hd).mean(dim=3)
    # einsum rather than (p.unsqueeze(-1) * vs).sum(0): the latter materialises
    # a [D+1,B,T,Hkv,hd] product per site (~0.6 GB at 370M shapes) and saves it
    # for backward. Softmax in fp32 for stability.
    logits = torch.einsum("dbthc,bthc->dbth", ks.float(), q.float()) * (q.shape[-1] ** -0.5)
    probs = torch.softmax(logits, dim=0).to(vs.dtype)
    return torch.einsum("dbth,dbthc->bthc", probs, vs)


class CausalSelfAttention(torch.nn.Module):
    def __init__(self, config: "AnyConfig", layer_id: int) -> None:
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.n_head = config.num_attention_heads
        self.n_kv_head = config.num_key_value_heads
        self.head_dim = config.n_embd // self.n_head
        self.n_rep = self.n_head // self.n_kv_head

        assert config.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0

        self.c_q = config.Linear(config.n_embd, self.n_head * self.head_dim, bias=config.bias, init_method=config.init.fn("q", layer_id))
        self.c_k = config.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=config.bias, init_method=config.init.fn("k", layer_id))
        self.c_v = config.Linear(config.n_embd, self.n_kv_head * self.head_dim, bias=config.bias, init_method=config.init.fn("v", layer_id))
        self.c_proj = config.Linear(config.n_embd, config.n_embd, bias=config.bias, init_method=config.init.fn("out_attn", layer_id))

        if config.qk_bias:
            self.qk_bias = torch.nn.Parameter(torch.zeros(2, 1, self.n_head, self.head_dim))
        self.ve_gate_channels = 32
        self.ve_gate = (
            torch.nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False)
            if getattr(config, "use_value_embeds", True) and has_ve(layer_id, config.n_layer) else None
        )
        self.monitoring = False
        self.latest_metrics = {}

    def forward(
        self,
        x: Tensor,
        freqs_cis: Tensor,
        mask: Optional[Tensor] = None,
        **kwargs,
    ) -> Tensor:
        B, T, C = x.size()

        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        ve = kwargs.get("ve")
        if ve is not None and self.ve_gate is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))  # (B, T, n_kv_head), range (0, 2)
            v = v + gate.unsqueeze(-1) * ve
        if self.config.clip_qkv is not None:
            q = q.clamp(min=-self.config.clip_qkv, max=self.config.clip_qkv)
            k = k.clamp(min=-self.config.clip_qkv, max=self.config.clip_qkv)
            v = v.clamp(min=-self.config.clip_qkv, max=self.config.clip_qkv)
        if self.config.qk_bias:
            q_bias, k_bias = self.qk_bias.split(1, dim=0)
            q = (q + q_bias).to(q.dtype)
            k = (k + k_bias).to(q.dtype)
        if self.config.rope_settings.use_rope:
            q, k = apply_rotary_emb_complex_like(q, k, freqs_cis=freqs_cis)
        if self.config.qk_norm:
            q, k = norm(q), norm(k)

        # --- depth attention -------------------------------------------------
        # Applied on the SAME q/k that token attention will use, i.e. after RoPE
        # and after qk_norm. (The reference implementation norms before RoPE;
        # using a different q/k space here than the one the anchors were stored
        # in would make the depth logits meaningless.)
        depth = kwargs.get("depth_anchors")
        if depth is not None:
            v = depth_mix_values(q, k, v, depth.anchors, uniform=depth.uniform)
            depth.maybe_capture(self.layer_id, k, v)

        window_size = kwargs.get("window_size", (-1, -1))
        kv_cache = kwargs.get("kv_cache")
        past_key_values = kwargs.get("past_key_values")
        step_idx = kwargs.get("step_idx")

        if kv_cache is not None:
            k_cache, v_cache = kv_cache.get_layer_cache(self.layer_id)
            # mask, if given, is a bool key-padding mask (B, T_keys_total): True = real
            y = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache,
                k=k, v=v,
                cache_seqlens=kv_cache.cache_seqlens,
                causal=self.config.causal,
                window_size=window_size,
                key_padding_mask=mask,
            )
            if self.layer_id == kv_cache.n_layers - 1:
                kv_cache.advance(T)
        elif past_key_values is not None and step_idx is not None:
            # ParcaeDynamicCache: cache expects (B, H, S, D) layout
            k_for_cache = k.transpose(1, 2)
            v_for_cache = v.transpose(1, 2)
            k_cached, v_cached = past_key_values.update(k_for_cache, v_for_cache, step_idx)
            k_full = k_cached.transpose(1, 2)
            v_full = v_cached.transpose(1, 2)
            # mask, if given, is a bool key-padding mask (B, T_keys_total): True = real
            y = flash_attn.flash_attn_func(q, k_full, v_full, causal=self.config.causal, window_size=window_size,
                                           key_padding_mask=mask)
        else:
            y = flash_attn.flash_attn_func(q, k, v, causal=self.config.causal, window_size=window_size,
                                           key_padding_mask=mask)

        y = y.contiguous().view(B, T, C)
        return self.c_proj(y)

    @staticmethod
    def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
        """Repeat K/V heads for GQA: torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
        if n_rep == 1:
            return x
        B, T, H, D = x.shape
        return x.unsqueeze(3).expand(B, T, H, n_rep, D).reshape(B, T, H * n_rep, D)

    @torch.no_grad()
    def monitor_layer(self, q, k, mask):
        """Casting metric computations into low precision because fusion op can be unreliable"""
        S = q.shape[1]
        if mask is None:
            attn_mask_tril = torch.ones([S, S], dtype=torch.bool, device=q.device).tril()
            attn_mask = torch.zeros_like(attn_mask_tril).to(q)
            attn_mask = attn_mask_tril.masked_fill(~attn_mask_tril, -10000)
        else:
            attn_mask = mask
        q = q.half().transpose(1, 2)  # (B, nh, S, hs)
        k = k.half().transpose(1, 2)
        A = ((q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)) + attn_mask).half()
        max_attn_logit = A.max()
        A = torch.softmax(A, dim=-1)  # overwrite A immediately
        if self.config.center_attention:
            A = A + torch.eye(S, device=A.device, dtype=A.dtype)[None, None, :, :]
        if self.config.debias_attention:
            mask_matrix = torch.ones([S, S], dtype=torch.bool, device=q.device).tril()
            A = A - mask_matrix / mask_matrix.sum(dim=1, keepdim=True)
        attn_entropy = 1 / S * torch.where(A > 0, -A.float() * A.float().log(), 0).sum(dim=-1).sum(dim=-1).mean()
        metrics = {f"attn_entropy_{self.layer_id}": attn_entropy, f"max_attn_logit_{self.layer_id}": max_attn_logit}
        self.latest_metrics = metrics  # will be picked up from monitoring caller
