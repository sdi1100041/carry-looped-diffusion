"""
Loop-level hyper-connections for Parcae.

Background
----------
Hyper-Connections (arXiv:2409.19606) and mHC (arXiv:2512.24880) replace the
single residual stream ``x = x + f(x)`` with ``n`` parallel streams and learned
mixing.  Hyperloop Transformers (arXiv:2604.21254) showed that in a *looped*
model the best place to apply them is once per loop iteration rather than once
per sublayer -- which is 7-40x cheaper in wall-clock (their measurement: -1..-5%
throughput at loop level vs -35..-40% for naive layer-level mHC) because the
cost of HC is memory I/O on the widened stream, not FLOPs.

Parcae's recurrence is already a diagonal linear time-invariant system over the
residual stream:

    x_{t+1} = CoreBlocks( exp(-dt*A) (*) x_t + dt * (e B^T) )

This module generalises the *carry* term of that recurrence from one stream to
``n``, and makes it input-dependent.  One loop iteration becomes:

    h_pre, h_post, H_res = coeffs(X)              # X : [B, T, n, D]
    x_in = sum_i h_pre[i] * X[i]                  # read   -> [B, T, D]
    y    = CoreBlocks(inject(x_in, e))            # loop body, unchanged
    X[j] = (H_res X)[j] + h_post[j] * y           # write

Parcae's ``DiagonalInjection`` is deliberately left untouched inside the loop
body, so the spectral constraint the Parcae paper relies on for stability is
preserved exactly.

Initialisation -- exact equivalence to the baseline
---------------------------------------------------
All three coefficient families are gated by a learnable scalar ``alpha`` and are
parameterised so that ``alpha = 0`` gives

    h_pre = 1/n  (softmax of zeros),   h_post = 1,   H_res = 0

Every stream is initialised to the *same* tensor (see ``Parcae.initialize_state``),
so ``x_in = mean_i X[i] = X[0]`` and ``X[j] <- y`` for every j.  The recurrence
is then bit-for-bit Parcae's.  ``tests/test_arch_variants.py`` asserts this.

This is a deliberate departure from the reference implementations.  Nanbeige's
``modeling_nanbeige.py`` initialises the gate biases to +-20, which makes h_pre a
hard one-hot -- but sigma'(20) = 2.06e-9 and the Sinkhorn off-diagonals are
exp(-40) ~ 4e-18, so the h_pre and H_res branches are gradient-dead and only the
write gate ever trains.  Scalar gating gives the same identity at init with
healthy gradients everywhere, and it makes the equivalence test exact rather
than approximate.

Optimizer routing
-----------------
``recpre/optim/muon_adamw.py:get_muon_param_groups`` routes by NAME substring.
Every parameter here lives under a module named ``hyper`` and every projection
is called ``*_proj``; ``'hyper'`` is registered in that function's AdamW pattern
list so these small matrices never reach Muon (Newton-Schulz orthogonalisation
of a [n*D, 3n] matrix with 12-16 columns is meaningless).
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


def _rms_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    """Parameter-free RMS norm, computed in fp32 and cast back."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def sinkhorn_knopp(logits: Tensor, iterations: int, eps: float = 1e-6) -> Tensor:
    """
    Project onto the Birkhoff polytope (doubly stochastic matrices), in LOG SPACE.

    ``logits`` is [..., n, n]. We alternate column and row normalisation and finish
    with ROWS, so the row margin is the exact one -- which is what the consumer
    needs: ``write`` computes ``out_i = sum_j H[i,j] x_j``, contracting over the
    row of H. (Nanbeige's reference normalises dim=-1 then dim=-2, making COLUMNS
    exact, then applies the matrix contracting over rows; that margin order is
    wrong for how the matrix is used.)

    WHY LOG SPACE: the obvious implementation iterates
    ``m = m / m.sum(dim).clamp(min=eps)`` on ``m = exp(logits - max)``. That is what
    this function did on 2026-08-18, and it produced NON-FINITE GRADIENTS on
    essentially every step of run 1399777 (42,604 non-finite events). Because the
    training configs set ``skip_nonfinite_grads: True``, every update was silently
    discarded: the model froze after ~1.5k steps, val loss sat at exactly 6.0611
    for all 42 evaluations, and the job still exited COMPLETED. The failure mode is
    underflow -- ``exp`` of a large-negative logit rounds to 0, the row/column sum
    hits the ``clamp`` floor, and the backward divides by ~1e-6.

    logsumexp has none of that: no division, no clamp, no underflow, and the
    gradient is bounded. ``eps`` is retained for signature compatibility.
    """
    log_m = logits - logits.amax(dim=(-2, -1), keepdim=True)
    for _ in range(iterations):
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)  # columns
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)  # rows (exact)
    return log_m.exp()


class StepConditioning(nn.Module):
    """
    Featurises the loop index as a *continuous* normalised time t = step/total.

    Parcae samples the recurrence count per sequence from a Poisson, and
    evaluates at loop counts it never trained on, so a per-index parameter list
    is not available to us -- and would in any case desynchronise DDP, which
    runs with ``find_unused_parameters=True`` and non-lockstep sampling so
    different ranks execute different numbers of iterations.  Conditioning on
    normalised time is r-agnostic and keeps every parameter always-used.

    Zero-initialised, so it contributes nothing at step 0 of training while
    still receiving gradient.
    """

    def __init__(self, out_dim: int, n_freq: int = 8):
        super().__init__()
        self.n_freq = n_freq
        self.register_buffer("freqs", math.pi * (2.0 ** torch.arange(n_freq, dtype=torch.float32)), persistent=False)
        self.cond_proj = nn.Linear(2 * n_freq + 2, out_dim, bias=False)
        nn.init.zeros_(self.cond_proj.weight)
        self.cond_proj.weight._no_weight_decay = True

    def forward(self, step: Tensor, total_steps: Tensor) -> Tensor:
        t = (step.float() + 0.5) / total_steps.float().clamp(min=1.0)
        ang = t.reshape(1) * self.freqs
        feat = torch.cat([ang.sin(), ang.cos(), t.reshape(1), total_steps.float().reshape(1).reciprocal()])
        return self.cond_proj(feat)  # [out_dim]


class LoopHyperConnection(nn.Module):
    """
    n-stream hyper-connection applied once per Parcae loop iteration.

    res_mode:
      'diagonal' -- H_res = diag(gamma), gamma in (0, alpha_res)^n.  This is the
                    direct n-stream generalisation of Parcae's own diagonal
                    decay and is the variant Hyperloop found best (their
                    Table 6: dynamic diagonal 14.40 vs Sinkhorn 14.59 vs
                    identity 14.61 -- though that table is from the mistuned
                    regime their Appendix C invalidates, so we re-test it).
      'sinkhorn' -- H_res doubly stochastic via Sinkhorn-Knopp.  Literal mHC.
      'identity' -- H_res = alpha_res * I, one scalar.  Cheapest control.
    """

    def __init__(
        self,
        n_streams: int,
        dim: int,
        res_mode: str = "diagonal",
        alpha_init: float = 0.0,
        sinkhorn_iterations: int = 20,
        res_nonneg: bool = False,
        stream_bias_init: float = 0.0,
        step_conditioning: bool = False,
        n_freq: int = 8,
    ) -> None:
        super().__init__()
        assert n_streams >= 1, "n_streams must be >= 1"
        assert res_mode in ("diagonal", "sinkhorn", "identity"), res_mode
        self.n = n_streams
        self.dim = dim
        self.res_mode = res_mode
        self.sinkhorn_iterations = sinkhorn_iterations
        self.res_nonneg = res_nonneg

        n = n_streams
        self.n_res = n if res_mode == "diagonal" else (n * n if res_mode == "sinkhorn" else 0)
        self.out_dim = 2 * n + self.n_res

        # One projection reading the whole expanded stream, as in mHC (so that
        # stream i's coefficients see every stream, not just itself).
        self.mix_proj = nn.Linear(n * dim, self.out_dim, bias=False)
        nn.init.normal_(self.mix_proj.weight, std=(n * dim) ** -0.5)
        self.mix_proj.weight._no_weight_decay = True

        # Scalar gates. alpha_init = 0 => exact reduction to the baseline.
        self.alpha_pre = nn.Parameter(torch.full((1,), float(alpha_init)))
        self.alpha_post = nn.Parameter(torch.full((1,), float(alpha_init)))
        self.alpha_res = nn.Parameter(torch.full((1,), float(alpha_init)))
        for p in (self.alpha_pre, self.alpha_post, self.alpha_res):
            p._no_weight_decay = True

        # SYMMETRY BREAKING. All n streams are initialised identically (that is what
        # makes the alpha=0 reduction exact), and the update is near-symmetric under
        # permutation of the stream index, so nothing separates them: measured on the
        # 2026-08-18 panel, pairwise stream cosine stayed at 0.9999-1.0000 for all 8
        # iterations and the across-stream spread fell to 0.00000 (hc-identity). The
        # expanded stream was therefore never used -- HC degenerated into a scalar gate,
        # which is why n=2/4, identity/diagonal and alpha 0/0.01 were indistinguishable.
        #
        # Nanbeige breaks this with a one-hot h_pre keyed on layer_idx % n; that device
        # is unavailable to a single loop-level module (there is no layer index to
        # stagger over) and its +-20 bias is gradient-dead anyway. Instead give the
        # coefficient logits a learned PER-STREAM bias with a small random init: the
        # streams differ from step 0, the perturbation is O(stream_bias_init), and the
        # bias keeps receiving gradient. stream_bias_init = 0.0 reproduces the old
        # (degenerate) behaviour exactly.
        self.stream_bias = None
        if stream_bias_init > 0:
            b = torch.randn(self.out_dim) * stream_bias_init
            self.stream_bias = nn.Parameter(b)
            self.stream_bias._no_weight_decay = True

        self.step_cond = StepConditioning(self.out_dim, n_freq=n_freq) if step_conditioning else None

        self.monitoring = False
        self.latest_metrics: dict = {}

    def extra_repr(self) -> str:
        return f"n_streams={self.n}, dim={self.dim}, res_mode={self.res_mode}, step_cond={self.step_cond is not None}"

    def _coeffs(self, X: Tensor, step: Optional[Tensor], total_steps: Optional[Tensor]):
        """X: [B, T, n, D] -> h_pre [B,T,n], h_post [B,T,n], H_res [B,T,n] or [B,T,n,n] or None."""
        B, T, n, D = X.shape
        feat = _rms_norm(X.reshape(B, T, n * D))
        logits = self.mix_proj(feat).float()  # [B, T, out_dim]
        if self.stream_bias is not None:
            logits = logits + self.stream_bias.float().view(1, 1, -1)
        if self.step_cond is not None and step is not None and total_steps is not None:
            logits = logits + self.step_cond(step, total_steps).float().view(1, 1, -1)

        pre_l, post_l = logits[..., :n], logits[..., n : 2 * n]
        # softmax of (alpha * logits): alpha = 0 -> exactly uniform 1/n
        h_pre = torch.softmax(self.alpha_pre.float() * pre_l, dim=-1)
        # 1 + alpha * tanh: alpha = 0 -> exactly 1
        h_post = 1.0 + self.alpha_post.float() * torch.tanh(post_l)

        # The carry coefficient must not be allowed to go NEGATIVE. Parcae's own
        # decay is exp(-dt*A) in (0,1); mHC constrains H_res doubly stochastic;
        # Hyperloop's diagonal is sigmoid-bounded to (0,1). Gating with a SIGNED
        # scalar (res_nonneg=False, the 2026-08-18 panel) admits a regime none of
        # them allow, and all five HC arms in that panel converged to it
        # (alpha_res -0.09 .. -0.48), i.e. an alternating-sign carry that cancels
        # across iterations instead of integrating -- the suspected cause of their
        # flat accuracy-vs-depth curve. res_nonneg=True takes |alpha_res|, which
        # keeps the 0-at-init property and the gradient while forbidding sign flips.
        a_res = self.alpha_res.float().abs() if self.res_nonneg else self.alpha_res.float()
        if self.res_mode == "identity":
            # H_res = alpha_res * I: a single learnable scalar carry, 0 at init.
            H_res = a_res.view(1, 1, 1).expand(B, T, n)
        elif self.res_mode == "diagonal":
            H_res = a_res * torch.sigmoid(logits[..., 2 * n :])  # [B,T,n], 0 at init
        else:  # sinkhorn
            res_l = logits[..., 2 * n :].reshape(B, T, n, n)
            H_res = a_res * sinkhorn_knopp(res_l, self.sinkhorn_iterations)  # [B,T,n,n]

        if self.monitoring:
            with torch.no_grad():
                self.latest_metrics = {
                    "hc/alpha_pre": self.alpha_pre.detach().float().mean(),
                    "hc/alpha_post": self.alpha_post.detach().float().mean(),
                    "hc/alpha_res": self.alpha_res.detach().float().mean(),
                    "hc/h_pre_max": h_pre.detach().amax(),
                    "hc/h_post_mean": h_post.detach().mean(),
                    "hc/H_res_mean": H_res.detach().mean(),
                }
        return h_pre.to(X.dtype), h_post.to(X.dtype), H_res.to(X.dtype)

    def read(self, X: Tensor, step: Optional[Tensor] = None, total_steps: Optional[Tensor] = None):
        """[B,T,n,D] -> x_in [B,T,D], plus the write-side coefficients to reuse."""
        h_pre, h_post, H_res = self._coeffs(X, step, total_steps)
        x_in = torch.einsum("btn,btnd->btd", h_pre, X)
        return x_in, (h_post, H_res)

    def write(self, X: Tensor, y: Tensor, coeffs) -> Tensor:
        """X: [B,T,n,D], y: [B,T,D] -> [B,T,n,D]."""
        h_post, H_res = coeffs
        if self.res_mode == "sinkhorn":
            carried = torch.einsum("btij,btjd->btid", H_res, X)
        else:
            carried = H_res.unsqueeze(-1) * X
        return carried + h_post.unsqueeze(-1) * y.unsqueeze(2)

    @staticmethod
    def expand(x: Tensor, n_streams: int) -> Tensor:
        """[B,T,D] -> [B,T,n,D] by replication (all streams identical at entry)."""
        return x.unsqueeze(2).expand(x.shape[0], x.shape[1], n_streams, x.shape[2]).contiguous()

    @staticmethod
    def contract(X: Tensor) -> Tensor:
        """[B,T,n,D] -> [B,T,D] by mean, matching HC/mHC/Hyperloop's exit rule."""
        return X.mean(dim=2)
