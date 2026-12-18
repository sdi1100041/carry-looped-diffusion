"""
Unified Flash Attention interface with automatic FA3/SDPA switching.

Exports `flash_attn` module that matches the FA3 API exactly, but falls back
to PyTorch SDPA on non-Hopper GPUs (including Blackwell), MPS, and CPU.

Usage (drop-in replacement for FA3):
    from parcae_lm.attention_backends.flash_attention import flash_attn

    # Training (no KV cache)
    y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)

    # Inference (with KV cache)
    y = flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, ...)
"""
import torch
import torch.nn.functional as F
from types import SimpleNamespace


# =============================================================================
# Detection: Try to load FA3 on Hopper+ GPUs
# =============================================================================
def _load_flash_attention_3():
    """Try to load Flash Attention 3 (requires Hopper GPU, sm90)."""
    if not torch.cuda.is_available():
        return None
    try:
        major, _ = torch.cuda.get_device_capability()
        # FA3 kernels are compiled for Hopper (sm90) only
        # Ada (sm89), Blackwell (sm100) need SDPA fallback until FA3 is recompiled
        if major != 9:
            return None
        import os
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        from kernels import get_kernel
        return get_kernel('varunneal/flash-attention-3').flash_attn_interface
    except Exception:
        return None


_fa3 = _load_flash_attention_3()
HAS_FA3 = _fa3 is not None

# Override for testing: set to 'fa3', 'sdpa', or None (auto)
_override_impl = None


def _use_fa3():
    """Determine whether to use FA3 based on availability and override."""
    if _override_impl == 'fa3':
        assert HAS_FA3, "Cannot override to FA3: not available on this hardware"
        return True
    if _override_impl == 'sdpa':
        return False
    return HAS_FA3  # auto


# =============================================================================
# SDPA helpers
# =============================================================================
def _sdpa_attention(q, k, v, window_size, enable_gqa, key_padding_mask=None, causal=True):
    """
    SDPA attention with sliding window support.
    q, k, v are (B, H, T, D) format.
    key_padding_mask: optional bool (B, Tk), True = real token, False = padding.
    Enables left-padded batched inference; padded KEYS are excluded everywhere.
    Padded query rows keep their own (diagonal) position open so no attention row
    is fully masked (avoids NaN); their outputs are garbage but, since padding is
    masked as keys, they can never contaminate real positions.
    causal=False gives full bidirectional attention (masked-diffusion LMs).
    """
    if enable_gqa and key_padding_mask is not None:
        # GQA + an explicit mask: the flash kernel takes no mask and the mem-efficient kernel
        # rejects unequal head counts, so SDPA would fall back to the fp32 math kernel (~2 fp32
        # B x H x Tq x Tk score tensors: ~66 GiB at 128 x 2048 for gpt-smollm-360m evals).
        # Expanding K/V exactly as enable_gqa does (repeat_interleave over heads) is the same
        # attention and keeps mem-efficient eligible. Never taken when kv heads == heads.
        n_rep = q.size(1) // k.size(1)
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)
        enable_gqa = False

    Tq = q.size(2)
    Tk = k.size(2)
    window = window_size[0]

    if not causal:
        assert window < 0, "sliding window not supported for bidirectional attention"
        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = key_padding_mask.to(device=q.device, dtype=torch.bool)[:, None, None, :]
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, enable_gqa=enable_gqa)

    if key_padding_mask is not None:
        device = q.device
        kpm = key_padding_mask.to(device=device, dtype=torch.bool)
        if Tq == 1:
            # single-token decode: the (real) current token attends to all real keys
            attn_mask = kpm[:, None, None, :]
            if 0 <= window < Tk:
                col_idx = torch.arange(Tk, device=device)
                attn_mask = attn_mask & (((Tk - 1) - col_idx) <= window)[None, None, None, :]
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, enable_gqa=enable_gqa)
        row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
        col_idx = torch.arange(Tk, device=device).unsqueeze(0)
        mask2d = col_idx <= row_idx
        if 0 <= window < Tk:
            mask2d = mask2d & ((row_idx - col_idx) <= window)
        m = mask2d.unsqueeze(0) & kpm[:, None, :]
        m = m | (col_idx == row_idx).unsqueeze(0)  # keep diagonal open (see docstring)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=m.unsqueeze(1), enable_gqa=enable_gqa)

    # Full context, same length
    if (window < 0 or window >= Tq) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)

    # Single token generation
    if Tq == 1:
        if window >= 0 and window < Tk:
            # window is "left" tokens we need to include (window + 1) keys total
            start = max(0, Tk - (window + 1))
            k = k[:, :, start:, :]
            v = v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)

    # Need explicit mask for sliding window/chunk inference
    device = q.device
    # For chunk inference (Tq != Tk), is_causal is not aligned to cache position => build an explicit bool mask
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    mask = col_idx <= row_idx

    # sliding window (left)
    if window >= 0 and window < Tk:
        mask = mask & ((row_idx - col_idx) <= window)
    
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)


# =============================================================================
# Public API: Same interface as FA3
# =============================================================================
def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1), key_padding_mask=None):
    """
    Flash Attention for training (no KV cache).

    Args:
        q, k, v: Tensors of shape (B, T, H, D)
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.
        key_padding_mask: optional bool (B, Tk), True = real token. When given,
            the explicit-mask SDPA path is used (FA3 cannot take arbitrary
            masks) and causal masking is always applied.

    Returns:
        Output tensor of shape (B, T, H, D)
    """
    if key_padding_mask is None and _use_fa3():
        return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)

    # SDPA fallback: transpose (B, T, H, D) -> (B, H, T, D)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    y = _sdpa_attention(q, k, v, window_size, enable_gqa, key_padding_mask=key_padding_mask,
                        causal=causal)
    return y.transpose(1, 2)  # back to (B, T, H, D)


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None,
                            causal=False, window_size=(-1, -1), key_padding_mask=None):
    """
    Flash Attention with KV cache for inference.

    FA3 updates k_cache/v_cache in-place. Our SDPA fallback does the same.

    Args:
        q: Queries, shape (B, T_new, H, D)
        k_cache, v_cache: Pre-allocated cache tensors, shape (B, T_max, H_kv, D)
        k, v: New keys/values to insert, shape (B, T_new, H_kv, D)
        cache_seqlens: Current position in cache, shape (B,) int32
        causal: Whether to use causal masking
        window_size: (left, right) sliding window. -1 means unlimited.

    Returns:
        Output tensor of shape (B, T_new, H, D)
    """
    if key_padding_mask is None and _use_fa3():
        return _fa3.flash_attn_with_kvcache(
            q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens,
            causal=causal, window_size=window_size
        )

    # SDPA fallback: manually manage KV cache.
    # key_padding_mask (bool, (B, pos+T_new), True = real) enables left-padded
    # batched inference; positions stay uniform across rows (all rows padded to
    # the same length), so the uniform cache_seqlens assumption still holds.
    B, T_new, H, D = q.shape
    pos = cache_seqlens[0].item()  # assume uniform position across batch

    # Insert new k, v into cache (in-place, matching FA3 behavior)
    if k is not None and v is not None:
        k_cache[:, pos:pos+T_new, :, :] = k
        v_cache[:, pos:pos+T_new, :, :] = v

    # Get full cache up to current position + new tokens
    end_pos = pos + T_new
    k_full = k_cache[:, :end_pos, :, :]
    v_full = v_cache[:, :end_pos, :, :]

    # Transpose to SDPA layout: (B, T, H, D) -> (B, H, T, D)
    q_sdpa = q.transpose(1, 2)
    k_sdpa = k_full.transpose(1, 2)
    v_sdpa = v_full.transpose(1, 2)

    enable_gqa = q_sdpa.size(1) != k_sdpa.size(1)
    if key_padding_mask is not None:
        assert key_padding_mask.shape[1] == end_pos, \
            f"key_padding_mask covers {key_padding_mask.shape[1]} keys, cache has {end_pos}"
    y_sdpa = _sdpa_attention(q_sdpa, k_sdpa, v_sdpa, window_size, enable_gqa,
                             key_padding_mask=key_padding_mask, causal=causal)

    return y_sdpa.transpose(1, 2)  # back to (B, T, H, D)


# =============================================================================
# Export: flash_attn module interface (drop-in replacement for FA3)
# =============================================================================
flash_attn = SimpleNamespace(
    flash_attn_func=flash_attn_func,
    flash_attn_with_kvcache=flash_attn_with_kvcache,
)



