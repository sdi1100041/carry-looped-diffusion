"""Diffusion-time conditioning.

Needed by UNIFORM-noise discrete diffusion (UDLM, Schiff et al. ICLR 2025), where
the noise level t is NOT recoverable from the corrupted sequence: a uniformly
corrupted token is an ordinary vocabulary id, so z_t looks like plain (if
incoherent) text, while the UDLM ELBO weights depend strongly on t. Masked
diffusion does not need this -- there t is the observed [MASK] fraction -- which
is why UDLM's own launcher sets time_conditioning=True for `udlm` and False for
`mdlm`.

Design: fixed (parameter-free) sinusoidal featurization of t in [0,1], then ONE
Linear to n_embd, broadcast-added to the token embeddings. Deliberately minimal:
at n_embd=1024, time_freq_dim=256 this is 263,168 params = +0.068% at 370M, so
the uniform runs stay parameter-comparable with the AR/MDM baselines (MDM itself
carries +65,536 from the padded mask rows).
"""

import math

import torch


class TimestepEmbedding(torch.nn.Module):
    def __init__(self, freq_dim: int, n_embd: int):
        super().__init__()
        assert freq_dim % 2 == 0, "freq_dim must be even (sin/cos pairs)"
        self.freq_dim = freq_dim
        self.proj = torch.nn.Linear(freq_dim, n_embd, bias=True)
        # Sinusoidal frequencies over t in [0,1]. Registered as a buffer so it
        # follows device/dtype moves and is not a trainable parameter.
        half = freq_dim // 2
        freqs = torch.exp(-math.log(1000.0) * torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("freqs", freqs, persistent=False)

    def reset_parameters(self) -> None:
        # Zero-init the projection so a freshly initialized model starts exactly
        # at the no-conditioning solution; the signal is learned from there.
        # (Same rationale as scaled-zero init on the out-projections.)
        torch.nn.init.zeros_(self.proj.weight)
        torch.nn.init.zeros_(self.proj.bias)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: [B] in [0,1] -> [B, n_embd]."""
        args = t.float()[:, None] * self.freqs[None, :] * (2.0 * math.pi)
        feats = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.proj(feats.to(self.proj.weight.dtype))
