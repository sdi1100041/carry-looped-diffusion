"""Relay / Loopholing cross-step carry — the shared math for BOTH train and eval.

Mirrors eval/rcd.py's discipline (one-shot context, install/uninstall, telemetry helper) so
the training launcher and the eval driver cannot drift apart.

THE MECHANISM (Relay, arXiv 2605.22967 §3.2 Eq.2 + App. A.1.2; Loopholing/LDDM 2510.19304).
Carry the previous denoising step's TERMINAL HIDDEN STATE and add it to the token embedding
of the next step, through an affine LayerNorm:

    delta_t = LN_relay(h_{t+1})                         # gamma, beta learned; zero-init
    x       = Embed(x_t) + delta_t                      # ADDITIVE, before layer 0
    h_0     = 0                                         # cold start: step 1 is a vanilla step

Two things separate it from RCD (2601.22954), and both matter here:

  * RCD carries a SOFT TOKEN (a probability-weighted mixture of input-embedding rows) and
    blends it CONVEXLY into the [MASK] embedding, e~ = (1-a)E(x) + a*Delta. Relay carries the
    model's own ACTIVATION and ADDS it. Nothing is replaced, so no embedding is erased.
  * **Relay is norm-controlled by construction.** After an affine LayerNorm the output norm is
    set by gamma alone, independent of ||h||:
        ||LN(h)|| = sqrt(d) * rms(gamma) = sqrt(1536) * rms(gamma) = 39.19 * rms(gamma)
    At gamma=1 that is 0.892x a mean real embedding row (43.9165) and 0.433x ||E([MASK])||
    (90.6280). That is the SAME regime our RCD `softnorm` arm found optimal (ratio 1.0), and it
    is why the 120x/429x scale mismatch that made this project's earlier loop-state carry a
    null when scale-matched and DESTRUCTIVE at natural scale cannot occur here.
    (||h|| itself is 4.121/token post-ln_f at 1.3B; the recurrent state is 204.39.)

EPSILON. Relay App. A.1.2 specifies eps_LN = 10. DO NOT COPY IT. Our post-ln_f carry has
per-channel variance 4.121^2/1536 = 0.01106, so sqrt(var+10)/sqrt(var) shrinks the injection
~30x and turns the LayerNorm from a normaliser into a near-linear map of h — i.e. it would
re-create exactly the norm sensitivity the LayerNorm exists to remove. Default here is torch's
1e-5; `epsln10` is a deliberate sensitivity arm.
"""
import math

import torch
import torch.nn as nn

SITES = ("post_ln_f", "pre_ln_f")
CONTENT_MODES = ("real", "zero", "shuffled")
RELAY_LN_EPS = 1e-5          # NOT the paper's 10 — see the module docstring
PAPER_LN_EPS = 10.0


class RelayEmbedding(nn.Embedding):
    """wte with a ONE-SHOT additive carry. Absent context => bitwise the stock embedding."""

    _relay = None            # the delta for the NEXT wte call, consumed once
    _relay_calls = 0         # how many times a delta was actually applied

    @torch._dynamo.disable
    def forward(self, input_ids):
        e = super().forward(input_ids)
        d, self._relay = self._relay, None       # consume and clear: fails SAFE, never stale
        if d is None:
            return e
        type(self)._relay_calls += 1
        return e + d.to(e.dtype)


def install(model):
    """Swap the wte class in place. Returns the module so the caller can park a context."""
    wte = model.transformer.wte
    assert isinstance(wte, nn.Embedding), type(wte)
    # parcae.py:196-197 multiplies by emb_scale AFTER this call; both papers add after the
    # embedding scaling, so a non-unit scale would silently rescale the carry.
    assert float(getattr(model, "emb_scale", 1.0)) == 1.0, \
        f"emb_scale={float(model.emb_scale)} != 1: the carry would be rescaled by it"
    if not isinstance(wte, RelayEmbedding):
        wte.__class__ = RelayEmbedding
    wte._relay = None
    return wte


def uninstall(model):
    wte = model.transformer.wte
    if isinstance(wte, RelayEmbedding):
        wte._relay = None
        wte.__class__ = nn.Embedding
    return wte


def make_delta(h, ln, content="real", gain=1.0):
    """delta = gain * LN(h), with the content controls this project now runs by default.

    content: "real"     Eq.2 as published
             "zero"     delta := 0 with the SAME code path (FLOP/path-matched inert control)
             "shuffled" another sequence's carry at identical norm (wrong-content control)
    """
    assert content in CONTENT_MODES, content
    d = ln(h.to(ln.weight.dtype))
    if content == "zero":
        d = d * 0.0
    elif content == "shuffled":
        d = d.roll(1, dims=0)                     # sequence i receives sequence i-1's carry
    if gain != 1.0:
        d = d * float(gain)
    return d


@torch.no_grad()
def relay_stats(h, delta, E, mask_id, ln=None):
    """The telemetry no paper in this family reports: the carry's norm against what it is
    added to. `0 of 7` surveyed carry papers report the norm of the tensor they carry."""
    out = {}
    hn = h.float().norm(dim=-1)
    dn = delta.float().norm(dim=-1)
    out["h_norm_mean"] = float(hn.mean())
    out["delta_norm_mean"] = float(dn.mean())
    Ef = E.float()
    out["emb_mask_norm"] = float(Ef[mask_id].norm())
    out["emb_real_norm_mean"] = float(Ef[:mask_id].norm(dim=-1).mean())
    out["delta_over_embmask"] = out["delta_norm_mean"] / max(out["emb_mask_norm"], 1e-9)
    out["delta_over_embreal"] = out["delta_norm_mean"] / max(out["emb_real_norm_mean"], 1e-9)
    out["delta_over_h"] = out["delta_norm_mean"] / max(out["h_norm_mean"], 1e-9)
    if ln is not None:
        g, b = ln.weight.detach().float(), ln.bias.detach().float()
        out["gamma_rms"] = float(g.pow(2).mean().sqrt())
        out["beta_rms"] = float(b.pow(2).mean().sqrt())
        # the closed form the design rests on: ||LN(h)|| = sqrt(d) * rms(gamma)
        out["predicted_delta_norm"] = float(math.sqrt(g.numel())) * out["gamma_rms"]
    return out
