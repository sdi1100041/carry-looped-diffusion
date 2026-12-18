"""RCD -- Residual Context Diffusion (arXiv 2601.22954), inference path.

Applied to the parcae LDLM UNCHANGED from the paper.  See
notes/xstep/RCD-INFERENCE.md for the pre-registration, the codebook census and
the measured alpha distribution that predicts the outcome.

THE METHOD (paper Eq. 1-3):
  Eq.1  Delta_i = sum_j p_ij * E[j,:]           soft token over the INPUT codebook
  Eq.2  e~_i = (1-a_i) * E(x_i) + a_i * Delta_i     iff x_i == [MASK]   (highway, convex)
        e~_i = E(x_i)                                otherwise
  Eq.3  a_i  = H(p_i) / log V                   normalised entropy, on softmax(z / T_res)
  a and Delta are from step t_{k-1}; the mask test is on step t_k.  Cold start
  (no context at step 0) matches the released code.

WHY A CLASS SWAP AND NOT AN EDIT.  parcae/ is off limits, and there is no
inputs_embeds entry point anywhere in the tree.  Exactly two live wte call sites
exist -- parcae/parcae_lm/models/parcae/parcae.py:195 (stock forward) and
eval/run_parcae_eval.py:458 (the --mdm_carry trunk copy) -- and both go through
`model.transformer.wte.__call__`.  Reassigning that module's __class__ therefore
intercepts both with no signature change, no dispatch change and no new
parameters.  Tying shares the WEIGHT, not the MODULE (parcae.py:137-138), so the
lm_head is unaffected.

THE CONTEXT IS ONE-SHOT, DELIBERATELY.  `_rcd` is module state and
_mdm_loglikelihood also calls wte (run_parcae_eval.py:611), so a stale context
would silently corrupt likelihood/MC scores.  Exactly one wte call fires per
forward, so clearing it inside forward() is safe, and it fails SAFE: a forgotten
set means no injection (i.e. baseline), never a wrong one.

VOCAB.  run_parcae_eval.py:809 already does `logits[..., mask_id:] = -inf`
before the softmax, so p carries EXACTLY ZERO mass on the [MASK] row and the 63
pad rows.  Eq.1's mixture is automatically restricted to the 32768 real rows and
V_eff = 32768 for Eq.3.  This matters: the [MASK] row is the LARGEST row in the
codebook (norm 90.63, rank 1 of 32832, 2.06x the real-row mean of 43.92), so
leaking it into the mixture would dominate Delta.
"""

import math
import torch
import torch.nn as nn

CONTENT_MODES = ("soft", "zero", "centroid", "shuffled", "soft_normed", "topk")

# ======================================================================================
# Soft-Masked DLM (arXiv 2510.17206v2, ICLR 2026) -- the parts that differ from RCD.
#
# Mechanism from notes/xstep/owt-recipe-scmdm-softmasked.md Part III B (which was built
# from the paper HTML *and* github.com/IBM/soft-masked-diffusion-language-models, so the
# reparameterisations and inits below are the released code's, not a guess):
#
#   blend (their eq. in 3.1)   x = (1-lam)*m + lam * sum_{i in top-k} pi_i * v_i
#   gate  (their eq. 3)        lam(p) = w_s * sigmoid( w_a * (-H(p) - w_b) )
#   params                     exactly three scalars, reparameterised so that
#                              w_s in [0,1], w_a >= 0, w_b <= 0
#   init                       init_scale 0.0 -> w_s = sigmoid(logit(0, eps=1e-6)) ~ 1e-6,
#                              so SM starts as a NO-OP and must learn to switch on;
#                              init_centre -0.75 -> w_b = -0.75;  init_steep 6.66 -> w_a
#   k                          3 for language (their Fig. 5(b) ablation), 1 for coding
#
# NOTE on where this lands in OUR harness: at a masked position E(x) IS m = E([MASK]),
# so their blend is EXACTLY rcd.py's Eq.2 highway with alpha := lam and Delta := the
# top-k renormalised mixture.  No new structure is needed -- only a learned alpha and a
# truncated Delta.  See notes/xstep/DESIGN-softmdlm-scmdm-anneal.md section 1.
# ======================================================================================
SM_INIT_SCALE = 0.0        # -> w_s ~ 1e-6  (configs/algo/mdlm_sm.yaml: init_scale)
SM_INIT_CENTRE = -0.75     # -> w_b        (App B.2: b = LB/2, LB ~ -1.5)
SM_INIT_STEEP = 6.66       # -> w_a        (App B.2: a = -10/LB)
SM_EPS = 1e-6
SM_TOPK = 3                # language (App C.3 / Fig. 5(b)); coding uses 1


class SoftMaskGate(nn.Module):
    """The three learnable scalars of Soft-Masked DLM, with the released reparam.

    transparency_head.py:17-63:  w_s = sigmoid(raw_s)      in [0,1]
                                 w_a = softplus(raw_a)+eps >= 0
                                 w_b = -softplus(raw_b)-eps <= 0
    The released code also instantiates a fourth scalar (`raw_temperature`) that is dead
    under the default `transparency_alg: mixinputs_with_topk`; we do not carry it, and
    that is recorded as a deliberate deviation (it would be an untrained parameter).
    """

    def __init__(self, init_scale=SM_INIT_SCALE, init_centre=SM_INIT_CENTRE,
                 init_steep=SM_INIT_STEEP, eps=SM_EPS):
        super().__init__()
        s = torch.logit(torch.tensor(float(init_scale)).clamp(eps, 1 - eps))
        # invert softplus so the INITIAL VALUES are exactly init_steep / init_centre
        inv_sp = lambda y: math.log(math.expm1(max(float(y), 1e-8)))
        self.raw_s = nn.Parameter(s.reshape(()))
        self.raw_a = nn.Parameter(torch.tensor(inv_sp(init_steep - eps)))
        self.raw_b = nn.Parameter(torch.tensor(inv_sp(-init_centre - eps)))
        self.eps = float(eps)

    def omegas(self):
        return (torch.sigmoid(self.raw_s),
                nn.functional.softplus(self.raw_a) + self.eps,
                -nn.functional.softplus(self.raw_b) - self.eps)

    def forward(self, H):
        """H [N] entropy in nats -> lambda [N] in [0, w_s]."""
        w_s, w_a, w_b = self.omegas()
        return w_s * torch.sigmoid(w_a * (-H - w_b))

    # ----------------------------------------------------------------------------------
    # AUTO-CALIBRATION.  App B.2 does not hand down -0.75 / 6.66 as universal constants;
    # it DERIVES them from the measured spread of -H on their own model ("95% of values
    # were above LB ~ -1.5 ... b = LB/2 ... a = -10/LB").  Their masked-position entropy
    # is therefore < 1.5 nats.  OURS IS 4.12 nats at the mean and 5.42 at p90 (measured,
    # job 1814345 alpha probe: alpha 0.396/0.521 x log 32768).  Transplanting their
    # constants gives
    #       z = a(-H - b) = 6.66 * (-4.12 + 0.75) = -22.4   =>  lambda ~ 1.8e-16
    # with d(sigmoid)/dz ~ 1.8e-10, i.e. the gate is not merely closed but SATURATED, and
    # the gradient that is supposed to open w_s is ~1e-17 -- numerically dead.  The arm
    # would run for 3h40m, log a plausible-looking lambda, and be bitwise the control.
    #
    # So we apply the PAPER'S OWN FORMULA to OUR distribution, measured on the first live
    # microbatch.  w_s is left at the paper's ~0 init (starting as a no-op and learning to
    # switch on is the method's design, Fig. 3(b)); only the sigmoid's centre and steepness
    # are re-derived, which is what App B.2 actually prescribes.
    # ----------------------------------------------------------------------------------
    calibrated = False

    def maybe_pin(self, centre=None, steep=None, eps=SM_EPS):
        """Pin w_b/w_a to given values and mark calibrated (an as-published arm)."""
        if centre is None and steep is None:
            return None
        inv_sp = lambda y: math.log(math.expm1(max(float(y), 1e-8)))
        if steep is not None:
            self.raw_a.data.fill_(inv_sp(float(steep) - eps))
        if centre is not None:
            self.raw_b.data.fill_(inv_sp(-float(centre) - eps))
        type(self).calibrated = True
        self.calibrated = True
        w_s, w_a, w_b = self.omegas()
        return dict(pinned=True, w_a=float(w_a), w_b=float(w_b))

    @torch.no_grad()
    def calibrate(self, H, pct=5.0, eps=SM_EPS):
        """MEASURED 2026-09-15 (smoke 1820379), and it corrects the reasoning above.

        The entropy the gate is TRAINED on is not the entropy it is DEPLOYED at:

            training (mask ~50% of a packed doc, half the text remains as context)
                H median 0.572, mean 2.714, p95 6.582 nats
            inference (a 256-token continuation with NO right context)
                H mean 4.117 nats

        So their published constants are NOT saturated at training time -- at the training
        median they give sigma = 0.766, perfectly healthy.  The failure is at INFERENCE:

            sigma(z)            their b=-0.75 a=6.66      calibrated b=-3.29 a=1.52
            train H_median               0.766                     0.984
            train H_mean                 0.000002                  0.706
            INFERENCE H_mean             0.000000                  0.222

        i.e. with their constants the gate would learn to open during training and then be
        COMPLETELY SHUT when deployed -- an arm that trains healthily and is a no-op only
        where it is measured.  This is the same train/test gap the RCD study found
        (alpha_inf = 1.75 x alpha_train) but far more damaging, because this gate is a
        STEEP SIGMOID rather than RCD's linear H/log V: a 1.75x shift in H moves a linear
        gate by 1.75x and drives a steep sigmoid to zero.

        Calibrating on the TRAINING distribution (which is what App B.2 does) leaves the
        gate open across the training range and still at 0.22 at inference entropy.
        RCD_SM_INIT_CENTRE / RCD_SM_INIT_STEEP pin the constants instead, for an
        as-published arm.
        """
        """Set w_b, w_a from the 5th percentile of -H, per App B.2. Returns a report."""
        negH = (-H.detach().float()).flatten()
        LB = float(torch.quantile(negH, pct / 100.0))
        LB = min(LB, -eps)                      # the formula needs LB < 0
        b_new, a_new = LB / 2.0, -10.0 / LB
        inv_sp = lambda y: math.log(math.expm1(max(float(y), 1e-8)))
        self.raw_a.fill_(inv_sp(a_new - eps))
        self.raw_b.fill_(inv_sp(-b_new - eps))
        type(self).calibrated = True
        self.calibrated = True
        w_s, w_a, w_b = self.omegas()
        Hmed = float(H.detach().float().median())
        z = float(w_a * (-Hmed - w_b))
        return dict(LB=LB, w_b=float(w_b), w_a=float(w_a), H_median=Hmed,
                    z_at_H_median=z, sigmoid_at_H_median=float(torch.sigmoid(torch.tensor(z))),
                    n=int(negH.numel()))



class RCDEmbedding(nn.Embedding):
    """nn.Embedding that applies Eq. 2 when a one-shot context is present.

    `_rcd` is None (inert, bitwise-identical to nn.Embedding) or a tuple
    (alpha [B,L], delta [B,L,D], mask_id).
    """

    _rcd = None
    _rcd_calls = 0          # diagnostics only: how many forwards actually injected

    def forward(self, input_ids):
        e = super().forward(input_ids)
        ctx, self._rcd = self._rcd, None          # ONE-SHOT: consume and clear
        if ctx is None:
            return e
        alpha, delta, mask_id = ctx
        m = (input_ids == mask_id)                 # Eq.2's guard: CURRENT mask state
        if not bool(m.any()):
            return e
        a = (alpha * m).unsqueeze(-1).to(e.dtype)  # 0 off-mask => identity there
        type(self)._rcd_calls += 1
        return e * (1.0 - a) + delta.to(e.dtype) * a


def install(model):
    """Swap the embedding's class in place. Idempotent. Returns the module."""
    wte = model.transformer.wte
    if not isinstance(wte, RCDEmbedding):
        wte.__class__ = RCDEmbedding
    wte._rcd = None
    return wte


def uninstall(model):
    wte = model.transformer.wte
    if isinstance(wte, RCDEmbedding):
        wte._rcd = None
        wte.__class__ = nn.Embedding
    return wte


def entropy_at(logits, probs, where, T_res=1.0):
    """H(p) in nats at the `where` positions -> (H [N], b [N], l [N]).

    Split out of make_context because Soft-Masked's gate is TRAINABLE: make_context is
    @torch.no_grad, so a gate applied inside it would produce a non-differentiable alpha
    and `w_s` would sit at its ~1e-6 init for ever -- the arm would run, log plausible
    telemetry, and be a silent no-op.  Training therefore computes H here (a constant, so
    no_grad is fine) and applies the gate OUTSIDE, with grad enabled.  See
    sm_gated_alpha() and the w_s-moved assertion in rcd/train_rcd_stage2.py.
    """
    idx = where.nonzero(as_tuple=False)
    b, l = idx[:, 0], idx[:, 1]
    with torch.no_grad():
        if T_res == 1.0:
            p_a = probs[b, l].float()
        else:
            p_a = (logits[b, l].float() / float(T_res)).softmax(-1)
        H = -(p_a * p_a.clamp_min(1e-30).log()).sum(-1)
    return H, b, l


def sm_gated_alpha(gate, H, b, l, shape, dtype=torch.float32):
    """Scatter gate(H) into a [B,L] alpha, WITH gradient to the gate's parameters."""
    alpha = torch.zeros(*shape, device=H.device, dtype=dtype)
    return alpha.index_put((b, l), gate(H).clamp(0.0, 1.0).to(dtype))


@torch.no_grad()
def make_context(logits, probs, where, E, mask_id, T_res=1.0, gain=1.0,
                 content="soft", vdenom=None, topk=SM_TOPK, gate=None):
    """Build (alpha, delta) for the NEXT denoising step.

    logits  [B,L,V]  the step's raw logits, ALREADY -inf on rows >= mask_id
    probs   [B,L,V]  softmax(logits) at T=1 -- reused for content="soft" when T_res==1
    where   [B,L]    bool, positions to build a residual for (the still-masked set
                     AFTER this step's commit; Eq.2 re-checks the mask anyway)
    E       [V,D]    the input codebook (model.transformer.wte.weight)
    gain    scalar   MULTIPLIES alpha. gain=0 is the path-matched identity control
                     (the trunk ran and Delta was built; only the blend is inert).
    content          "soft"     Eq.1 as published
                     "zero"     Delta=0            -> PURE MAGNITUDE control
                     "centroid" Delta=mean real row -> CONTENT-FREE at ~right scale
                     "shuffled" roll Delta by 1 along batch -> WRONG-SEQUENCE content
                     "soft_normed" Eq.1 rescaled to ||E([MASK])|| -> DIRECTION kept,
                                norm collapse removed (see the branch comment)
    vdenom  int      V for Eq.3. Default = mask_id (the effective support, 32768).
    """
    assert content in CONTENT_MODES, content
    B, L, V = probs.shape
    D = E.shape[1]
    dev = probs.device
    if vdenom is None:
        vdenom = int(mask_id)

    alpha = torch.zeros(B, L, device=dev, dtype=torch.float32)
    delta = torch.zeros(B, L, D, device=dev, dtype=torch.float32)
    if not bool(where.any()):
        return alpha, delta

    idx = where.nonzero(as_tuple=False)                     # [N,2]
    b, l = idx[:, 0], idx[:, 1]

    # --- Eq.3: alpha from a temperature-rescaled distribution -----------------
    if T_res == 1.0:
        p_a = probs[b, l]                                   # [N,V]
    else:
        p_a = (logits[b, l].float() / float(T_res)).softmax(-1)
    H = -(p_a * (p_a.clamp_min(1e-30)).log()).sum(-1)       # nats
    if gate is None:
        alpha[b, l] = (H / math.log(vdenom)).clamp(0.0, 1.0)
    else:
        # Soft-Masked DLM eq. 3: a LEARNED gate on the same entropy, replacing RCD's
        # parameter-free H/log V.  Kept inside make_context so the two methods share
        # one entropy definition and one set of gated positions.
        # INFERENCE ONLY -- this function is @torch.no_grad, so alpha built here carries
        # NO gradient to the gate.  Training must use entropy_at() + sm_gated_alpha().
        alpha[b, l] = gate(H).clamp(0.0, 1.0).to(alpha.dtype)

    # --- Eq.1: the soft token ------------------------------------------------
    if content == "soft":
        delta[b, l] = probs[b, l].float() @ E.float()       # [N,D]
    elif content == "centroid":
        delta[b, l] = E.float()[:mask_id].mean(0)
    elif content == "soft_normed":
        # NORM-MATCHED Eq.1. Measured 2026-09-12 on the RCD authors' own SDAR-4B-b64:
        # ||Delta||/||E([MASK])|| = 2.36 there (their mask row is small, 0.365, and their
        # Delta is near-one-hot at top-1 confidence 0.648) against 0.21 here (our mask row
        # is the LARGEST of 32,832 at norm 90.60 and our Delta is a broad average that
        # cancels). So the same equation injects a token there and erases a marker here.
        # This mode rescales Delta to exactly ||E([MASK])||, i.e. ratio 1.0, keeping the
        # DIRECTION of the soft token while removing the norm collapse.
        d = probs[b, l].float() @ E.float()
        delta[b, l] = d * (E.float()[mask_id].norm()
                           / d.norm(dim=-1, keepdim=True).clamp_min(1e-9))
    elif content == "topk":
        # Soft-Masked DLM: keep only the top-k entries and RENORMALISE over them,
        # pi_i = p_i / sum_{j in top-k} p_j, then mix the corresponding codebook rows.
        # O(k) per position, not O(|V|) -- this is their `mixinputs_with_topk`.
        pk, ik = probs[b, l].float().topk(int(topk), dim=-1)     # [N,k]
        pk = pk / pk.sum(-1, keepdim=True).clamp_min(1e-30)
        delta[b, l] = torch.einsum("nk,nkd->nd", pk, E.float()[ik])
    elif content == "shuffled":
        d = torch.zeros(B, L, D, device=dev, dtype=torch.float32)
        d[b, l] = probs[b, l].float() @ E.float()
        delta = d.roll(1, dims=0)                           # sequence i gets i-1's
    # "zero" leaves delta at 0

    if gain != 1.0:
        alpha = alpha * float(gain)
    return alpha, delta


@torch.no_grad()
def probe_stats(logits, probs, where, E, mask_id, T_res=1.0, prev_pred=None):
    """Diagnostics no paper in this family reports. Returns a plain dict."""
    out = {"n": int(where.sum())}
    if out["n"] == 0:
        return out
    idx = where.nonzero(as_tuple=False)
    b, l = idx[:, 0], idx[:, 1]
    p = probs[b, l].float()
    conf, pred = p.max(-1)
    H = -(p * p.clamp_min(1e-30).log()).sum(-1)
    a1 = (H / math.log(int(mask_id)))
    out["top1_conf_mean"] = float(conf.mean())
    out["alpha_T1_mean"] = float(a1.mean())
    out["alpha_T1_p50"] = float(a1.median())
    out["alpha_T1_p90"] = float(a1.kthvalue(max(1, int(0.9 * a1.numel()))).values)
    out["alpha_frac_lt_0.01"] = float((a1 < 0.01).float().mean())
    if T_res != 1.0:
        pa = (logits[b, l].float() / float(T_res)).softmax(-1)
        Ha = -(pa * pa.clamp_min(1e-30).log()).sum(-1)
        out[f"alpha_T{T_res}_mean"] = float((Ha / math.log(int(mask_id))).mean())
    d = p @ E.float()
    out["delta_norm_mean"] = float(d.norm(dim=-1).mean())
    out["emb_mask_norm"] = float(E.float()[mask_id].norm())
    out["delta_over_embmask"] = out["delta_norm_mean"] / max(out["emb_mask_norm"], 1e-9)
    # the self-confirmation monitor: does the residual chain lock in?
    if prev_pred is not None:
        out["top1_self_agree"] = float((pred == prev_pred[b, l]).float().mean())
    out["_pred"] = pred
    out["_bl"] = (b, l)
    return out
