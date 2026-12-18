"""Model-side pieces for the two RCD-adjacent papers, run in OUR anneal setting.

  Soft-Masked DLM   arXiv 2510.17206v2 (ICLR 2026)   -> no module here; it reuses
                    rcd.RCDEmbedding's Eq.2 highway with alpha := the learned 3-scalar
                    gate (rcd.SoftMaskGate) and Delta := the top-k renormalised mixture
                    (rcd.make_context content="topk").  See DESIGN note section 1.
  SCMDM             arXiv 2604.26985v2               -> SCMDMEmbedding below.

Mechanisms are from notes/xstep/survey-scmdm.md and
notes/xstep/owt-recipe-scmdm-softmasked.md, both built from paper HTML + released code.
Every choice the papers leave open is listed in notes/xstep/DESIGN-softmdlm-scmdm-anneal.md
section 3 and repeated at its point of use below.
"""

import os
import torch
import torch.nn as nn


class SCMDMEmbedding(nn.Embedding):
    """SCMDM's concatenation-based fusion at the input embedding.

    survey-scmdm.md section 1 ("Where it is injected"), quoting the paper's two variants:
        1. concatenation fusion (the default / best):
               proj_sc : R^|V| -> R^H, concat with embed(x_t), then fuse : R^{2H} -> R^H
        2. additive fusion:  h = embed(x_t) + proj_sc(x_hat_0)
    We implement (1), their default.  `_scmdm` holds the ALREADY-PROJECTED carry
    [B,L,H] (the projection is done in the trainer, where the pass-1 probs live, so the
    [B,L,|V|] tensor never has to be stashed across the call boundary).

    THREE THINGS THE PAPER DOES NOT SPECIFY, decided here and recorded in the DESIGN note:

    * **probabilities, not logits.**  The null carry is `0_sc`, "a zero tensor with the
      same shape as x_hat_0".  A zero PROBABILITY vector is the absence of a signal and
      projects to exactly zero; a zero LOGIT vector is the UNIFORM distribution, a real
      and quite specific signal.  Only the probability reading makes `0_sc` mean no carry.

    * **the null carry still goes through the fusion.**  With concat fusion
      `fuse(concat[e, 0]) != e`, so a missing carry must be treated as ZEROS, not as a
      bypass -- otherwise the first decoding step is a structurally different function
      from every later one.  (This is the opposite of Soft-Masked, whose step-1 carry is
      genuinely ABSENT and takes the plain-embedding code path, and of RCD's cold start.)
      `proj_sc` has no bias, so proj_sc(0) == 0 and we can short-circuit the matmul.

    * **the init.**  The paper adds these parameters to a CONVERGED checkpoint and
      finetunes.  A random `fuse` would destroy the representation on the first forward
      and, with only 5,851 updates, the arm would measure recovery-from-damage rather
      than the method.  We init `fuse = [I | 0]` so that at step 0 the fusion is EXACTLY
      the identity on e and ignores the carry, and the model must LEARN to use it -- the
      same zero-gate pattern as Soft-Masked's w_s ~ 0 and Relay's zero-init LayerNorm.
      `proj_sc` is small-random (NOT zero): with both halves zero the gradient to
      `fuse`'s carry half would be identically zero and the path would be dead for ever.
    """

    _scmdm = None
    _scmdm_calls = 0

    # FUSION VARIANT.  The paper (survey-scmdm.md sec 1, "Integrating the
    # self-conditioning signal") gives TWO, and we use its SECOND:
    #
    #   1. concatenation:  fuse(concat[embed(x_t), proj_sc(x_hat_0)])      (their default)
    #   2. additive:       h = embed(x_t) + proj_sc(x_hat_0)
    #
    # We implement (2), and the reason is empirical rather than aesthetic.  With (1),
    # ground truth from a saved checkpoint (job 1820877, step 192531 vs init) says:
    #
    #   proj_sc.weight   142.0281 -> 140.4496   TRAINS
    #   fuse.weight      carry half EXACTLY 0.000000 and identity half bit-exactly I
    #                    (max|dev| 0.000e+00)   NEVER MOVES
    #
    # so the concat matrix could not be made to update in this codebase, while proj_sc
    # demonstrably does.  (The identity half is separately explainable: a ~3.5e-4 AdamW
    # step added to 1.0 in bf16 rounds back to 1.0, bf16 spacing at 1.0 being ~0.0078.
    # The carry half sitting at exactly zero is not explained, and four hypotheses --
    # activation checkpointing, a dynamo graph break, torch.compile, optimizer object
    # identity -- were each tested and refuted.)
    #
    # ====================================================================================
    # RESOLVED 2026-09-19 -- THE CAUSE WAS THE AUTOCAST WEIGHT CACHE. The paragraph above
    # is preserved because it is what the 2026-09-16 decision rested on, but its CONCLUSION
    # IS WRONG and must not be cited again.
    #
    # The fifth hypothesis, never tested: eager autocast caches the fp32->bf16 cast of each
    # leaf weight, keyed by TensorImpl, for the lifetime of the OUTERMOST autocast context
    # (Lightning's, since fabric_precision is bf16-mixed with cache_enabled defaulting to
    # True). Pass 1 runs under torch.no_grad(), so any weight it touches is cached DETACHED,
    # and the graded pass reuses that tensor -- autograd then records no edge to the fp32
    # weight. `fuse` is hit because SCMDMEmbedding.forward IS the wte and therefore runs on
    # both passes, evaluating fuse(cat([e, 0])) on pass 1 (the "null carry still goes
    # through the fusion" decision above). `proj_sc` escapes only because had=False
    # short-circuits it there.
    #
    # Reproduced on CPU at torch 2.9.1 with this exact module shape and the paper's init:
    #   cache ON  (the 1820877 run):  fuse.grad is None       ||fuse carry|| 0.000000 x60
    #   cache OFF (the fix):          fuse.grad = 1.497e+01    0.0227 -> 1.2749 over 60,
    #                                 and proj_sc unblocks at step 2 once W_carry != 0
    #
    # So CONCAT IS TRAINABLE AT THE PAPER'S OWN INIT and needs no init change. The fix is
    # one nested `cache_enabled=False` autocast at the pass-1 site
    # (rcd/train_rcd_stage2.py, _rcd_pass1_probs). The same bug, independently found, had
    # already cost the Relay BPTT arm every core_block weight gradient
    # (relay/train_relay_stage2.py:487-528) -- two instances, one root cause.
    #
    # WHAT IS STILL UNRESOLVED: whether proj_sc's recorded 142.0281 -> 140.4496 was real
    # learning. With fuse's carry half at exactly 0, dL/dproj_sc is 0 by construction, and
    # proj_sc sits at weight_decay 0.0 (rcd/train_rcd_stage2.py:600-601), so neither
    # gradient nor decay explains a 1.1% drop. The concat checkpoint no longer exists, so
    # this cannot be re-derived. Do not repeat "proj_sc trains while fuse does not" as
    # established; it was the basis for choosing additive and it is not evidence.
    #
    # DO NOT "FIX" THIS BY SWAPPING THE INIT (proj_sc=0, fuse=[I|random]). That mirrors the
    # deadlock -- proj_sc trains while fuse's carry half stays frozen at its random init
    # for ever -- and it PASSES rcd/check_scmdm_trained.py, whose only criterion is that
    # proj_sc moved and which never reads `fuse` at all. Verified on CPU: 60 steps,
    # ||fuse carry|| pinned at 0.032965 throughout while ||proj_sc|| climbs 0.015 -> 0.160.
    # ====================================================================================
    #
    # Additive fusion removes the question: there is no second matrix, the carry enters
    # through proj_sc alone, and a ZERO-init proj_sc starts as the exact identity while
    # still receiving gradient immediately (dL/dproj_sc = dL/dh . x_hat_0, which does not
    # depend on proj_sc being non-zero -- unlike the concat case, where proj_sc's gradient
    # was gated by fuse's zero carry half).  Cost: 50,429,952 params instead of
    # 55,148,544 (+3.77% instead of +4.12%).
    #
    # SELECTABLE since the cause was resolved. SCMDM_FUSION=concat gives the paper's
    # DEFAULT variant; anything else (or unset) keeps additive, so every completed run and
    # every eval of it is unaffected. The value is recorded in the manifest.
    ADDITIVE = os.environ.get("SCMDM_FUSION", "additive").strip().lower() != "concat"

    def init_scmdm(self, vocab, d, init_std=0.0, dtype=None, device=None):
        dev = device or self.weight.device
        dt = dtype or self.weight.dtype
        self.proj_sc = nn.Linear(vocab, d, bias=False, device=dev, dtype=dt)
        with torch.no_grad():
            if init_std and init_std > 0:
                self.proj_sc.weight.normal_(0.0, init_std)
            else:
                self.proj_sc.weight.zero_()   # exact identity at step 0, gradient still flows
        if not self.ADDITIVE:
            # CONCAT (the paper's DEFAULT variant). fuse = [I | 0]: at step 0 the fusion is
            # EXACTLY the identity on e and ignores the carry, so a converged checkpoint is
            # not damaged on the first forward, and the model must LEARN to use the carry.
            #
            # proj_sc MUST be non-zero here or the path is dead for ever: dL/dW_carry is
            # proportional to sc = proj_sc(probs), so a zero proj_sc gives fuse's carry half
            # exactly zero gradient. That is why init_std is ASSERTED rather than defaulted
            # -- the zero default is correct for additive and fatal for concat.
            assert init_std and init_std > 0, (
                "SCMDM_FUSION=concat requires a NON-ZERO proj_sc init (init_std>0): with "
                "proj_sc=0 the carry sc is identically 0, so dL/d(fuse carry half) is 0 and "
                "the concat path can never bootstrap. The paper's init is fuse=[I|0] WITH a "
                "small-random proj_sc.")
            self.fuse = nn.Linear(2 * d, d, bias=False, device=dev, dtype=dt)
            with torch.no_grad():
                self.fuse.weight.zero_()
                self.fuse.weight[:, :d].copy_(torch.eye(d, device=dev, dtype=dt))
        return self

    _diag = []          # one-shot forward diagnostics, drained by the trainer

    @torch._dynamo.disable
    def forward(self, input_ids):
        e = super().forward(input_ids)
        sc, self._scmdm = self._scmdm, None          # ONE-SHOT, fails SAFE (-> zeros)
        had = sc is not None
        if sc is None:
            sc = e.new_zeros(e.shape)                # `0_sc`: proj_sc has no bias
        else:
            type(self)._scmdm_calls += 1
        # THE PROJECTION HAPPENS HERE, NOT IN THE TRAINER.  Originally `sc` arrived
        # already projected, computed in RCDParcae._rcd_prepare -- i.e. OUTSIDE the
        # compiled model forward -- and handed across a dynamo graph break on a module
        # attribute.  Measured consequence (smokes 1820380/1820477/1820520): `fuse`
        # received ZERO gradient arrivals and `proj_sc` exactly one of magnitude 0.0, so
        # both sat at their init norms (142.03760 and 39.19184 = sqrt(1536)) for every
        # update while the fusion demonstrably ran in the forward.  Doing both matmuls
        # inside this one eager, dynamo-disabled function puts every trainable parameter
        # on the same side of the boundary as the loss, so autograd cannot lose them.
        # What crosses the boundary now is only the DETACHED pass-1 distribution, which
        # needs no gradient by construction (both papers stop-gradient pass 1).
        if had and sc.shape[-1] != e.shape[-1]:
            sc = project_carry(self, sc)
        if self.ADDITIVE:
            # additive fusion (paper variant 2): h = embed(x_t) + proj_sc(x_hat_0).
            # `0_sc` projects to exactly zero, so the null carry is the identity here
            # WITHOUT a special case -- which also removes the concat variant's trap that
            # fuse(concat[e, 0]) != e.
            out = e + sc.to(e.dtype)
        else:
            # CONCAT (the paper's DEFAULT): fuse(concat[embed(x_t), proj_sc(x_hat_0)]).
            # The null carry deliberately still goes THROUGH the fusion (see the class
            # docstring): fuse(cat[e,0]) != e in general, so bypassing it would make the
            # first decoding step a structurally different function from every later one.
            # At the [I|0] init fuse(cat[e,0]) == e exactly, so step 0 is still an identity.
            #
            # THIS IS THE PATH THAT FROZE. It runs on pass 1 too (this module IS the wte),
            # under no_grad, which poisons fuse.weight's autocast cache entry unless the
            # pass-1 site disables the cache. See the RESOLVED block above and the guard in
            # rcd/train_rcd_stage2.py::_rcd_pass1_probs.
            out = self.fuse(torch.cat([e, sc.to(e.dtype)], dim=-1))
        if len(type(self)._diag) < 4:
            type(self)._diag.append(
                f"carry={had} grad_enabled={torch.is_grad_enabled()} "
                f"sc.requires_grad={sc.requires_grad} e.requires_grad={e.requires_grad} "
                f"W.requires_grad={self.proj_sc.weight.requires_grad} "
                f"out.requires_grad={out.requires_grad} "
                f"out.grad_fn={type(out.grad_fn).__name__ if out.grad_fn else None}")
        return out


def install_scmdm(model, vocab, d, init_std=0.02):
    wte = model.transformer.wte
    if not isinstance(wte, SCMDMEmbedding):
        wte.__class__ = SCMDMEmbedding
        wte.init_scmdm(vocab, d, init_std=init_std)
    wte._scmdm = None
    return wte


def project_carry(wte, probs, chunk=4):
    """proj_sc(probs) -> [B,L,H], WITH gradient to proj_sc (probs is a detached constant).

    Chunked over the batch so the [B,L,|V|] @ [|V|,H] matmul never materialises more than
    one chunk of activations; at B=8/L=2048/V=32832 the un-chunked fp32 input alone is
    2.15 GB.  The output we stash is [B,L,H] = 100 MB, which is why the projection lives
    here and not inside the embedding.
    """
    B = probs.shape[0]
    W = wte.proj_sc.weight                            # [H, V]
    outs = []
    for s in range(0, B, chunk or B):
        e = min(s + (chunk or B), B)
        outs.append(probs[s:e].to(W.dtype) @ W.t())
    return torch.cat(outs, 0)


def scmdm_param_names(wte_prefix="transformer.wte"):
    return (f"{wte_prefix}.proj_sc.weight",)
