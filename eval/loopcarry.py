"""LOOP-STATE CARRY: the recurrent block's exit state at denoising step t becomes its
INITIAL state at step t+1.

This is the one carry in this project that actually uses the loop.  RCD / Soft-Masked /
SCMDM all inject at the input embedding and are architecture-agnostic; relay carried a
terminal hidden state but still injected it additively at the embedding.  Here the carry
REPLACES `initialize_state`'s draw, which is what puts it at the orbit's scale instead of
the init's.

WHY REPLACING MATTERS (measured in notes/xstep/FIXED-POINT-2026-09-05.md):
  * the loop init is a FRESH truncated-normal draw on every forward -- no state persists
  * ||h^(S)|| / ||h^0|| = 120x (370M) / 429x (1.3B): the init lives 2-3 orders of
    magnitude BELOW the orbit
  * the trained diagonal injection attenuates an iteration-0 carry by decay^8 ~ 2.2e-4
    against an input re-injection of gain ~24 applied at EVERY iteration, so a carry
    ADDED at init scale contributes 0.005 of the injection output -- "the injection writes
    the state from scratch"
  * but the init is NOT annihilated: cumulative h^0 -> h^(8) perturbation gain 1.22-2.00,
    slightly amplified.  It is OUT-SHOUTED, NOT FORGOTTEN.
Replacing the init puts the carry 429x higher, i.e. ~2x the injection rather than 0.005x.
That is a different regime from the one the audit measured as dead.

THE PRIOR THAT ARGUES FOR IT, and the one that argues against:
  FOR   -- an init taken from ANOTHER sequence's exit state leaves a 4.9% state offset and
           a 0.266-nat symmetric-KL readout bias that NEVER decays, while pure noise at the
           same norm washes out to 0.0008.  A structured state is harder to forget than
           noise, so the channel is live for structured information.
  AGAINST-- the previous denoising step's exit state is worth ~1.5 fresh iterations of head
           start and gives ALL of it back by s=6, because it arrives off the fresh
           trajectory's own path.  NET ITERATION SAVING: 0.  So this must be pitched at
           ACCURACY, never at NFE.  Today's step sweep agrees: the RCD advantage inverts by
           64 denoising steps and every arm is at 0 by 16.

OFF-DISTRIBUTION WARNING.  The model has only ever seen NOISE inits.  A structured init is
off-distribution, so a null at inference does NOT mean the channel is unusable after
training -- it means the untrained model cannot exploit it.  Read the probe accordingly.

MODES
  off       untouched baseline
  on        h^0_{t+1} := h^(S)_t              (the method)
  shuffled  the same state rolled across the batch -> STRUCTURE-MATCHED WRONG state.
            Non-negotiable: "Delta = 0 matches or beats real content" has held in 2 of 3
            RCD families, so the same question will be asked here immediately.
  zero      h^0 := 0                          -> is any departure from the trained noise
                                                 init what matters, rather than the carry?
  scaled    h^0 := gamma * h^(S)_t            -> dose-response in the carry's magnitude,
                                                 which is the axis that has decided every
                                                 other mechanism in this project
  3sr       h^0 := a*h^(S)_t + (1-a)*fresh   -> CoFRe's hand-tuned 3-State Reuse gate,
                                                 per token. See below.

3SR, AND EXACTLY HOW IT IS MADE CONSISTENT WITH HOREKA
------------------------------------------------------
Ported from HoReKa's `Cofre/src/looped_pt.py:LoopedReuse`, itself a port of fp-mgm
`models/fp_dit.py`. Three token states, alpha interpolating on `vf`, the revealed
fraction of the CURRENT input:

    vis_unchanged  same non-mask token as last step -> alpha = visible        (1.0)
    still_masked   mask now and mask last step      -> alpha = m_min + (m_max-m_min)*vf
    changed        everything else (newly revealed) -> alpha = c_min + (c_max-c_min)*vf

TWO DELIBERATE DEVIATIONS, both forced, both recorded here so neither is silent.

(1) THE BLEND TARGET.  Upstream writes the 3SR init as

        alpha * last_solution + (1 - alpha) * x_input_injection

i.e. it blends the carried solution toward the model's OWN cold start, so alpha=1 is full
reuse and alpha=0 is no reuse.  HoReKa's cold init is zeros (`loop_init='zeros'`), so for
them that expression reduces to `alpha * h_prev` and they implement it that way -- their
docstring records the reduction explicitly.  OUR cold init is NOT zeros: `state_init` is
"like-init", a truncated-normal draw (parcae.py:622-627).  We therefore implement the FULL
expression against our own `initialize_state` draw.

    CORRECTED 2026-10-26 (this paragraph previously claimed `alpha * h_prev` would be a
    DIFFERENT mechanism for us; that claim is RETRACTED).  Measured: the carried state is
    451x the fresh draw (h0_norm_mean_carry 281.36 vs h0_norm_mean_fresh 0.6238).  At
    alpha=0.8475 the (1-alpha)*fresh term is 0.1525/(0.8475*451) = 4.0e-4 of the
    magnitude, so NUMERICALLY our 3SR *is* `alpha * h_prev` and the two sites run the same
    mechanism everywhere we report.  Keep the full expression anyway -- it costs nothing
    and is right by construction -- but do not describe it as a deviation.

    WHAT REMAINS TRUE, and is the part that matters for cross-site matching: the ENDPOINTS
    differ.  alpha=0 means "fresh draw" (= our `off`) for us and "zero state" (= our
    `zero`) for them.  So THEIR alpha=0 arm must be compared against our `zero` mode, never
    against `off`.  (The two differ by <=1.2 items of 1319 on GSM8K, but that is a measured
    coincidence at this operating point, not an identity.)

(2) THE BASIS OF `vf`.  Upstream and HoReKa compute `vf = (x != MASK).float().mean(-1)`,
the revealed fraction over the WHOLE sequence.  Their runs are unconditional OWT
generation (512 x 1024) where every position is maskable, so that quantity IS "how far
through denoising are we" and runs 0 -> 1.  Ours is GSM8K with an 8-shot prompt: a long
always-visible prefix would pin `vf` near 1 from the first step, compress the whole ramp
into its top end and make the gate nearly constant -- the opposite of what the ramp is
for.  So the default basis here is the revealed fraction OF THE MASKABLE SPAN, which
reproduces the QUANTITY their code computes in the setting their code was written for.
The literal whole-sequence basis is kept as vf_basis="seq" so the difference can be
measured rather than argued about.  (`eval/audit_xstep_state.py:1373-1385` made the same
call for the same reason.)

CONSTANTS.  The defaults here are HoReKa's CODE defaults -- visible 1.0, masked
(0.6, 0.9), changed (0.0, 0.3) -- because that is what `Cofre/src/models.py` actually
runs: every 3SR ModelSpec passes only `('mode','3sr')` and never overrides the ramps.
These are NOT the CoFRe paper's quoted row (masked 0.75->0.90, changed max 0.2), which is
what our own `audit_xstep_state.py` used.  They are different gates; matching HoReKa means
the code defaults.
"""

import torch

MODES = ("off", "on", "shuffled", "zero", "scaled", "3sr")
VF_BASES = ("maskable", "seq")


class LoopCarryMixin:
    """Class-swapped onto a Parcae instance. Overrides exactly two methods."""

    _lc_mode = "off"
    _lc_gamma = 1.0
    _lc_state = None          # the previous denoising step's exit state
    _lc_hits = 0              # how many forwards actually consumed a carry
    _lc_stats = None
    # ---- 3SR only ----------------------------------------------------------------
    _lc_cur_ids = None        # ids of the forward being run RIGHT NOW
    _lc_state_ids = None      # ids of the forward that PRODUCED _lc_state (= x_prev)
    _lc_maskable = None       # bool [B,L]: positions that were mask at trajectory start
    _lc_mask_id = None
    _lc_vis = 1.0
    _lc_m_min, _lc_m_max = 0.6, 0.9
    _lc_c_min, _lc_c_max = 0.0, 0.3
    _lc_vf_basis = "maskable"

    # ---- 3SR: stash the ids so initialize_state can classify tokens ---------------
    # Parcae.initialize_state receives only input_embeds (parcae.py:615), so the token
    # ids -- which is what the gate is a function of -- are not reachable from inside
    # it. forward() is where they enter the model, so they are stashed here.
    @torch._dynamo.disable
    def forward(self, input_ids, *a, **kw):
        if self._lc_mode == "3sr":
            # .clone() is LOAD-BEARING, not defensive. The eval driver allocates `ids`
            # ONCE per batch and commits sampled tokens INTO IT in place
            # (run_parcae_eval.py: `ids[i, top] = pred[i, top]`), so a bare .detach()
            # would leave _lc_state_ids a live VIEW of the same storage as the current
            # input. Then (x == x_prev) is identically True, vis_unchanged collapses to
            # ~is_mask, still_masked to is_mask, and the "changed" class is permanently
            # EMPTY -- a 2-state gate wearing a 3SR name, producing a plausible number
            # with no error anywhere. HoReKa get the snapshot for free because their
            # sampler REBINDS x to a fresh tensor each step (Cofre/src/mdlm.py:176).
            type(self)._lc_cur_ids = input_ids.detach().clone()
            if type(self)._lc_maskable is None and self._lc_mask_id is not None:
                # The maskable span is fixed for a trajectory: whatever is MASK on the
                # first forward is what generation will fill. Recorded once per batch
                # (reset() clears it) so vf has a stable denominator.
                type(self)._lc_maskable = (input_ids == self._lc_mask_id)
        return super().forward(input_ids, *a, **kw)

    def _lc_alpha(self, fresh):
        """CoFRe 3SR gate, per token. Returns alpha broadcastable onto `fresh`, or None
        if this forward has no usable predecessor (cold start)."""
        x, x_prev = type(self)._lc_cur_ids, type(self)._lc_state_ids
        mid = self._lc_mask_id
        if x is None or x_prev is None or mid is None or x.shape != x_prev.shape:
            return None
        if x.shape[:2] != fresh.shape[:2]:
            return None
        is_mask, was_mask = (x == mid), (x_prev == mid)
        vis_unchanged = (x == x_prev) & (~is_mask) & (~was_mask)
        still_masked = is_mask & was_mask
        if self._lc_vf_basis == "seq":
            vf = (~is_mask).float().mean(dim=-1, keepdim=True)          # HoReKa literal
        else:
            mk = type(self)._lc_maskable
            if mk is None or mk.shape != x.shape:
                return None
            denom = mk.sum(dim=-1, keepdim=True).clamp_min(1).float()
            vf = ((~is_mask) & mk).float().sum(dim=-1, keepdim=True) / denom
        m_a = self._lc_m_min + (self._lc_m_max - self._lc_m_min) * vf   # [B,1]
        c_a = self._lc_c_min + (self._lc_c_max - self._lc_c_min) * vf
        a = torch.where(vis_unchanged, torch.full_like(m_a, self._lc_vis).expand_as(x).float(),
                        torch.where(still_masked, m_a.expand_as(x), c_a.expand_as(x)))
        if self._lc_stats is not None:
            st = self._lc_stats
            with torch.no_grad():
                st["sr_calls"] += 1
                st["sr_vf"] += float(vf.mean())
                st["sr_alpha"] += float(a.mean())
                for nm, msk in (("vis", vis_unchanged), ("mask", still_masked),
                                ("chg", ~(vis_unchanged | still_masked))):
                    cnt = float(msk.sum())
                    st[f"sr_n_{nm}"] += cnt
                    if cnt:
                        st[f"sr_a_{nm}"] += float(a[msk].sum())
        a = a.unsqueeze(-1)
        while a.dim() < fresh.dim():
            a = a.unsqueeze(-1)
        return a

    # ---- capture: stash the loop's exit state -------------------------------------
    @torch._dynamo.disable
    def iterate_forward(self, input_embeds, freqs_cis, mask, num_steps_pair=None):
        out = super().iterate_forward(input_embeds, freqs_cis, mask, num_steps_pair)
        if self._lc_mode != "off":
            # out = (x, n_no_grad, n_with_grad, xk); x is the RAW loop state, i.e. exactly
            # what initialize_state would otherwise have produced a fresh draw for.
            type(self)._lc_state = out[0].detach()
            # The gate compares the CURRENT input against the input that produced the
            # carried state, so the two must be stashed together or they drift apart
            # by one denoising step and every token is silently misclassified.
            type(self)._lc_state_ids = type(self)._lc_cur_ids
        return out

    # ---- inject: replace the fresh draw ------------------------------------------
    @torch._dynamo.disable
    def initialize_state(self, input_embeds):
        fresh = super().initialize_state(input_embeds)
        m = self._lc_mode
        if m == "off":
            return fresh
        if m == "zero":
            return torch.zeros_like(fresh)
        prev = type(self)._lc_state
        # COLD START: the first denoising step of every batch has no predecessor, so it
        # falls back to the trained noise init -- the same convention as RCD's cold start.
        if prev is None or prev.shape != fresh.shape:
            return fresh
        if m == "3sr":
            a = self._lc_alpha(fresh)
            if a is None:                      # no usable predecessor -> cold start
                return fresh
            # The full upstream expression. It is numerically indistinguishable from
            # HoReKa's reduced `a * h_prev` at the alphas we report (the carry is 451x
            # the fresh draw), but it keeps the a=0 endpoint meaning "no reuse" rather
            # than "zero state", which is where the two sites genuinely differ. See the
            # module docstring, deviation (1).
            type(self)._lc_hits += 1
            if self._lc_stats is not None:
                with torch.no_grad():
                    self._lc_stats["n"] += 1
                    self._lc_stats["carry_norm"] += float(prev.float().norm())
                    self._lc_stats["fresh_norm"] += float(fresh.float().norm())
            out = a * prev.float() + (1.0 - a) * fresh.float()
            return out.to(fresh.dtype)
        if m == "shuffled":
            prev = prev.roll(1, dims=0)        # sequence i receives sequence i-1's state
        if m == "scaled":
            prev = prev * float(self._lc_gamma)
        type(self)._lc_hits += 1
        if self._lc_stats is not None:
            with torch.no_grad():
                self._lc_stats["n"] += 1
                self._lc_stats["carry_norm"] += float(prev.float().norm())
                self._lc_stats["fresh_norm"] += float(fresh.float().norm())
        return prev.to(fresh.dtype)


def install(model, mode="on", gamma=1.0, mask_id=None, visible=1.0,
            masked=(0.6, 0.9), changed=(0.0, 0.3), vf_basis="maskable"):
    assert mode in MODES, mode
    assert vf_basis in VF_BASES, vf_basis
    cls = type(model)
    if not issubclass(cls, LoopCarryMixin):
        model.__class__ = type(f"LoopCarry{cls.__name__}", (LoopCarryMixin, cls), {})
    type(model)._lc_mode = mode
    type(model)._lc_gamma = float(gamma)
    type(model)._lc_state = None
    type(model)._lc_hits = 0
    if mode == "3sr":
        # Without ids the gate cannot classify a single token, and a silent fallback
        # would make every forward a cold start -- i.e. 3SR would quietly become
        # no-reuse and still report a plausible number.
        assert mask_id is not None, "--loopcarry 3sr needs mask_id to classify tokens"
        assert 0.0 <= min(masked[0], changed[0]) and max(masked[1], changed[1]) <= 1.0, \
            (masked, changed)
        # `visible` is an interpolation weight like the ramps; outside [0,1] the blend
        # EXTRAPOLATES past h_prev or past the fresh draw instead of mixing them.
        assert 0.0 <= float(visible) <= 1.0, visible
        assert masked[0] <= masked[1] and changed[0] <= changed[1], (masked, changed)
    type(model)._lc_mask_id = (None if mask_id is None else int(mask_id))
    type(model)._lc_vis = float(visible)
    type(model)._lc_m_min, type(model)._lc_m_max = (float(v) for v in masked)
    type(model)._lc_c_min, type(model)._lc_c_max = (float(v) for v in changed)
    type(model)._lc_vf_basis = vf_basis
    type(model)._lc_cur_ids = None
    type(model)._lc_state_ids = None
    type(model)._lc_maskable = None
    model._lc_stats = {"n": 0, "carry_norm": 0.0, "fresh_norm": 0.0,
                       "sr_calls": 0, "sr_vf": 0.0, "sr_alpha": 0.0,
                       "sr_n_vis": 0.0, "sr_n_mask": 0.0, "sr_n_chg": 0.0,
                       "sr_a_vis": 0.0, "sr_a_mask": 0.0, "sr_a_chg": 0.0}
    return model


def reset(model):
    """Cold start. MUST be called between batches, or step 1 of batch N+1 silently
    inherits the LAST step of batch N -- a cross-batch leak that would look like a win."""
    if isinstance(model, LoopCarryMixin):
        type(model)._lc_state = None
        # The 3SR companions MUST be cleared with the state. _lc_state_ids left behind
        # would classify batch N+1's first step against batch N's last input; a stale
        # _lc_maskable would give vf the wrong denominator for the whole batch.
        type(model)._lc_state_ids = None
        type(model)._lc_cur_ids = None
        type(model)._lc_maskable = None


def report(model):
    if not isinstance(model, LoopCarryMixin):
        return None
    s = dict(model._lc_stats or {})
    n = max(s.get("n", 0), 1)
    out = {"mode": model._lc_mode, "gamma": model._lc_gamma,
           "carries_applied": type(model)._lc_hits,
           "mean_carry_norm": s.get("carry_norm", 0.0) / n,
           "mean_fresh_init_norm": s.get("fresh_norm", 0.0) / n,
           "carry_over_fresh": (s.get("carry_norm", 0.0) / max(s.get("fresh_norm", 1e-9), 1e-9))}
    if model._lc_mode == "3sr":
        c = max(s.get("sr_calls", 0), 1)
        per = {}
        for nm in ("vis", "mask", "chg"):
            cnt = s.get(f"sr_n_{nm}", 0.0)
            per[f"alpha_{nm}"] = (s.get(f"sr_a_{nm}", 0.0) / cnt) if cnt else None
            per[f"frac_{nm}"] = cnt / max(sum(s.get(f"sr_n_{k}", 0.0)
                                              for k in ("vis", "mask", "chg")), 1.0)
        # alpha_spread is the LIVENESS check. 3SR degenerates into full reuse if every
        # alpha is 1 and into no-reuse if every alpha is 0, and in both cases it still
        # produces a perfectly plausible accuracy. A spread of 0 means the gate is dead.
        seen = [v for v in (per["alpha_vis"], per["alpha_mask"], per["alpha_chg"])
                if v is not None]
        out.update({"vf_basis": model._lc_vf_basis, "gate_calls": s.get("sr_calls", 0),
                    "visible": model._lc_vis,
                    "masked_ramp": [model._lc_m_min, model._lc_m_max],
                    "changed_ramp": [model._lc_c_min, model._lc_c_max],
                    "mean_vf": s.get("sr_vf", 0.0) / c,
                    "mean_alpha": s.get("sr_alpha", 0.0) / c,
                    "alpha_spread": (max(seen) - min(seen)) if len(seen) > 1 else 0.0,
                    **per})
    return out
