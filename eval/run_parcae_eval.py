#!/usr/bin/env python
"""Evaluate SandyResearch Parcae looped LMs (arXiv:2604.12946) on tasks from the
user's lm-evaluation-harness fork (incl. my_tasks/), with a FIXED loop count.

Adapted from the proven attractor-eval drivers (run_batched_mc.py /
run_attractor_lm_eval.py), but importing from the parcae repo clone and handling
BOTH request types efficiently on one GPU:

  * loglikelihood (multiple_choice / *_cont): batched with right-padding.
    For a causal model right-padding is exact (a real token never attends to
    padding that follows it), and pinning num_steps removes the only other
    batch coupling.
  * generate_until (math word problems): batched greedy decode
    (--gen_batch_size, default 32) using LEFT-padding + the key-padding-mask
    support we added to the parcae clone's SDPA attention path (upstream
    ignored masks entirely), with the authors' ParcaeDynamicCache and EARLY
    STOPPING on the task's stop strings ("\n"). Validated against per-sample
    decoding with deterministic zero state-init: pad-invariant logits (3e-5 on
    a ~20 logit scale) and token-identical generations
    (eval/test_mask_correctness.py). --gen_batch_size 1 gives the legacy
    per-sample path.

Multi-GPU: launch under `accelerate launch --num_processes N` — lm-eval shards
every task's docs across ranks natively (lm.rank/world_size) and gathers
metrics to rank 0 via torch.distributed; rank 0 writes the output JSON.

The loop count is pinned on EVERY path. NB the released checkpoints have
recurrent_iteration_method="per-sequence", so plain Parcae.forward() draws
Poisson-sampled depths even in eval mode — we bypass that with explicit
num_steps= / num_steps_pair= arguments. Default 8 = config.mean_recurrence
used at training time.

The recurrent state is initialized from random noise on every forward
(state_init="like-init"), so logits carry a small stochastic component; we
seed torch for reproducibility (exact numbers depend on request order/batching,
statistically insignificant either way).

CROSS-STEP LOOP-STATE CARRY (opt-in, --mdm_carry; default off = unchanged).
The masked-diffusion sampler normally throws the loop state away after every
denoising step and re-draws h^(0) from noise. --mdm_carry warm instead feeds
step t the loop-EXIT state h^(S) of step t+1 (the immediately preceding
forward), which lets --mdm_carry_S cut the loop count on every step after the
first. --mdm_carry warm_scaled is the CONTROL (same content renormalised per
position to the ANALYTIC like-init magnitude std*sqrt(d_state)*emb_scale, which
is ~1.3% above an actual truncated-normal draw and lacks its ~2% per-position
spread -- kept analytic so it matches audit_xstep_state.py::like_init_norm;
expected to be a null, since ||h^(S)|| is ~120x a like-init draw at 370M).

CONTENT vs MAGNITUDE -- the 2x2 (--mdm_carry shuffled / scaled_noise).
"warm beats the equal-block no-carry baseline while warm_scaled does not" has TWO
opposite readings: (a) the carried state holds real information that only acts when
delivered at the loop's operating magnitude, or (b) the effect is mostly a
large-norm PERTURBATION and the content is irrelevant. Separating them needs the
missing cell -- no/wrong content AT NATURAL MAGNITUDE:

                        natural norm        init norm
  real content          warm                warm_scaled
  wrong content         shuffled            (approx off)
  no content            scaled_noise        off

  * --mdm_carry shuffled     h^(0) := the carry tensor ROLLED BY ONE along the BATCH
    dim, so sequence i receives sequence (i-1)'s exit state at its own natural
    magnitude. Tests whether the content is SEQUENCE-SPECIFIC. A roll of 1 on a B=1
    batch is the IDENTITY (it would silently be `warm`), so B=1 batches fall back to
    scaled_noise -- the same row of the 2x2 -- and are counted in
    carry_report()["shuffled_degenerate_B1_steps"] / ..._batches, with
    carry_arm_contaminated set; a --gen_batch_size 1 run of this arm IS scaled_noise
    and must not be filed as shuffled.
  * --mdm_carry scaled_noise h^(0) := a fresh like-init draw renormalised PER
    POSITION to ||h^(S)|| of the state that WOULD have been carried. THE DECISIVE
    CELL: magnitude alone, no content at all. MEASURED CAVEAT (370M, B=3, 24 steps):
    every step targets its own predecessor's norm, and that target COMPOUNDS -- 125x
    like-init on the first carried step (exactly warm's, since the uncarried first
    step is shared) but 3118x averaged over 23 steps, because a noise state at the
    carry magnitude is NOT a fixed point of the loop, while real content is (warm
    125.8x, shuffled 121.2x, both stationary). So this arm is magnitude-matched to
    warm only on its FIRST carried step; over a long denoising trajectory it is a
    LARGER perturbation than warm, and "scaled_noise ~= off" is then evidence
    against magnitude-as-mechanism only in the weak sense that even a bigger
    magnitude with no content does not help. Read
    carry_report()["h0_norm_over_like_init_carry_first"/"_last"] and
    ["h0_norm_carry_drift_last_over_first"] before interpreting the cell.
INTERPRETATION -- and note which half of it is CONDITIONAL. If scaled_noise approx
warm then the effect is MAGNITUDE, not content, and our own headline result is
reframed; that reading is safe, since an arm that overshoots warm's magnitude and
still matches its accuracy cannot be explained by content it does not have. The
converse is NOT symmetric: if scaled_noise approx off while warm beats off, "the
CONTENT is doing the work" only follows if this arm really was magnitude-matched,
i.e. if carry_report()["h0_norm_carry_drift_last_over_first"] is approx 1. At the
MEASURED drift (27.6x at 370M) scaled_noise ends the trajectory ~27x ABOVE warm's
operating magnitude, so a null there is equally consistent with "magnitude helps,
but only in a band around ||h^(S)||, and this arm left the band". Ruling that out
needs a THIRD arm that FREEZES the norm target at the first carried step's
||h^(S)|| -- NOT implemented. Until it is, quote the drift beside the accuracy and
treat scaled_noise approx off as evidence for content only in that weak sense.
shuffled is the arm that IS magnitude-matched (measured drift 0.998), so shuffled
vs warm is the clean content test; shuffled then splits "sequence-specific content"
from "any real loop-state content". No paper in the field has run this decomposition (0 of 7
surveyed even report the norm of the tensor they carry).

Block-forward counts are MEASURED with forward hooks, never derived from a
formula, and reported beside the wall clock. That instrumentation (12 forward
hooks + two cuda.synchronize per denoising step) is installed ONLY when a carry
is requested, so --mdm_carry off keeps the legacy code path, the legacy numerics
AND the legacy timing.

SCOPE -- generation only. The carry lives in _mdm_generate, i.e. it applies to
generate_until requests and NOTHING else. The loglikelihood/ELBO path (*_mc,
*_cont, CORE) is deliberately UNCARRIED: a single-forward ELBO estimate has no
cross-step structure to carry. So on a MIXED task list only the generative tasks
form a carry arm, and on an MC-ONLY task list a --mdm_carry run is identical to
--mdm_carry off. carry_report()["carry_scope"] states this, the report counts
loglikelihood_forwards separately from denoising_steps, and a run that never
carried anything prints a loud WARNING and sets carry_never_engaged=true.

RNG -- carried steps still draw (and discard) a like-init state, so torch-RNG
consumption is IDENTICAL to --mdm_carry off. Without that, every request scored
AFTER a generation pass in the same process would get a different noise draw:
measured up to 3.28 nats of movement on 4-way MC loglikelihoods, with argmax
flips, on tasks the carry provably cannot affect.

WHICH ARM IS THIS?  The UNCARRIED loop count (first executed step of each batch,
and any step whose carry --mdm_carry_dropout drops) is --mdm_carry_S0, default
--num_steps; the CARRIED loop count is --mdm_carry_S. Therefore:
  * --num_steps S --mdm_carry_S S --mdm_carry_S0 S  is the audit's
    SELF-CONSISTENT warm_S arm (audit_xstep_state.py::run_m3_traj_arm, published
    as M3.self_consistent). It is already measured at S=4: carry minus
    EQUAL-BLOCK no_carry = +0.00067 nats (1.3B val-prefix|teacher), +0.37291
    (val-prefix|greedy), -0.22921 (eval-faithful|greedy), -0.09863
    (eval-faithful|teacher) -- i.e. a null whose sign flips regime to regime.
  * It is NOT the arm behind the "warm_1 = 6.93126 / 72.6% of the depth gap at
    30% of the block cost" figures. Those come from a PROBE arm that consumed a
    state produced by an S=8 step (producer_S=8); audit_xstep_state.py's own
    flop_arm() attaches a cost_caveat saying the per-step cost is achievable
    only if the producer is itself run at that S, and run_m3 notes the probe arms
    UPPER-BOUND the deployable configuration. Do not quote 6.93126 as this
    sampler's prediction.
  * --num_steps 8 --mdm_carry_S 1 is a third thing: a HYBRID whose first step is
    S=8 and whose remaining steps are S=1, which the audit never scored. At
    small --mdm_gen_steps that one deep step dominates the block budget (measured
    at 370M, B=3: 12.7% of all blocks at 24 steps, 52.6% at 4, 76.9% at 2), so
    read block_forwards_uncarried before attributing a cost saving to the carry.
carry_report()["step_S_producer_hist"] records the (S, producer_S) pair of every
executed step, so the arm is identifiable from the results file alone.

CONTROL -- compare at EQUAL BLOCK COST. The audit paired carry against no_carry
at identical total_block_forwards_actual, and the same discipline applies here:
the control for --mdm_carry warm --mdm_carry_S k is --mdm_carry off --num_steps k
(both 4+4k+4 blocks/step at 370M; measured 12.000 vs 12.000 at k=1), NOT only
--mdm_carry off --num_steps 8 (40.000). The field to match across arms is
block_forwards_per_denoising_step -- and to MEASURE it on the control arm you must
pass --mdm_carry_account, because the accounting is otherwise not installed on the
off path (that is what keeps a default run untouched). The flag is numerically
inert: off + --mdm_carry_account is bit-identical to plain off. For a WALL-CLOCK row use the path-matched
baseline instead: --mdm_carry warm --mdm_carry_dropout 1.0 runs the hand-rolled
trunk on every step but drops every carry, and is bit-identical to off.

Usage (carry, the iso-block triple; keep --output_path distinct per arm -- the
auto-derived name now encodes the carry config, but an explicit path does not):
  python run_parcae_eval.py ... --arch ldlm --mdm_gen_steps 24 \
      --num_steps 8 --mdm_carry warm --mdm_carry_S 1 \
      --output_path $RES/<tag>_carrywarmS1.json
  python run_parcae_eval.py ... --arch ldlm --mdm_gen_steps 24 \
      --num_steps 1 --mdm_carry off --mdm_carry_account \
      --output_path $RES/<tag>_offS1_isoblock.json
  python run_parcae_eval.py ... --arch ldlm --mdm_gen_steps 24 \
      --num_steps 8 --mdm_carry off  --output_path $RES/<tag>_offS8.json

RELAY / LOOPHOLING CROSS-STEP CARRY (opt-in, --relay; default off = unchanged).
A THIRD, independent mechanism (arXiv 2605.22967 Eq.2 / 2510.19304), orthogonal to
both --mdm_carry (family A, the LOOP state h^(S), d_state) and --rcd (family B, a
soft token blended into the [MASK] embedding). Relay carries the previous denoising
step's TERMINAL HIDDEN STATE (ln_f's output, n_embd) and ADDS it to the next step's
token embedding through a trained affine LayerNorm:

    delta_t = LN_relay(h_{t+1});   x = Embed(x_t) + delta_t;   h_0 = 0

h_0 = 0 is a COLD START: the first denoising step of every batch parks nothing and is
bitwise a vanilla step. The shared math is eval/relay.py -- the SAME module
relay/train_relay_stage2.py trains against, so train and eval cannot drift.

THE TWO EXTRA PARAMETERS. A runs/ldlm-1_3b-relay2-*/ checkpoint contains
ln_relay.{weight,bias} ([n_embd] each), which the stock class does not have. The
driver therefore attaches model.ln_relay BEFORE load_state_dict whenever --relay on /
--relay_probe is passed, so those keys land as EXPECTED. Loading such a checkpoint
without the flag puts them in `unexpected` -- which this driver only PRINTS -- and the
trained gate is silently discarded, scoring the base model as a perfect-looking null.
--relay on therefore also asserts `not unexpected` AND that the two keys were really
present, so a non-relay checkpoint fails loudly instead of running at a fresh gate.

WHERE THE STATE COMES FROM. A forward hook on model.transformer.ln_f (parcae.py:245),
byte-for-byte the trainer's: its OUTPUT for --relay_site post_ln_f (Relay's tensor),
its INPUT for pre_ln_f (Loopholing's). NOT the h_exit returned by _mdm_forward -- that
is the LOOP state out of core_block_forward, a different tensor, a different mechanism
(--mdm_carry), whose scale-matched arm is a null and whose natural-scale arm is
destructive. The hook is registered per generation batch and ALWAYS removed (finally),
so the deliberately uncarried loglikelihood path can never see it.

SCOPE + ACCOUNTING. generate_until only, like --mdm_carry. Because a silently-off
carry is indistinguishable from a null, the invariant injections == forwards - 1 is
ASSERTED per batch (one fewer because of the cold start) and the aggregate is printed
as a `RELAY report (rank-local): {...}` JSON line, always, even when zero generative
batches ran.

Usage (relay):
  python run_parcae_eval.py --checkpoint_path $RUNS/ldlm-1_3b-relay2-relay_sg/checkpoints-DDPStrategy/step-XXXX \
      --model_name <cfg> --arch ldlm --mdm_gen_steps 24 --num_steps 4 --relay on
  ... --relay off --relay_probe        # measure the carry, inject nothing

Usage:
  export HF_DATASETS_TRUST_REMOTE_CODE=1
  export LM_EVAL_REPO=/path/to/lm-evaluation-harness   # provides my_tasks/ (custom tasks)
  python run_parcae_eval.py --model <local snapshot dir> --tasks svamp,variable_assignment_math_d0_mc \
      --num_fewshot 5 --num_steps 8 --batch_size 48 --max_gen_toks 24
"""
import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

# Repo layout. All three are overridable by environment variable so this file needs no
# editing on a new machine; the defaults assume eval/ sits inside the released repo.
#   PARCAE_REPO   the checkout providing parcae_lm/ and receval/ (default: this repo)
#   LM_EVAL_REPO  an lm-evaluation-harness checkout providing my_tasks/; only needed for
#                 the custom tasks, and only then is it chdir-ed into.
#   PARCAE_OUT_DIR  where --output_path defaults are written.
_HERE = Path(__file__).resolve().parent.parent
PARCAE_REPO = Path(os.environ.get("PARCAE_REPO", _HERE))
HARNESS_REPO = Path(os.environ["LM_EVAL_REPO"]) if os.environ.get("LM_EVAL_REPO") else None
OUT_DIR = Path(os.environ.get("PARCAE_OUT_DIR", _HERE / "results"))

sys.path.insert(0, str(PARCAE_REPO))


class Settings:
    """Minimal duck-typed stand-in for receval.settings.CLISettings."""

    def __init__(self, device, precision="bf16", seq_len=2048, rank=0, world_size=1):
        import torch
        self._torch = torch
        self.device = device
        self.device_type = "cuda" if "cuda" in str(device) else "cpu"
        self.precision = precision
        self.sequence_length = seq_len
        self.ddp_rank = rank
        self.ddp_world_size = world_size
        self.tasks = SimpleNamespace(lm_eval=SimpleNamespace(batch_size=1))

    def _get_autocast_context(self):
        if self.device_type == "cuda":
            dt = {"bf16": self._torch.bfloat16, "fp16": self._torch.float16,
                  "fp32": self._torch.float32}[self.precision]
            return self._torch.amp.autocast(device_type="cuda", dtype=dt)
        return nullcontext()


class _BlockCounter:
    """Counts ACTUAL transformer-block invocations via forward hooks.

    Used only by the --mdm_carry accounting.  A carry step at S=1 must cost
    n_prelude + n_core + n_coda block forwards, and the only honest way to say
    so is to count the calls: `iterate_forward`'s returned num_steps_* are
    floored per-batch means, and a formula would not notice a plumbing bug that
    silently ran the full loop.  Mirror of audit_xstep_state.py::BlockCounter.
    Hooks are numerically inert (they only increment a python int)."""

    GROUPS = (("prelude", "prelude"), ("core", "core_block"), ("coda", "coda"))

    def __init__(self, model):
        self.c = {k: 0 for k, _ in self.GROUPS}
        self.handles = []
        for key, attr in self.GROUPS:
            for m in getattr(model.transformer, attr):
                self.handles.append(m.register_forward_hook(self._mk(key)))

    def _mk(self, k):
        def hook(_mod, _inp, _out):
            self.c[k] += 1
        return hook

    def reset(self):
        for k in self.c:
            self.c[k] = 0

    def snap(self):
        d = dict(self.c)
        d["total"] = sum(self.c.values())
        return d

    def close(self):
        """Remove the hooks. Nothing calls this in a normal run (one LM per
        process), but a test harness that builds several LMs on ONE model object
        would otherwise stack a hook per instance and inflate the wall clock of
        whichever cell runs last."""
        for h in self.handles:
            h.remove()
        self.handles = []


# CONTENT x MAGNITUDE label per --mdm_carry arm (see the module docstring). Kept
# beside the flag so a results file is self-describing: the arm NAME does not say
# which cell of the 2x2 it is, and that is the whole point of the experiment.
_CARRY_2X2 = {
    "off":           ("none",            "like-init (fresh draw every step)"),
    "warm":          ("real",            "natural (h^(S) as produced)"),
    "warm_scaled":   ("real",            "like-init (renormalised per position)"),
    "shuffled":      ("wrong-sequence",  "natural (h^(S) of batch row i-1)"),
    "scaled_noise":  ("none",            "natural (noise renormalised to ||h^(S)||)"),
}


def build_lm_class(base_cls, torch):
    from tqdm import tqdm

    class ParcaeFixedLoopLM(base_cls):
        def __init__(self, model, tokenizer, settings, num_steps, batch_size, max_gen_cap,
                     gen_batch_size=32, arch="parcae", mdm_mc_num=64, mdm_gen_steps=None,
                     uniform_t_steps=8, uniform_mc_num=2, uniform_gen_steps=24,
                     mdm_carry="off", mdm_carry_S=None, mdm_carry_dropout=0.0,
                     mdm_carry_S0=None, mdm_carry_seed=None, mdm_carry_account=False,
                     rcd="off", rcd_T_res=1.0, rcd_gain=1.0, rcd_content="soft",
                     rcd_probe=False, rcd_topk=3, scmdm="off", relay_drift=False,
                     loopcarry="off", loopcarry_gamma=1.0,
                     loopcarry_vf_basis="maskable", loopcarry_visible=1.0,
                     loopcarry_masked=(0.6, 0.9), loopcarry_changed=(0.0, 0.3),
                     relay="off", relay_content="real", relay_gain=1.0,
                     relay_site="post_ln_f", relay_probe=False, relay_ln_eps=None,
                     relay_cold="skip", reveal_order="confidence"):
            super().__init__(model, tokenizer, settings)
            # ---- REVEAL ORDER (2026-10-26) -----------------------------------
            # The last known cross-site axis that alpha cannot see. We reveal the
            # most-confident masked positions; HoReKa's sampler reveals uniformly at
            # random (loopmdlm/diffusion.py:794-798). Under confidence order the loop
            # state decides WHICH positions commit, not only what they contain, so
            # attenuating the carry re-orders the commits; under random order the
            # commit set is independent of the state. Default is "confidence", which
            # is the historical path, bitwise unchanged.
            assert reveal_order in ("confidence", "random"), reveal_order
            self.reveal_order = reveal_order
            # PRIVATE CPU generator. A draw from the global stream here would shift
            # every subsequent noise draw and de-pair the carry arms -- the same trap
            # relay/train_relay_stage2.py:532-538 documents for its ctx mask.
            self._reveal_gen = torch.Generator()
            self._reveal_gen.manual_seed(0x5EED ^ (hash(reveal_order) & 0xFFFF))
            self.num_steps = num_steps
            self.batch_size = batch_size
            self.max_gen_cap = max_gen_cap
            self.gen_batch_size = gen_batch_size
            self.arch = arch  # "parcae" | "gpt" | "mdm" | "ldlm" | "uniform" | "uniform-looped"
            self.mdm_mc_num = mdm_mc_num
            self.uniform_t_steps = uniform_t_steps
            self.uniform_mc_num = uniform_mc_num
            self.uniform_gen_steps = uniform_gen_steps
            self.uniform_eps_lo = 1e-3
            self.uniform_eps_hi = 1e-4
            self.mdm_gen_steps = mdm_gen_steps
            if arch in ("mdm", "ldlm"):
                # mask token = last raw-vocab row; ids >= this are mask/padding rows
                self.mdm_mask_id = model.config.vocab_size - 1
            # ---- RCD, family B, arXiv 2601.22954 (opt-in; "off" == legacy) --------
            # ORTHOGONAL to --mdm_carry (family A, loop state). RCD rewrites the
            # INPUT EMBEDDING at still-masked positions; the carry rewrites h^(0).
            # Both may be set independently. See eval/rcd.py and
            # notes/xstep/RCD-INFERENCE.md.
            self.rcd = rcd
            self.rcd_T_res = float(rcd_T_res)
            self.rcd_gain = float(rcd_gain)
            self.rcd_content = rcd_content
            self.rcd_probe = bool(rcd_probe)
            self.scmdm = scmdm
            self.relay_drift = bool(relay_drift)
            self._drift_h1 = self._drift_prev = None
            self._drift_rows = []
            self._rcd_wte = None
            self._rcd_stats = None
            self.rcd_topk = int(rcd_topk)
            self.sm_gate = None
            self._scmdm_wte = None
            # ---- LOOP-STATE CARRY (eval/loopcarry.py) ---------------------------
            # Independent of --rcd/--scmdm: it replaces initialize_state, not the
            # embedding, so it composes with them rather than conflicting.
            self.loopcarry = loopcarry
            self._lc = None
            if loopcarry != "off":
                import loopcarry as _lc
                self._lc = _lc
                assert arch == "ldlm", "--loopcarry is ldlm/mdm only (it needs the loop)"
                _lc.install(model, mode=loopcarry, gamma=float(loopcarry_gamma),
                            mask_id=getattr(self, "mdm_mask_id", None),
                            visible=float(loopcarry_visible),
                            masked=tuple(loopcarry_masked),
                            changed=tuple(loopcarry_changed),
                            vf_basis=loopcarry_vf_basis)
                print(f"[LOOPCARRY] mode={loopcarry} gamma={loopcarry_gamma} "
                      f"installed on {type(model).__name__}", flush=True)
                # --mdm_carry routes generation through _ldlm_carry_forward, which
                # SUPPLIES h^(0) itself and never calls initialize_state -- the only
                # hook this mixin has. The two would not compose; they would silently
                # not compose, with --loopcarry becoming a no-op that still prints an
                # installed banner.
                assert mdm_carry in (None, "off"), (
                    f"--loopcarry {loopcarry} and --mdm_carry {mdm_carry} both own "
                    "h^(0); --mdm_carry bypasses initialize_state, so --loopcarry "
                    "would be a silent no-op. Pick one.")
                if loopcarry == "3sr":
                    print(f"[LOOPCARRY] 3SR gate: visible={loopcarry_visible} "
                          f"masked={tuple(loopcarry_masked)} "
                          f"changed={tuple(loopcarry_changed)} "
                          f"vf_basis={loopcarry_vf_basis} "
                          f"mask_id={getattr(self, 'mdm_mask_id', None)}", flush=True)
            if self.rcd != "off" or self.rcd_probe or self.scmdm != "off":
                import rcd as _rcdmod
                self._rcdmod = _rcdmod
                assert arch == "ldlm", "--rcd/--scmdm is ldlm/mdm only"
                if self.rcd != "off":
                    self._rcd_wte = _rcdmod.install(model)
                # ---- Soft-Masked DLM: the 3-scalar LEARNED gate ---------------------
                # It lives in the checkpoint as sm_gate.raw_{s,a,b}; if the arm was
                # trained with it, alpha must come from the gate, NOT from RCD's
                # parameter-free H/log V, or we would be evaluating a different method
                # from the one that was trained.
                if self.rcd_content == "topk":
                    g = _rcdmod.SoftMaskGate()
                    sd = {k.split("sm_gate.")[-1]: v for k, v in
                          (getattr(model, "_eval_extra_sd", None) or {}).items()
                          if "sm_gate." in k}
                    assert sd, ("--rcd_content topk needs the trained sm_gate weights; "
                                "none were found in the checkpoint (is this a softmdlm arm?)")
                    g.load_state_dict(sd)
                    self.sm_gate = g.to(next(model.parameters()).device).eval()
                    ws, wa, wb = g.omegas()
                    print(f"[SM] gate loaded: w_s={float(ws):.5f} w_a={float(wa):.4f} "
                          f"w_b={float(wb):.4f}", flush=True)
                # ---- SCMDM: the fusion IS the architecture -------------------------
                # There is no "carry off" in the RCD sense: the null is the paper's own
                # `0_sc` (an exact zero tensor) which STILL goes through the fusion,
                # because fuse(concat[e,0]) != e.  --scmdm zero therefore gives the
                # method's own Table-A analogue, and --scmdm on gives Table B.
                if self.scmdm != "off":
                    import carry_papers as _cp
                    self._cp = _cp
                    self._scmdm_wte = model.transformer.wte
                    assert hasattr(self._scmdm_wte, "proj_sc"), (
                        "--scmdm needs a checkpoint whose embedding carries proj_sc")
                    print(f"[SCMDM] fusion active, mode={self.scmdm}", flush=True)
            # ---- RELAY / Loopholing carry, family C (opt-in; "off" == legacy) ------
            # IDENTITY GUARANTEE: with relay="off" and relay_probe=False every line
            # below the `if` is skipped -- no import, no class swap, no LayerNorm
            # lookup, no stats dict -- so the default path is what it was before this
            # block existed. _relay_stats stays None, and that single `is None` test is
            # the ONLY thing the default generation path pays (see
            # _batched_greedy_decode).
            self.relay = relay
            self.relay_content = relay_content
            self.relay_gain = float(relay_gain)
            self.relay_site = relay_site
            self.relay_probe = bool(relay_probe)
            self.relay_ln_eps = relay_ln_eps
            # COLD START CONVENTION. "skip" (default, and every number in results/ to
            # date) parks nothing on a trajectory's first step, so that step is bitwise a
            # vanilla step. "zeros" is LDDM's: dit_lddm.py:487-488 turns a missing
            # predecessor into zeros_like(x) and STILL runs the LayerNorm, injecting
            # LN(0) = beta. The two coincide only while beta == 0 -- true at init, false
            # after training (our relayanneal checkpoints: ||beta|| = 0.4222 / 0.6262).
            # Loopholing checkpoints MUST be evaluated with zeros; they were trained with
            # beta as the "no predecessor" token and never saw an uninjected step.
            assert relay_cold in ("skip", "zeros"), relay_cold
            self.relay_cold = relay_cold
            self._relaymod = None
            self._relay_wte = None
            self._relay_stats = None      # truthy <=> relay requested; see relay_report
            self._relay_stash = None      # the ln_f hook's drop box, owned per batch
            if self.relay != "off" or self.relay_probe:
                import relay as _relaymod
                self._relaymod = _relaymod
                assert arch == "ldlm", "--relay is ldlm only (the looped trunk)"
                assert relay_site in _relaymod.SITES, relay_site
                assert relay_content in _relaymod.CONTENT_MODES, relay_content
                # Both RCD and Relay reassign model.transformer.wte.__class__; whichever
                # installs LAST wins and the other is silently inert. Refuse the combo.
                assert self.rcd == "off", (
                    "--rcd on and --relay on both swap model.transformer.wte.__class__; "
                    "the second install silently disables the first. Run them as "
                    "separate arms.")
                assert hasattr(model, "ln_relay"), (
                    "--relay/--relay_probe but the model has no ln_relay: the driver "
                    "must attach it BEFORE load_state_dict (see main()), otherwise the "
                    "checkpoint's ln_relay.* keys land in `unexpected` and the trained "
                    "gate is silently discarded.")
                # Initialised HERE, not lazily in the generation loop: an RCD-shaped bug
                # (stats built only inside _mdm_generate) made the report vanish on a
                # loglikelihood-only task list and forced a full rerun. A non-empty dict
                # from __init__ guarantees relay_report() always fires.
                self._relay_stats = {
                    "relay": self.relay, "content": self.relay_content,
                    "gain": self.relay_gain, "site": self.relay_site,
                    "probe": self.relay_probe, "ln_eps": self.relay_ln_eps,
                    "cold": self.relay_cold,
                    "batches": 0, "forwards": 0, "cold_starts": 0,
                    "cold_zeros_parked": 0,
                    "deltas_built": 0, "injections": 0,
                    "shuffled_degenerate_B1_batches": 0,
                    "n_stat_steps": 0, "sum": {}, "steps": [],
                }
                if self.relay != "off":
                    self._relay_wte = _relaymod.install(model)
            # ---- cross-step loop-state carry (opt-in; "off" == legacy behaviour) ----
            self.mdm_carry = mdm_carry
            self.mdm_carry_S = mdm_carry_S
            self.mdm_carry_S0 = mdm_carry_S0      # loop count on UNCARRIED steps
            self.mdm_carry_dropout = float(mdm_carry_dropout)
            # Opt-in measurement on the --mdm_carry off path. Needed because the
            # EQUAL-BLOCK control arm (off at --num_steps k) has to report the same
            # measured blocks/step as the carry arm it is matched against, and the
            # instrumentation is otherwise not installed there at all. Numerically
            # inert (hooks increment a python int; syncs only order kernels), proven
            # bit-identical, but it does add hooks + 2 device barriers per step, so it
            # is NOT on by default and a run using it is not timing-comparable to the
            # recorded pre-carry runs.
            self.mdm_carry_account = bool(mdm_carry_account)
            # CONTENT x MAGNITUDE 2x2: warm/warm_scaled carry the REAL predecessor
            # state, shuffled carries ANOTHER BATCH ROW's, scaled_noise carries NO
            # content at all (fresh noise at the carry's magnitude -- the decisive
            # cell). All four are the same code path; only h^(0) differs.
            assert mdm_carry in ("off", "warm", "warm_scaled",
                                 "shuffled", "scaled_noise"), mdm_carry
            # Validate UNCONDITIONALLY: an out-of-range dropout or a stray
            # --mdm_carry_S left over in a job script must not slip through just
            # because the carry happens to be off in this cell of a sweep.
            assert 0.0 <= self.mdm_carry_dropout <= 1.0, mdm_carry_dropout
            # S == 0 is a REAL arm (pure carry: the state is passed straight to
            # contract_state/C/coda and never advances), so it is allowed on
            # CARRIED steps only -- an uncarried step at S=0 would feed raw noise
            # to the readout. Never let 0 be absorbed as "unset" (a truthiness
            # fallback did exactly that and recorded mdm_carry_S: 0 for an S=8 run).
            assert mdm_carry_S is None or mdm_carry_S >= 0, mdm_carry_S
            assert mdm_carry_S0 is None or mdm_carry_S0 >= 1, mdm_carry_S0
            if mdm_carry != "off":
                assert arch == "ldlm", (
                    f"--mdm_carry {mdm_carry} needs the LOOPED trunk (--arch ldlm); "
                    f"arch={arch} has no loop state to carry")
            # per-position L2 norm of a like-init h^(0) draw = std * sqrt(d_state)
            # * emb_scale (initialize_state applies emb_scale too, parcae.py:626-627);
            # the magnitude the loop was TRAINED to receive at iteration 0, and the
            # target warm_scaled renormalises to. NB this is the ANALYTIC value, ~1.3%
            # above the mean norm of an actual +-3sigma truncated-normal draw, and it
            # is deliberately kept analytic to match audit_xstep_state.py::like_init_norm
            # (which omits emb_scale; the two agree while emb_scale == 1, as here).
            self._carry_like_init_norm = None
            if arch == "ldlm":
                import math as _m
                self._carry_like_init_norm = (
                    float(model.config.init.get_std("embedding"))
                    * _m.sqrt(int(model.config.recurrent_embedding_dimension))
                    * float(getattr(model, "emb_scale", 1.0)))
            self._blk = None          # lazily built _BlockCounter (needs .transformer)
            self._blk_tried = False
            # --mdm_carry_dropout draws from --seed, not a hardcoded constant, and is
            # re-keyed PER BATCH so the realised drop pattern does not depend on task
            # order / --limit / world_size (it did, from one process-lifetime Random).
            self._carry_seed = 20260904 if mdm_carry_seed is None else int(mdm_carry_seed)
            self._carry_stats = {
                "mdm_carry": mdm_carry, "mdm_carry_S": mdm_carry_S,
                "mdm_carry_S0": mdm_carry_S0,
                # which cell of the CONTENT x MAGNITUDE 2x2 this arm is
                "carry_content": _CARRY_2X2[mdm_carry][0],
                "carry_magnitude": _CARRY_2X2[mdm_carry][1],
                # `shuffled` on a B=1 batch: a roll of 1 is the IDENTITY there, so the
                # arm would silently become `warm`. Those steps fall back to
                # scaled_noise (same row of the 2x2) and are counted here, because a
                # tail batch of one must not be able to mislabel the arm.
                "shuffled_degenerate_B1_batches": 0,
                "shuffled_degenerate_B1_steps": 0,
                "mdm_carry_account": self.mdm_carry_account,
                "mdm_carry_dropout": self.mdm_carry_dropout,
                "mdm_carry_dropout_seed": self._carry_seed,
                "num_steps": num_steps, "denoising_steps": 0, "steps_with_carry": 0,
                "carry_dropped": 0, "wall_s_forwards": 0.0, "wall_s_total": 0.0,
                "block_forwards": {"prelude": 0, "core": 0, "coda": 0, "total": 0},
                # split so the mean blocks/step can be decomposed: a hybrid arm's
                # un-carried full-depth first step is not a cost of the carry.
                "block_forwards_carried": {"prelude": 0, "core": 0, "coda": 0, "total": 0},
                "block_forwards_uncarried": {"prelude": 0, "core": 0, "coda": 0, "total": 0},
                # (S, producer_S) of every executed step -- producer_S is the S at
                # which the state this step CONSUMED was produced (None = fresh noise).
                # This is what distinguishes the deployable self-consistent arm from
                # the audit's producer_S=8 probe arm.
                "step_S_producer_hist": {},
                "h0_norm_sum_fresh": 0.0, "n_fresh": 0,
                "h0_norm_sum_carry": 0.0, "n_carry": 0,
                # The MEAN over a batch's steps hides a DRIFT along the denoising
                # trajectory, and the drift is the thing that decides whether an arm
                # is magnitude-matched: a fresh-noise state renormalised to ||h^(S)||
                # is NOT a fixed point of the loop (measured at 370M, --mdm_carry
                # scaled_noise: 125x like-init on the first carried step, 3118x mean
                # over 23 steps), whereas real content -- warm and shuffled -- is
                # roughly stationary. Track the endpoints so a results file discloses
                # it instead of averaging it away.
                "h0_norm_first_carry": None, "h0_norm_last_carry": None,
                "h0_norm_max_carry": None,
                "like_init_norm_analytic": self._carry_like_init_norm,
                "batches": 0, "sequences": 0,
                # loglikelihood forwards are NOT carried (see the module docstring);
                # counted so a results file discloses how much of the run was uncarried.
                "loglikelihood_forwards": 0,
            }

        # ---- MDM: bidirectional forward (right-pad REQUIRES the key-padding mask) --
        def _mdm_forward(self, ids, kpm, h_init=None, num_steps=None, want_norm=False,
                         h_init_mode=None):
            # h_init / num_steps / want_norm are used ONLY by the opt-in --mdm_carry
            # path; with the defaults this method is byte-for-byte the legacy one,
            # including its torch-RNG consumption (model.forward draws its own h^(0)
            # inside initialize_state, so re-routing it would shift every later draw).
            # Dispatch on h_init/num_steps ONLY -- there used to be a want_state flag
            # that switched the dispatch but not the return type, so `num_steps=`
            # alone silently returned a 3-tuple where a caller expected logits.
            # h_init_mode only REINTERPRETS an h_init that is already being passed
            # ("scaled_noise" = use it as a per-position norm target, not as content),
            # so it never widens the dispatch condition and the default stays legacy.
            if h_init is not None or num_steps is not None:
                return self._ldlm_carry_forward(ids, kpm, h_init, num_steps, want_norm,
                                                h_init_mode)
            with torch.no_grad(), self.settings._get_autocast_context():
                if self.arch == "ldlm":
                    # pin the loop count: parcae's per-sequence sampler is stochastic
                    # even in eval mode (see README trap)
                    out = self.model.forward(ids, attention_mask=kpm, return_logits=True,
                                             num_steps_pair=torch.tensor([self.num_steps, 0]))
                else:
                    out = self.model.forward(ids, attention_mask=kpm, return_logits=True)
                return out["logits"]

        # ---- carry path: hand-rolled trunk so h^(0) can be SUPPLIED ---------------
        def _ldlm_carry_forward(self, ids, kpm, h_init, num_steps, want_norm=False,
                                h_init_mode=None):
            """Mirror of Parcae.forward with the initialize_state() call replaced by
            a caller-supplied state.  Necessary because Parcae.iterate_forward always
            calls initialize_state() itself and accepts no state argument
            (parcae_lm/models/parcae/parcae.py:297-303), so there is no hook.  This
            is the same construction as receval's own second copy of the loop
            (receval/models/parcae.py:104-127), eval/run_core_suite.py::
            ldlm_trunk_masked_logprobs and eval/audit_xstep_state.py::ldlm_forward
            (which asserts it reproduces model.forward's logits).

            Returns (logits, h_exit, h0_norm_mean | None).  h_init=None -> the
            model's own like-init draw, i.e. an exact re-implementation of the
            default forward (verified bit-identical on the real 370M checkpoint via
            --mdm_carry warm --mdm_carry_dropout 1.0).

            h_init_mode="scaled_noise" (--mdm_carry scaled_noise) uses h_init as a
            per-position NORM TARGET only and feeds the like-init draw instead -- see
            below for why that construction has to live in here rather than at the
            call site.
            """
            from parcae_lm.modules.depth_attention import make_depth_state
            # A mode with no state is meaningless (and would silently be the default
            # arm); reject it rather than ignore it.
            assert h_init_mode in (None, "scaled_noise"), h_init_mode
            assert h_init_mode is None or h_init is not None, h_init_mode
            model = self.model
            S = int(self.num_steps if num_steps is None else num_steps)
            # S=0 is the pure-carry arm (h^(0) goes straight to the readout); it is
            # only meaningful when a state was actually supplied.
            assert S >= 0, S
            assert S >= 1 or h_init is not None, (
                f"S={S} with no carry would feed raw noise to the readout")
            assert getattr(model, "time_embed", None) is None, (
                "time_conditioning models inject diffusion_t into the prelude input; "
                "this trunk copy does not, so --mdm_carry is ldlm-only")
            with torch.no_grad(), self.settings._get_autocast_context():
                x = model.transformer.wte(ids)
                if model.emb_scale != 1:                        # == 1.0 for these ckpts
                    x = x * model.emb_scale
                freqs = model.freqs_cis[:, :ids.shape[1]]
                # side channel #1: core/coda value embeddings re-index the CURRENT ids
                # off `self` (parcae.py:211 written, :446 read). Unset -> stale ids.
                model._current_input_ids = ids
                for i, blk in enumerate(model.transformer.prelude):
                    ve = model.value_embeds[str(i)] if str(i) in model.value_embeds else None
                    x = blk(x, freqs, kpm, ve=(ve(ids) if ve is not None else None))
                if model.config.prelude_norm:
                    x = model.transformer.ln_prelude(x)
                e = x                                  # "e": re-injected every iteration
                # ALWAYS draw, even when the draw is then discarded: this is the one
                # thing that keeps torch-RNG consumption identical to --mdm_carry off,
                # so every request scored later in the same process (the *_mc / CORE
                # loglikelihoods) is unaffected by whether the carry is on. Costs one
                # trunc_normal draw per carried step, which the off arm pays anyway.
                h_fresh = model.initialize_state(e)
                if h_init is None:
                    h = h_fresh
                else:
                    h_sup = h_init.to(device=e.device, dtype=e.dtype)
                    if h_init_mode is None:
                        h = h_sup
                    else:
                        # THE DECISIVE 2x2 CELL (--mdm_carry scaled_noise): NO content,
                        # NATURAL magnitude. The noise is the like-init draw we just
                        # took and would otherwise discard, so RNG consumption is still
                        # exactly one draw per step -- identical to --mdm_carry off,
                        # which is the invariance the loglikelihood path depends on.
                        # Built HERE and not at the call site because initialize_state
                        # accepts no state argument, so the only like-init draw for
                        # THIS forward exists inside this trunk copy (warm_scaled's
                        # renormalisation lives at the call site for the mirror reason:
                        # it needs no draw). Norms in fp32 -- the magnitude IS the
                        # controlled variable here, so a bf16 reduction over d_state is
                        # not good enough; the multiply stays in the model dtype so no
                        # fp32 [B, L, d] copy is materialised in the timed region.
                        _vn = torch.linalg.vector_norm
                        _sc = (_vn(h_sup, dim=-1, keepdim=True, dtype=torch.float32)
                               / _vn(h_fresh, dim=-1, keepdim=True,
                                     dtype=torch.float32).clamp_min(1e-12))
                        h = h_fresh * _sc.to(h_fresh.dtype)
                # side channel #2: depth-attention anchors live for ONE forward pass
                # (parcae.py:303-305). Unset -> depth attention silently DISABLED,
                # while it was on during training. Both channels must be set here.
                model._depth_state = make_depth_state(model.config,
                                                      len(model.transformer.core_block))
                # Diagnostic only, and NOT free at production shapes (a full fp32
                # [B, L, d] materialisation plus a .item() sync inside the timed
                # region), so the caller asks for it on the first batch only. Masked
                # to REAL positions: right-padding columns are excluded from attention
                # and sit ~7% below real ones, which biased the reported ratio by up
                # to 3% on ragged batches.
                h0_norm = self._carry_h0_norm(h, kpm) if want_norm else None
                total = torch.tensor(S, device=ids.device)
                for s in range(S):
                    h = model.core_block_forward(h, e, freqs, kpm,
                                                 step=torch.tensor(s, device=ids.device),
                                                 total_steps=total)
                y = model.transformer.C(model.contract_state(h))
                # coda value embeddings are keyed n_prelude + n_core + i, NOT
                # n_prelude + i (parcae.py:234-236) -- an easy silent off-by-4.
                off = (model.config.n_layers_in_prelude
                       + model.config.n_layers_in_recurrent_block)
                for i, blk in enumerate(model.transformer.coda):
                    k = str(off + i)
                    ve = model.value_embeds[k] if k in model.value_embeds else None
                    y = blk(y, freqs, kpm, ve=(ve(ids) if ve is not None else None))
                y = model.transformer.ln_f(y)
                # head exactly as Parcae.forward's labels=None branch (parcae.py:262-276)
                if model.config.use_fused_head == "full-triton":
                    W = (model.lm_head.weight.T if model.config.tie_embeddings
                         else model.lm_head.weight)
                    logits = torch.matmul(y, W).float() * model.config.init.logit_scale
                else:
                    logits = model.lm_head(y).float() * model.config.init.logit_scale
                if getattr(model.config, "logit_softcap", None) is not None:
                    c = model.config.logit_softcap
                    logits = c * torch.tanh(logits / c)
            # detach: the state outlives this forward and must not hold a graph;
            # clone happens at the call site, after any renormalisation.
            return logits, h.detach(), h0_norm

        @staticmethod
        def _mdm_ll_patterns(lc, mc_num, rng):
            """Mask patterns + weights for the discrete MDM ELBO
            E_{l~U{1..L}} E_{|S|=l} [(L/l) sum_{i in S} log p(x_i | x_~S)].
            Exact enumeration for lc <= 3 (<= 7 forwards), Monte Carlo otherwise.
            Returns [(positions_tuple, weight)]; the estimate is
            sum_patterns w * sum_{i in S} log p_i."""
            import itertools
            if lc <= 3:
                pats = []
                for l in range(1, lc + 1):
                    subsets = list(itertools.combinations(range(lc), l))
                    w = (1.0 / lc) * (1.0 / len(subsets)) * (lc / l)
                    pats.extend((s, w) for s in subsets)
                return pats
            pats = []
            for _ in range(mc_num):
                l = rng.randint(1, lc)
                s = tuple(rng.sample(range(lc), l))
                pats.append((s, (1.0 / mc_num) * (lc / l)))
            return pats

        def _mdm_loglikelihood(self, requests):
            # LEAK GUARD: RCD's context is module state and this path also calls
            # wte. A stale context would silently corrupt every likelihood/MC
            # score in the process. rcd.py clears it one-shot; assert it held.
            if self._rcd_wte is not None:
                assert self._rcd_wte._rcd is None, "RCD context leaked into loglikelihood"
            # Same guard for RELAY: its delta is module state on the SAME wte, and this
            # path is deliberately uncarried. relay.py clears it one-shot; assert it held.
            # (No-op with --relay off: _relay_wte is None.)
            if self._relay_wte is not None:
                assert self._relay_wte._relay is None, (
                    "RELAY carry leaked into the loglikelihood path")
            # Same guard for the LOOP-STATE carry, which is class state on the model and
            # is therefore live on EVERY forward, not only _mdm_generate's. Without this
            # a likelihood chunk would start from whatever loop state the last generated
            # batch happened to exit with -- and under 3sr it would also inherit that
            # batch's _lc_maskable, giving vf the wrong denominator for every row here.
            # This path is deliberately uncarried, exactly as RCD's and RELAY's are.
            if self._lc is not None:
                self._lc.reset(self.model)
            import random as _random
            from collections import defaultdict
            rng = _random.Random(4242 + self._rank)
            maxlen = self.max_length
            prepared, trivial = [], {}
            for idx, req in enumerate(requests):
                context, continuation = req.args
                ctx = self.tok_encode(context)
                full = self.tok_encode(context + continuation)
                if ctx != full[:len(ctx)]:
                    context = context.rstrip()
                    ctx = self.tok_encode(context)
                    full = self.tok_encode(context + continuation)
                cont_len = len(full) - len(ctx)
                if cont_len <= 0:
                    trivial[idx] = (0.0, True)
                    continue
                cstart = len(ctx)
                if len(full) > maxlen:
                    overflow = len(full) - maxlen
                    full = full[overflow:]
                    cstart -= overflow
                prepared.append((idx, full, cstart, cont_len))
            # rows: (req_idx, full, mask_positions_abs, weight, is_greedy_row)
            rows = []
            for idx, full, cstart, lc in prepared:
                for pos, w in self._mdm_ll_patterns(lc, self.mdm_mc_num, rng):
                    rows.append((idx, full, tuple(cstart + p for p in pos), w, False))
                rows.append((idx, full, tuple(range(cstart, cstart + lc)), 0.0, True))
            rows.sort(key=lambda r: len(r[1]))
            ll_sum = defaultdict(float)
            greedy_ok = {}
            mask_id = self.mdm_mask_id
            for start in range(0, len(rows), self.batch_size):
                chunk = rows[start:start + self.batch_size]
                blen = max(len(r[1]) for r in chunk)
                ids = torch.zeros((len(chunk), blen), dtype=torch.long, device=self.device)
                kpm = torch.zeros((len(chunk), blen), dtype=torch.bool, device=self.device)
                for i, (_, full, mpos, _, _) in enumerate(chunk):
                    ids[i, :len(full)] = torch.tensor(full, device=self.device)
                    kpm[i, :len(full)] = True
                    ids[i, list(mpos)] = mask_id
                # scope disclosure only (an int increment, provably inert): the carry
                # is a generate_until feature and this path is deliberately uncarried.
                self._carry_stats["loglikelihood_forwards"] += 1
                logits = self._mdm_forward(ids, kpm)
                logits[..., self.mdm_mask_id:] = float("-inf")  # SUBS: mask/pad rows never predicted
                logprobs = torch.log_softmax(logits.float(), dim=-1)
                for i, (idx, full, mpos, w, is_g) in enumerate(chunk):
                    tgt = torch.tensor([full[p] for p in mpos], device=self.device)
                    pos = torch.tensor(list(mpos), device=self.device)
                    lp = logprobs[i, pos, tgt]
                    if is_g:
                        greedy_ok[idx] = bool((logprobs[i, pos].argmax(-1) == tgt).all())
                    else:
                        ll_sum[idx] += w * lp.sum().item()
            results = [None] * len(requests)
            for k, v in trivial.items():
                results[k] = v
            for idx, *_ in prepared:
                results[idx] = (ll_sum[idx], greedy_ok.get(idx, False))
            return results

        def _mdm_generate(self, token_lists, max_toks, until):
            import math as _math
            B = len(token_lists)
            mask_id = self.mdm_mask_id
            L = max(len(t) for t in token_lists) + max_toks
            ids = torch.zeros((B, L), dtype=torch.long, device=self.device)
            kpm = torch.zeros((B, L), dtype=torch.bool, device=self.device)
            spans = []
            for i, t in enumerate(token_lists):
                ids[i, :len(t)] = torch.tensor(t, device=self.device)
                ids[i, len(t):len(t) + max_toks] = mask_id
                kpm[i, :len(t) + max_toks] = True
                spans.append((len(t), len(t) + max_toks))
            steps = self.mdm_gen_steps or max_toks
            per_step = _math.ceil(max_toks / steps)
            still = ids == mask_id
            if self._lc is not None:
                # COLD START, every batch: without this, step 1 of batch N+1 inherits the
                # LAST loop state of batch N -- a cross-batch leak that would read as a win.
                self._lc.reset(self.model)
            if self.scmdm != "off":
                # COLD START, every batch: clearing the carry makes step 1 fall back to
                # the paper's `0_sc` inside SCMDMEmbedding.forward.  Without this the
                # first step of batch N+1 would silently inherit the LAST step of batch N.
                self._scmdm_wte._scmdm = None
            if self.rcd != "off" or self.rcd_probe:
                if self._rcd_stats is None:
                    self._rcd_stats = {}
                self._rcd_prev_pred = None
                if self._rcd_wte is not None:
                    self._rcd_wte._rcd = None      # COLD START, every batch
            # ---- RELAY: h_0 = 0 at EVERY batch boundary (mirrors the RCD reset above)
            # relay_h = None IS the cold start: nothing is parked before the first
            # executed forward of this batch, so that step is bitwise a vanilla step.
            # IDENTITY: with --relay off and no --relay_probe, _relay_stats is None ->
            # relay_live is False and every relay branch in this method is skipped.
            relay_live = self._relay_stats is not None
            relay_on = relay_live and self.relay != "off"
            relay_h = None            # h_{t+1}, the PRECEDING step's terminal state
            relay_fwds = 0            # forwards executed in THIS batch
            relay_built = 0           # deltas BUILT in THIS batch (probe builds too)
            relay_parked = 0          # deltas handed to the wte in THIS batch
            relay_inj0 = 0            # wte injection counter at the batch boundary
            if relay_live:
                rst = self._relay_stats
                assert self._relay_stash is not None, (
                    "RELAY: _mdm_generate was reached without the ln_f capture hook; "
                    "it must be entered through _relay_mdm_generate")
                self._relay_stash.pop("h", None)   # never inherit another batch's state
                rst["batches"] += 1
                if self.relay_content == "shuffled" and B < 2:
                    # relay.make_delta rolls along the BATCH dim; a roll of 1 on B=1 is
                    # the IDENTITY, i.e. `real` under a shuffled label. Disclosed, as the
                    # --mdm_carry shuffled arm discloses the same degeneracy.
                    rst["shuffled_degenerate_B1_batches"] += 1
                if self._relay_wte is not None:
                    self._relay_wte._relay = None          # COLD START, every batch
                    self._drift_h1 = self._drift_prev = None   # drift is per-trajectory
                    relay_inj0 = int(self._relay_wte.__class__._relay_calls)
            # ---- cross-step carry bookkeeping (inert when --mdm_carry off) --------
            # L, kpm and the freqs_cis slice are CONSTANT across denoising steps and
            # only `ids` mutates (in place), so a carried [B, L, d_state] state stays
            # positionally aligned with no re-indexing; the shape is asserted anyway.
            st = self._carry_stats
            batch_index = st["batches"]
            st["batches"] += 1
            st["sequences"] += B
            # `shuffled` degenerates on a B=1 batch (a roll of 1 is the identity);
            # counted per batch here and per step below, so the JSON discloses how
            # much of a shuffled arm was actually scaled_noise.
            if self.mdm_carry == "shuffled" and B < 2:
                st["shuffled_degenerate_B1_batches"] += 1
            # Instrumentation ONLY when a carry is requested: with --mdm_carry off the
            # default path must keep its legacy TIMING too, not just its numerics
            # (12 permanent forward hooks + 2 device barriers per step are cheap but
            # they are not nothing, and this driver's wall clock is a reported number).
            acct = self.mdm_carry != "off" or self.mdm_carry_account
            blk = self._carry_counter() if acct else None
            # h^(0) magnitude is a plumbing diagnostic; measure it on the FIRST batch
            # only (see _ldlm_carry_forward) so production runs do not pay for it.
            want_norm = acct and batch_index == 0
            # dropout stream keyed by (--seed, rank, batch) -> reproducible whatever
            # the task order, --limit or world_size
            drng = (self._carry_rng(batch_index)
                    if acct and self.mdm_carry_dropout > 0.0 else None)
            carry = None      # h^(S) of the IMMEDIATELY PRECEDING denoising step
            prev_S = None     # the S that PRODUCED the state now sitting in `carry`
            t_batch = time.perf_counter()
            for _ in range(steps):
                if not still.any():
                    break
                if blk is not None:
                    blk.reset()   # count THIS forward only (loglikelihood shares hooks)
                had_carry = False
                mode = None       # h_init_mode passed to _mdm_forward (2x2 arms)
                content = None    # 2x2 CONTENT channel label for step_S_producer_hist
                if acct:
                    self._carry_sync()
                # ---- RELAY: park delta_t = gain * LN_relay(h_{t+1}) for THIS forward
                # RelayEmbedding consumes it ONE-SHOT inside the next wte call, so it is
                # parked immediately before the forward. relay_h is None on the batch's
                # first executed step (h_0 = 0), so that step parks nothing. In probe
                # mode the delta is BUILT and MEASURED but never parked.
                # IDENTITY: not reached with --relay off and no --relay_probe.
                if relay_live and relay_h is not None:
                    # no_grad: ln_relay.weight still requires_grad in eval, so without it
                    # every delta would carry a live LayerNorm autograd node (pinned
                    # until the wte consumes it). The trainer deliberately builds the
                    # delta OUTSIDE no_grad -- that is the one place train and eval must
                    # differ, because there the gate has to receive gradient.
                    with torch.no_grad():
                        _rdelta = self._relaymod.make_delta(
                            relay_h, self.model.ln_relay,
                            content=self.relay_content, gain=self.relay_gain)
                    relay_built += 1
                    # ---- CARRY DRIFT (inference-only diagnostic) ------------------
                    # The trainer hands the model a carry produced by a CARRY-FREE pass
                    # (wte._relay = None before pass 1), i.e. chain length 1. Here the
                    # chain is as long as the denoising trajectory. This logs how far the
                    # carry has moved from that first-hop distribution, which is the only
                    # direct evidence for whether that train/deploy mismatch is real on
                    # THIS model -- and, if it saturates, what training chain length would
                    # suffice (a toy residual+LN map saturates by ~hop 6).
                    if getattr(self, "relay_drift", False):
                        _hf = relay_h.detach().float()
                        _hm = _hf.mean(dim=tuple(range(_hf.dim() - 1)))   # [D]
                        if self._drift_h1 is None:
                            self._drift_h1, self._drift_prev = _hm.clone(), _hm.clone()
                        else:
                            _c1 = float(torch.nn.functional.cosine_similarity(
                                _hm[None], self._drift_h1[None]))
                            _cp = float(torch.nn.functional.cosine_similarity(
                                _hm[None], self._drift_prev[None]))
                            self._drift_rows.append((relay_built, _c1, _cp,
                                                     float(_hf.norm(dim=-1).mean())))
                            self._drift_prev = _hm.clone()
                    if relay_on:
                        self._relay_wte._relay = _rdelta   # consumed by the next wte call
                        relay_parked += 1
                    self._relay_accumulate(relay_h, _rdelta)
                    del _rdelta
                elif relay_live:
                    self._relay_stats["cold_starts"] += 1
                    # LDDM's cold start: inject LN(0) = beta rather than nothing. Built
                    # through the SAME make_delta so content/gain/ln_eps apply identically
                    # -- a zeros carry under content="zero" would give literal 0 (the
                    # FLOP-matched inert control), which is the behaviour we are NOT
                    # reproducing. The zeros tensor is [B, L, n_embd] because that is the
                    # shape ln_relay normalises over; LN maps it to beta broadcast.
                    if self.relay_cold == "zeros":
                        with torch.no_grad():
                            _z = torch.zeros(
                                ids.shape[0], ids.shape[1],
                                self.model.ln_relay.normalized_shape[0],
                                device=ids.device, dtype=self.model.ln_relay.weight.dtype)
                            _rdelta = self._relaymod.make_delta(
                                _z, self.model.ln_relay,
                                content=self.relay_content, gain=self.relay_gain)
                        relay_built += 1
                        self._relay_stats["cold_zeros_parked"] += 1
                        if relay_on:
                            self._relay_wte._relay = _rdelta
                            relay_parked += 1
                        del _z, _rdelta
                t_fwd = time.perf_counter()
                if self.mdm_carry == "off":
                    logits = self._mdm_forward(ids, kpm)          # legacy path, untouched
                    S = None
                else:
                    use = carry
                    if (use is not None and drng is not None
                            and drng.random() < self.mdm_carry_dropout):
                        use = None                    # robustness diagnostic: drop it
                        st["carry_dropped"] += 1
                    if use is not None:
                        # [B, L, recurrent_embedding_dimension], aligned position-wise
                        assert use.shape == (B, L, self.model.config.recurrent_embedding_dimension), (
                            f"carry shape {tuple(use.shape)} != {(B, L, self.model.config.recurrent_embedding_dimension)} "
                            "(hyper_connections widen the state to 4 dims -- unsupported here)")
                        if self.mdm_carry == "warm_scaled":
                            # CONTROL: same direction, renormalised PER POSITION to the
                            # like-init magnitude. Expected null; isolates "content"
                            # from "delivered at the loop's own scale".
                            use = (use / use.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                                   * self._carry_like_init_norm)
                        elif self.mdm_carry == "shuffled":
                            # WRONG CONTENT AT NATURAL MAGNITUDE: sequence i receives
                            # sequence (i-1)'s exit state, unscaled. Tests whether the
                            # carried content is SEQUENCE-SPECIFIC or just a big vector.
                            # Costs one [B, L, d] copy per carried step -- unavoidable
                            # for a permutation, and this is a diagnostic arm, not a
                            # deployment arm. Ragged rows are fine: a position that is
                            # padding in row i is excluded as an attention KEY by kpm,
                            # so row (i-1)'s mismatched tail cannot reach row i's real
                            # positions -- it only makes the reported h^(0) norm a few
                            # percent lower than warm's on a ragged batch (pad columns
                            # sit ~7% below real ones). NB the roll COMPOSES across
                            # steps (after t carried steps row i's state descends from
                            # rows i-1, i-2, ...), which is inherent to a per-step
                            # permutation; what the arm guarantees is that the content
                            # is another row's at EVERY step, never its own.
                            if B >= 2:
                                use = use.roll(1, dims=0)
                                content = "rolled_batch"
                            else:
                                # A roll of 1 on B=1 is the IDENTITY, i.e. `warm` under
                                # a shuffled label. Fall back to scaled_noise (the SAME
                                # row of the 2x2: no content, natural magnitude) and
                                # count it, so a tail batch of one is disclosed instead
                                # of silently contaminating the arm.
                                mode = "scaled_noise"
                                content = "fresh_noise_B1_fallback"
                                st["shuffled_degenerate_B1_steps"] += 1
                        elif self.mdm_carry == "scaled_noise":
                            # THE DECISIVE CELL: no content, natural magnitude. `use` is
                            # handed on as the per-position NORM TARGET only; the state
                            # fed to the loop is the like-init draw taken inside the
                            # trunk, so no extra RNG is consumed (see
                            # _ldlm_carry_forward). The target is this arm's OWN h^(S)
                            # norm, so the magnitude channel stays self-consistent step
                            # to step rather than being pinned to warm's trajectory.
                            mode = "scaled_noise"
                            content = "fresh_noise"
                    # Fewer loop iterations only once the state is warm-started. An
                    # UNCARRIED step (the first of the batch, or a dropout hit) runs at
                    # --mdm_carry_S0, default --num_steps; --mdm_carry_S0 exists so the
                    # generation arm can be made self-consistent while --num_steps stays
                    # at 8 for the (uncarried) loglikelihood path. Explicit `is None`
                    # tests: `or` treated --mdm_carry_S 0 as "unset" and silently ran
                    # the S=0 cell at full depth while recording mdm_carry_S: 0.
                    if use is None:
                        S = (self.num_steps if self.mdm_carry_S0 is None
                             else self.mdm_carry_S0)
                    else:
                        S = (self.num_steps if self.mdm_carry_S is None
                             else self.mdm_carry_S)
                    logits, h_exit, h0n = self._mdm_forward(ids, kpm, h_init=use,
                                                            num_steps=S,
                                                            want_norm=want_norm,
                                                            h_init_mode=mode)
                    # detach only: h_exit comes out of core_block_forward (or, at S=0,
                    # IS the supplied state), a float tensor that cannot alias the long
                    # `ids` mutated below and that nothing writes into afterwards. The
                    # extra .clone() this used to take copied the whole [B, L, d] state
                    # every step inside the timed region.
                    carry = h_exit.detach()
                    had_carry = use is not None
                    if use is None:
                        if h0n is not None:
                            st["h0_norm_sum_fresh"] += h0n
                            st["n_fresh"] += 1
                    else:
                        if h0n is not None:
                            st["h0_norm_sum_carry"] += h0n
                            st["n_carry"] += 1
                            # endpoints of the trajectory, see the stats comment
                            if st["h0_norm_first_carry"] is None:
                                st["h0_norm_first_carry"] = h0n
                            st["h0_norm_last_carry"] = h0n
                            st["h0_norm_max_carry"] = (
                                h0n if st["h0_norm_max_carry"] is None
                                else max(st["h0_norm_max_carry"], h0n))
                        st["steps_with_carry"] += 1
                # ---- RELAY: take h_t off the ln_f hook for the NEXT step -------------
                # Deliberately NOT h_exit above: that is the LOOP state out of
                # core_block_forward ([B, L, d_state], the --mdm_carry mechanism, whose
                # scale-matched arm is a null and whose natural-scale arm is
                # destructive). Relay carries ln_f's post-norm output ([B, L, n_embd]),
                # which is also what train_relay_stage2.py::_relay_pass1 hooks.
                # IDENTITY: not reached with --relay off and no --relay_probe.
                if relay_live:
                    _rh = self._relay_stash.pop("h", None)
                    assert _rh is not None, (
                        "RELAY: the transformer.ln_f forward hook did not fire on this "
                        "denoising step -- the carry would silently become a cold start")
                    assert _rh.shape[:2] == (B, L) and _rh.shape[-1] == self.model.config.n_embd, (
                        f"RELAY: captured state {tuple(_rh.shape)} != "
                        f"{(B, L, self.model.config.n_embd)}")
                    relay_h = _rh.detach()
                    relay_fwds += 1
                    del _rh
                if acct:
                    self._carry_sync()
                st["wall_s_forwards"] += time.perf_counter() - t_fwd
                st["denoising_steps"] += 1
                if acct:
                    # WHICH ARM: producer_S is the depth of the forward that produced
                    # the state this step consumed. None = fresh noise. The audit's
                    # headline probe arm is producer_S=8 with S=1; a deployable
                    # self-consistent arm has producer_S == S on every carried step.
                    _pk = f"S={S}|producer_S={prev_S if had_carry else None}"
                    # CONTENT channel appended for the 2x2 arms ONLY, so the recorded
                    # off/warm/warm_scaled key format is unchanged (CARRY-SAMPLER.md
                    # quotes those histograms verbatim) while a shuffled/scaled_noise
                    # arm -- including a B=1 fallback step -- is identifiable from the
                    # results file alone.
                    if had_carry and content is not None:
                        _pk += f"|content={content}"
                    st["step_S_producer_hist"][_pk] = (
                        st["step_S_producer_hist"].get(_pk, 0) + 1)
                    prev_S = S
                if blk is not None:                    # `_bk` so it cannot shadow `k`
                    _dst = ("block_forwards_carried" if had_carry
                            else "block_forwards_uncarried")
                    for _bk, _bv in blk.snap().items():
                        st["block_forwards"][_bk] += _bv
                        st[_dst][_bk] += _bv
                logits[..., self.mdm_mask_id:] = float("-inf")
                probs = logits.float().softmax(-1)
                conf, pred = probs.max(-1)
                conf = torch.where(still, conf, torch.full_like(conf, float("-inf")))
                for i in range(B):  # low-confidence remasking: unmask top-confidence first
                    n_left = int(still[i].sum())
                    k = min(per_step, n_left)
                    if k == 0:
                        continue
                    if self.reveal_order == "random":
                        # HoReKa's order: k of the still-masked positions, uniformly,
                        # with no reference to conf. `pred` (the argmax) is unchanged,
                        # so this varies ONLY which positions commit, never their value.
                        cand = still[i].nonzero(as_tuple=True)[0]
                        sel = torch.randperm(cand.numel(),
                                             generator=self._reveal_gen)[:k]
                        top = cand[sel.to(cand.device)]
                    else:
                        top = conf[i].topk(k).indices
                    ids[i, top] = pred[i, top]
                    still[i, top] = False
                # ---- RCD Eq.1/Eq.3: build the context the NEXT step consumes -----
                # Deliberately AFTER the commit, so `still` is the set Eq.2 will
                # inject into. probs is unchanged by the commit. Cold start: the
                # first forward of the batch runs with no context (paper Alg. 2 /
                # the released code's default).
                if self.scmdm != "off":
                    # SCMDM Alg. 1b: x~_0^(t) <- x^_0^(t), i.e. THIS step's clean-state
                    # distribution becomes the next step's carry.  `probs` is already the
                    # step's softmax with zero mass on [MASK]/pad, which is the right
                    # object (a clean state never contains [MASK]).  At the FIRST step
                    # nothing has been set, and SCMDMEmbedding.forward turns that into
                    # the paper's exact `0_sc` -- still fused, never bypassed.
                    if self.scmdm == "on":
                        # pass the DETACHED distribution; SCMDMEmbedding.forward does the
                        # projection, so eval exercises the same code path as training
                        # (see the graph-break note in eval/carry_papers.py)
                        self._scmdm_wte._scmdm = probs.detach().to(torch.bfloat16)
                    self._rcd_stats = self._rcd_stats or {}
                    self._rcd_stats["n_ctx"] = self._rcd_stats.get("n_ctx", 0) + 1
                if self.rcd != "off" or self.rcd_probe:
                    _E = self.model.transformer.wte.weight
                    if self.rcd_probe:
                        _ps = self._rcdmod.probe_stats(
                            logits, probs, still, _E, self.mdm_mask_id,
                            T_res=self.rcd_T_res,
                            prev_pred=(self._rcd_prev_pred
                                       if getattr(self, "_rcd_prev_pred", None) is not None
                                       else None))
                        _ps.pop("_pred", None); _ps.pop("_bl", None)
                        self._rcd_prev_pred = pred     # for the next step's agreement
                        self._rcd_stats.setdefault("steps", []).append(_ps)
                    if self.rcd != "off":
                        _a, _d = self._rcdmod.make_context(
                            logits, probs, still, _E, self.mdm_mask_id,
                            T_res=self.rcd_T_res, gain=self.rcd_gain,
                            content=self.rcd_content, topk=self.rcd_topk,
                            # Soft-Masked: alpha must come from the TRAINED gate, not
                            # from RCD's parameter-free H/log V.  no_grad is fine here.
                            gate=self.sm_gate)
                        self._rcd_wte._rcd = (_a, _d, self.mdm_mask_id)
                        self._rcd_stats["n_ctx"] = self._rcd_stats.get("n_ctx", 0) + 1
                        if bool(still.any()):
                            self._rcd_stats["alpha_sum"] = (
                                self._rcd_stats.get("alpha_sum", 0.0)
                                + float(_a[still].sum()))
                            self._rcd_stats["alpha_n"] = (
                                self._rcd_stats.get("alpha_n", 0) + int(still.sum()))
            # ---- RELAY per-batch accounting --------------------------------------
            # Checked HERE, per batch, and not merely reported at the end: a carry that
            # is silently off produces exactly the baseline numbers, so the invariant
            # has to fail the run rather than decorate it. `injections` is the count the
            # EMBEDDING actually applied (relay.RelayEmbedding increments it inside
            # forward), not the count we intended to apply.
            # IDENTITY: not reached with --relay off and no --relay_probe.
            if relay_live:
                rst = self._relay_stats
                rst["forwards"] += relay_fwds
                rst["deltas_built"] += relay_built
                # Holds in PROBE mode too: the cold start is what makes it forwards - 1,
                # and probe builds (and measures) a delta on exactly the same steps.
                # Under relay_cold="zeros" the cold start BUILDS a delta too (LN(0)=beta),
                # so the expected count is forwards, not forwards - 1. Keeping both
                # conventions in the assert is what stops a silent switch between them.
                _exp = relay_fwds if self.relay_cold == "zeros" else max(relay_fwds - 1, 0)
                assert relay_built == _exp, (
                    f"RELAY: built {relay_built} delta(s) over {relay_fwds} forward(s) "
                    f"in this batch; cold={self.relay_cold} makes {_exp} the only "
                    f"correct count")
                if relay_on:
                    _inj = int(self._relay_wte.__class__._relay_calls) - relay_inj0
                    rst["injections"] += _inj
                    assert _inj == relay_parked, (
                        f"RELAY: parked {relay_parked} delta(s) but the wte applied "
                        f"{_inj} in this batch -- a delta was dropped or consumed by a "
                        f"foreign forward")
                    assert _inj == _exp, (
                        f"RELAY: {_inj} injection(s) over {relay_fwds} forward(s) in "
                        f"this batch; cold={self.relay_cold} makes {_exp} the only "
                        f"correct count")
                    assert self._relay_wte._relay is None, (
                        "RELAY: a delta is still parked at the end of the batch -- it "
                        "would leak into the next batch or into a loglikelihood forward")
            st["wall_s_total"] += time.perf_counter() - t_batch
            return [self.tok_decode(ids[i, s:e].tolist()) for i, (s, e) in enumerate(spans)]

        # ---- carry helpers -------------------------------------------------------
        def _carry_counter(self):
            """Lazily install the block-forward hooks (looped trunk only). Built on
            first use rather than in __init__ so the non-looped archs, which have no
            transformer.core_block, are untouched. Only ever called when a carry is
            requested, so --mdm_carry off installs no hooks at all."""
            if not self._blk_tried:
                self._blk_tried = True
                tr = getattr(self.model, "transformer", None)
                if tr is not None and hasattr(tr, "core_block"):
                    self._blk = _BlockCounter(self.model)
            return self._blk

        def _carry_sync(self):
            """Wall clock is only meaningful once the queued kernels have run."""
            if self.settings.device_type == "cuda":
                torch.cuda.synchronize(self.device)

        def _carry_h0_norm(self, h, kpm):
            """Mean per-position ||h^(0)|| over REAL positions only. The unmasked mean
            mixes in right-padding columns, which are excluded from attention and run
            ~7% lower, so it drifts with a batch's padding fraction."""
            hn = h.float().norm(dim=-1)
            if kpm is None or hn.shape != tuple(kpm.shape):
                return float(hn.mean().item())      # hyper-connected state: no mask
            m = kpm.to(hn.dtype)
            n = float(m.sum().item())
            return float((hn * m).sum().item() / n) if n > 0 else float(hn.mean().item())

        def _carry_rng(self, batch_index):
            """Dedicated python RNG for --mdm_carry_dropout: drawing from torch would
            shift the like-init draws and so perturb every other number. Keyed by
            (--seed, rank, batch index) so two --seed values give two INDEPENDENT drop
            realisations and a rerun with a different --limit or task list reproduces
            the same pattern per batch."""
            import random as _random
            return _random.Random((self._carry_seed * 1000003 + self._rank) * 1000003
                                  + int(batch_index))

        # ---- RELAY helpers -------------------------------------------------------
        def _relay_mdm_generate(self, token_lists, max_toks, until):
            """Own the ln_f capture hook for exactly ONE generation batch, then run the
            unmodified _mdm_generate.

            Reached ONLY from _batched_greedy_decode when --relay on / --relay_probe;
            with the carry off that dispatch calls _mdm_generate directly, so the
            default path registers no hook and gains no frame inside the step loop.
            The hook is registered once per batch and removed in a `finally`: a leaked
            one would fire on the (deliberately uncarried) loglikelihood forwards and
            keep a [B, L, n_embd] tensor alive."""
            site = self.relay_site
            stash = {}
            self._relay_stash = stash

            def _hook(_mod, args, output):
                # ONE hook serves both sites, byte-for-byte
                # train_relay_stage2.py::_relay_pass1: args[0] is ln_f's INPUT
                # (Loopholing's tensor), output is ln_f's RESULT (Relay's terminal
                # hidden state). parcae.py calls ln_f exactly once per forward
                # (:243 checkpointed / :245 plain), so this fires once per step.
                stash["h"] = args[0] if site == "pre_ln_f" else output

            hk = self.model.transformer.ln_f.register_forward_hook(_hook)
            try:
                return self._mdm_generate(token_lists, max_toks, until)
            finally:
                hk.remove()
                self._relay_stash = None

        @torch.no_grad()
        def _relay_accumulate(self, h, delta):
            """Running carry telemetry through relaymod.relay_stats -- the SAME helper
            the trainer logs -- so a train row and an eval row are comparable.

            Called once per BUILT delta (i.e. per injected step, and per measured step
            under --relay_probe). It costs a handful of host syncs and one fp32 view of
            the codebook per call; that is only ever paid on a relay run."""
            s = self._relaymod.relay_stats(
                h, delta, self.model.transformer.wte.weight, self.mdm_mask_id,
                ln=self.model.ln_relay)
            rst = self._relay_stats
            acc = rst["sum"]
            for k, v in s.items():
                acc[k] = acc.get(k, 0.0) + float(v)
            rst["n_stat_steps"] += 1
            if len(rst["steps"]) < 40:          # first 40 steps verbatim, as rcd_report
                rst["steps"].append(s)

        def relay_report(self):
            """Aggregate the RELAY diagnostics. None unless --relay on / --relay_probe.

            ALWAYS non-None once the flag is set, including on a loglikelihood-only task
            list where zero carries ran -- that case is exactly what relay_never_engaged
            exists to shout about, and a gate on the step count would hide it."""
            rst = self._relay_stats
            if not rst:
                return None
            out = {k: rst[k] for k in ("relay", "content", "gain", "site", "probe",
                                       "ln_eps", "batches", "forwards", "cold_starts",
                                       "deltas_built", "injections", "n_stat_steps",
                                       "shuffled_degenerate_B1_batches")}
            out["injecting_forwards"] = (
                int(self._relay_wte.__class__._relay_calls)
                if self._relay_wte is not None else 0)
            # The cold-start invariant, aggregated (it is also asserted per batch inside
            # _mdm_generate, and the two MUST use the same formula). Under cold="skip"
            # step 0 is uninjected, so injections == forwards - batches. Under
            # cold="zeros" step 0 injects LN(0)=beta like any other step, so every
            # forward injects and the count is forwards. Hardcoding the skip form here
            # made a correct cold="zeros" run report accounting_ok=false, which is as
            # corrosive as a false true: it teaches us to ignore the one field whose
            # whole job is to be believed.
            out["expected_injections"] = (
                rst["forwards"] if rst.get("cold") == "zeros"
                else max(rst["forwards"] - rst["batches"], 0))
            out["accounting_ok"] = (rst["relay"] == "off"
                                    or rst["injections"] == out["expected_injections"])
            out["relay_never_engaged"] = (rst["relay"] != "off"
                                          and rst["injections"] == 0)
            out["carry_scope"] = ("generate_until (_mdm_generate) only; the "
                                  "loglikelihood/ELBO path is deliberately uncarried")
            n = rst["n_stat_steps"]
            if n:
                # gamma_rms / beta_rms / predicted_delta_norm are parameter constants,
                # so their mean IS the value; the rest are per-step means over the run.
                out["mean"] = {k: v / n for k, v in rst["sum"].items()}
            out["per_step"] = rst["steps"]
            return out

        def rcd_report(self):
            """Aggregate the RCD diagnostics. None unless --rcd on / --rcd_probe."""
            st = self._rcd_stats
            if not st:
                return None
            out = {"rcd": self.rcd, "T_res": self.rcd_T_res, "gain": self.rcd_gain,
                   "content": self.rcd_content, "probe": self.rcd_probe,
                   "n_contexts_built": st.get("n_ctx", 0),
                   "injecting_forwards": (
                       int(self._rcd_wte.__class__._rcd_calls)
                       if self._rcd_wte is not None else 0)}
            if st.get("alpha_n"):
                out["alpha_mean_over_injected_positions"] = (
                    st["alpha_sum"] / st["alpha_n"])
                out["alpha_positions"] = st["alpha_n"]
            steps = st.get("steps") or []
            if steps:
                def _agg(key):
                    v = [d[key] for d in steps if key in d]
                    return (sum(v) / len(v)) if v else None
                out["probe"] = {
                    "n_steps_recorded": len(steps),
                    "alpha_T1_mean": _agg("alpha_T1_mean"),
                    "alpha_T1_p50": _agg("alpha_T1_p50"),
                    "alpha_T1_p90": _agg("alpha_T1_p90"),
                    "alpha_frac_lt_0.01": _agg("alpha_frac_lt_0.01"),
                    "top1_conf_mean": _agg("top1_conf_mean"),
                    "delta_norm_mean": _agg("delta_norm_mean"),
                    "emb_mask_norm": _agg("emb_mask_norm"),
                    "delta_over_embmask": _agg("delta_over_embmask"),
                    "top1_self_agree": _agg("top1_self_agree"),
                    "per_step": [{k: v for k, v in d.items()
                                  if not k.startswith("_")} for d in steps[:40]],
                }
                if self.rcd_T_res != 1.0:
                    out["probe"][f"alpha_T{self.rcd_T_res}_mean"] = _agg(
                        f"alpha_T{self.rcd_T_res}_mean")
            return out

        def carry_report(self):
            """Measured block-forward / wall-clock accounting for the mdm sampler.
            Everything here is COUNTED (forward hooks, perf_counter), not derived."""
            st = dict(self._carry_stats)
            for _k in ("block_forwards", "block_forwards_carried",
                       "block_forwards_uncarried"):
                st[_k] = dict(self._carry_stats[_k])
            st["step_S_producer_hist"] = dict(self._carry_stats["step_S_producer_hist"])
            # WHAT THE CARRY APPLIES TO. Stated in the report because a mixed task
            # list produces a file whose top-level mdm_carry key labels the WHOLE run.
            st["carry_scope"] = ("generate_until (_mdm_generate) only; the "
                                 "loglikelihood/ELBO path is deliberately uncarried")
            st["carry_never_engaged"] = (self.mdm_carry != "off"
                                         and st["steps_with_carry"] == 0)
            # WHICH CELL OF THE 2x2. carry_content/carry_magnitude come straight from
            # _CARRY_2X2; this spells out how to read the arm against the others.
            st["carry_2x2_note"] = (
                "content x magnitude: warm=real@natural, warm_scaled=real@like-init, "
                "shuffled=wrong-sequence@natural, scaled_noise=none@natural, "
                "off=none@like-init. If scaled_noise ~= warm the carry effect is "
                "MAGNITUDE, not content (safe reading either way). The CONVERSE is "
                "CONDITIONAL: scaled_noise ~= off while warm > off means the CONTENT "
                "does the work ONLY IF h0_norm_carry_drift_last_over_first ~= 1 for "
                "this arm; a large drift means it left warm's magnitude band, so the "
                "null is also consistent with magnitude-in-a-band. shuffled is the "
                "magnitude-matched arm (drift ~1), so shuffled vs warm is the clean "
                "content test, and it splits sequence-specific content from any real "
                "loop-state content.")
            # A shuffled arm that hit B=1 batches is PART scaled_noise. Flagged rather
            # than asserted for the same reason as carry_never_engaged: do not throw
            # away a completed evaluation, make it filterable.
            st["carry_arm_contaminated"] = (
                self.mdm_carry == "shuffled"
                and st["shuffled_degenerate_B1_steps"] > 0)
            st["shuffled_degenerate_B1_note"] = (
                "steps of a --mdm_carry shuffled arm that ran on a B=1 batch, where a "
                "roll of 1 is the identity; those steps fell back to scaled_noise "
                "(labelled content=fresh_noise_B1_fallback in step_S_producer_hist). "
                "Non-zero => the arm is not purely shuffled")
            # rank-LOCAL: under `accelerate launch --num_processes N` each rank sees a
            # 1/N shard, so the absolute counts and wall clocks are per rank.
            st["rank"] = self._rank
            st["world_size"] = getattr(self.settings, "ddp_world_size", 1)
            st["counts_are_rank_local"] = True
            # Three DIFFERENT things, previously conflated into one flag:
            #   hooks present at all / the sampler actually ran / both.
            st["block_counter_installed"] = self._blk is not None
            st["block_forwards_counted"] = bool(self._blk is not None
                                                and st["denoising_steps"])
            st["block_forwards_counted_note"] = (
                "False means one of: non-looped trunk (no core_block), --mdm_carry off "
                "(instrumentation not installed), or _mdm_generate never ran (a "
                "loglikelihood-only task list)")
            st["wall_clock_synchronised"] = (self.mdm_carry != "off"
                                             or self.mdm_carry_account)
            n = max(st["denoising_steps"], 1)
            st["block_forwards_per_denoising_step"] = st["block_forwards"]["total"] / n
            st["core_block_forwards_per_denoising_step"] = st["block_forwards"]["core"] / n
            st["wall_s_per_denoising_step"] = st["wall_s_forwards"] / n
            # decompose the mean: an un-carried full-depth first step is not a cost of
            # the carry, and at small --mdm_gen_steps it dominates the budget
            nc = max(st["steps_with_carry"], 1)
            nu = max(st["denoising_steps"] - st["steps_with_carry"], 1)
            st["steps_without_carry"] = st["denoising_steps"] - st["steps_with_carry"]
            st["block_forwards_per_carried_step"] = st["block_forwards_carried"]["total"] / nc
            st["block_forwards_per_uncarried_step"] = st["block_forwards_uncarried"]["total"] / nu
            st["uncarried_share_of_block_forwards"] = (
                st["block_forwards_uncarried"]["total"] / st["block_forwards"]["total"]
                if st["block_forwards"]["total"] else None)
            st["h0_norm_mean_fresh"] = (st["h0_norm_sum_fresh"] / st["n_fresh"]
                                        if st["n_fresh"] else None)
            st["h0_norm_mean_carry"] = (st["h0_norm_sum_carry"] / st["n_carry"]
                                        if st["n_carry"] else None)
            st["h0_norm_note"] = ("mean per-position ||h^(0)|| over REAL (kpm=True) "
                                  "positions of the FIRST generation batch only")
            # the plumbing check: a carry delivered UNSCALED must arrive ~120x
            # (370M) / ~429x (1.3B) the like-init magnitude. ~1 means warm_scaled;
            # exactly 1.0 or None means the carry never reached the model.
            lin = st.get("like_init_norm_analytic")
            st["h0_norm_over_like_init_carry"] = (st["h0_norm_mean_carry"] / lin
                                                  if (st["h0_norm_mean_carry"] and lin)
                                                  else None)
            st["h0_norm_over_like_init_fresh"] = (st["h0_norm_mean_fresh"] / lin
                                                  if (st["h0_norm_mean_fresh"] and lin)
                                                  else None)
            # DRIFT along the denoising trajectory. h0_norm_over_like_init_carry is a
            # MEAN; these are its endpoints, and their ratio says whether the arm's
            # magnitude channel is stationary (real content) or runs away (noise
            # renormalised to the carry magnitude). Read them before calling any arm
            # "magnitude-matched to warm".
            for _k, _f in (("first", "h0_norm_first_carry"),
                           ("last", "h0_norm_last_carry"),
                           ("max", "h0_norm_max_carry")):
                st[f"h0_norm_over_like_init_carry_{_k}"] = (
                    st[_f] / lin if (st[_f] and lin) else None)
            st["h0_norm_carry_drift_last_over_first"] = (
                st["h0_norm_last_carry"] / st["h0_norm_first_carry"]
                if (st["h0_norm_last_carry"] and st["h0_norm_first_carry"]) else None)
            st["h0_norm_drift_note"] = (
                "first/last/max per-position ||h^(0)|| on CARRIED steps of the FIRST "
                "generation batch. drift_last_over_first ~1 => the arm's magnitude is "
                "stationary (warm, shuffled); >>1 => it compounds, so the arm is NOT "
                "magnitude-matched to warm even though every step targets its own "
                "predecessor's norm (measured for scaled_noise at 370M)")
            st["h0_norm_ratio_carry_over_fresh"] = (
                st["h0_norm_mean_carry"] / st["h0_norm_mean_fresh"]
                if (st["h0_norm_mean_carry"] and st["h0_norm_mean_fresh"]) else None)
            return st

        # ---- forwards -----------------------------------------------------------
        def _forward_logits(self, input_ids):
            with torch.no_grad(), self.settings._get_autocast_context():
                if self.arch == "gpt":
                    out = self.model.forward(input_ids, return_logits=True)
                else:
                    out = self.model.forward_for_generation(input_ids, num_steps=self.num_steps)
                return out["logits"]

        def _model_call(self, input_ids):  # base loglikelihood path, if ever used
            return self._forward_logits(input_ids)

        def _model_call_forward(self, input_ids):  # loglikelihood_rolling path
            with torch.no_grad(), self.settings._get_autocast_context():
                if self.arch == "gpt":
                    out = self.model.forward(input_ids, return_logits=True)
                else:
                    out = self.model.forward(input_ids, return_logits=True,
                                             num_steps_pair=torch.tensor([self.num_steps, 0]))
                return out["logits"]


        # ================= UNIFORM-noise diffusion (UDLM) scoring =================
        # Exact enumeration is IMPOSSIBLE here, unlike the masked path. For masked,
        # k continuation tokens give only 2^k noise states (WHICH positions are
        # [MASK]) and the t-integral collapses analytically. Under uniform noise a
        # corrupted position takes one of N VALUES, so the state space is N^k
        # (32768 forwards for k=1, 3.5e13 for k=3) and the t-integral does not
        # collapse. So: deterministic t-grid x Monte-Carlo over z_t.
        #
        # Conditional ELBO construction: the PROMPT is held CLEAN at every t (it is
        # fixed conditioning input, never corrupted) and only continuation positions
        # are noised; the score is the sum of per-position UDLM losses over
        # continuation positions only, which bounds -log p(cont | prompt). NOTE this
        # construction is an extension by analogy with the standard masked
        # conditional ELBO (LLaDA/MDLM) -- UDLM itself does no conditional
        # likelihood evaluation. The per-position factorization of UDLM eq. 19 makes
        # it valid, but it is inferred, not quoted.
        def _uniform_forward(self, ids, kpm, t):
            with torch.no_grad(), self.settings._get_autocast_context():
                if self.arch == "uniform-looped":
                    out = self.model.forward(ids, attention_mask=kpm, return_logits=True,
                                             num_steps_pair=torch.tensor([self.num_steps, 0]),
                                             diffusion_t=t)
                else:
                    out = self.model.forward(ids, attention_mask=kpm, return_logits=True,
                                             diffusion_t=t)
                return out["logits"]

        def _uniform_loglikelihood(self, requests):
            from collections import defaultdict
            from parcae_lm.objectives.diffusion import uniform_token_loss
            V = self.model.config.vocab_size
            gen = torch.Generator(device=self.device); gen.manual_seed(4242 + self._rank)
            lo, hi = self.uniform_eps_lo, 1.0 - self.uniform_eps_hi
            T = self.uniform_t_steps
            # deterministic midpoint grid -> removes the t-integration variance
            # entirely, which matters more here than for masked (per-token sd ~ 19)
            tgrid = [lo + (hi - lo) * (i + 0.5) / T for i in range(T)]
            maxlen = self.max_length
            prepared, trivial = [], {}
            for idx, req in enumerate(requests):
                context, continuation = req.args
                ctx = self.tok_encode(context)
                full = self.tok_encode(context + continuation)
                if ctx != full[:len(ctx)]:
                    context = context.rstrip()
                    ctx = self.tok_encode(context)
                    full = self.tok_encode(context + continuation)
                cont_len = len(full) - len(ctx)
                if cont_len <= 0:
                    trivial[idx] = (0.0, True)
                    continue
                cstart = len(ctx)
                if len(full) > maxlen:
                    overflow = len(full) - maxlen
                    full = full[overflow:]; cstart -= overflow
                prepared.append((idx, full, cstart, cont_len))
            # rows: one per (request, t, mc draw)
            rows = []
            for idx, full, cstart, lc in prepared:
                for t in tgrid:
                    for _ in range(self.uniform_mc_num):
                        rows.append((idx, full, cstart, lc, t))
            rows.sort(key=lambda r: len(r[1]))
            acc = defaultdict(float); cnt = defaultdict(int)
            for start in range(0, len(rows), self.batch_size):
                chunk = rows[start:start + self.batch_size]
                blen = max(len(r[1]) for r in chunk)
                ids = torch.zeros((len(chunk), blen), dtype=torch.long, device=self.device)
                clean = torch.zeros((len(chunk), blen), dtype=torch.long, device=self.device)
                kpm = torch.zeros((len(chunk), blen), dtype=torch.bool, device=self.device)
                tt = torch.zeros(len(chunk), device=self.device)
                for i, (_, full, cstart, lc, t) in enumerate(chunk):
                    f = torch.tensor(full, device=self.device)
                    ids[i, :len(full)] = f; clean[i, :len(full)] = f
                    kpm[i, :len(full)] = True
                    tt[i] = t
                    # corrupt ONLY the continuation; prompt stays clean
                    move = torch.rand(lc, device=self.device, generator=gen) < t
                    rnd = torch.randint(0, V, (lc,), device=self.device, generator=gen)
                    seg = ids[i, cstart:cstart + lc]
                    ids[i, cstart:cstart + lc] = torch.where(move, rnd, seg)
                logits = self._uniform_forward(ids, kpm, tt)
                tl = uniform_token_loss(logits, ids, clean, tt, V)   # [B, blen] nats
                for i, (idx, full, cstart, lc, t) in enumerate(chunk):
                    acc[idx] += tl[i, cstart:cstart + lc].sum().item()
                    cnt[idx] += 1
            # is_greedy: the uniform analogue of the masked full-mask parallel argmax
            # is "corrupt the WHOLE continuation (t -> 1) and see if the argmax
            # reconstructs it from the prompt alone". Single seeded draw; documented
            # approximation (there is no neutral MASK symbol to fall back on).
            greedy = {}
            grows = [(idx, full, cstart, lc) for idx, full, cstart, lc in prepared]
            for start in range(0, len(grows), self.batch_size):
                chunk = grows[start:start + self.batch_size]
                blen = max(len(r[1]) for r in chunk)
                ids = torch.zeros((len(chunk), blen), dtype=torch.long, device=self.device)
                kpm = torch.zeros((len(chunk), blen), dtype=torch.bool, device=self.device)
                tt = torch.full((len(chunk),), 1.0 - self.uniform_eps_hi, device=self.device)
                for i, (_, full, cstart, lc) in enumerate(chunk):
                    ids[i, :len(full)] = torch.tensor(full, device=self.device)
                    kpm[i, :len(full)] = True
                    ids[i, cstart:cstart + lc] = torch.randint(0, V, (lc,), device=self.device, generator=gen)
                logits = self._uniform_forward(ids, kpm, tt)
                am = logits[..., :V].argmax(-1)
                for i, (idx, full, cstart, lc) in enumerate(chunk):
                    tgt = torch.tensor(full[cstart:cstart + lc], device=self.device)
                    greedy[idx] = bool((am[i, cstart:cstart + lc] == tgt).all())
            results = [None] * len(requests)
            for k, v in trivial.items():
                results[k] = v
            for idx, *_ in prepared:
                results[idx] = (-acc[idx] / max(cnt[idx], 1), greedy.get(idx, False))
            return results

        def _uniform_generate(self, token_lists, max_toks, until):
            """UDLM reverse sampler (eq. 15). Differences from masked iterative
            unmasking: NO copy/carry-over flag (every position is resampled at every
            step and a token may change repeatedly), the prior is uniform random
            tokens rather than all-[MASK], and KV caching is invalid."""
            V = self.model.config.vocab_size
            gen = torch.Generator(device=self.device); gen.manual_seed(1234 + self._rank)
            B = len(token_lists)
            L = max(len(t) for t in token_lists) + max_toks
            ids = torch.zeros((B, L), dtype=torch.long, device=self.device)
            kpm = torch.zeros((B, L), dtype=torch.bool, device=self.device)
            span = []
            for i, tl in enumerate(token_lists):
                ids[i, :len(tl)] = torch.tensor(tl, device=self.device)
                kpm[i, :len(tl) + max_toks] = True
                ids[i, len(tl):len(tl) + max_toks] = torch.randint(
                    0, V, (max_toks,), device=self.device, generator=gen)
                span.append((len(tl), len(tl) + max_toks))
            steps = self.uniform_gen_steps
            for si in range(steps):
                t = 1.0 - si / steps
                s = 1.0 - (si + 1) / steps
                a_t, a_s = max(1.0 - t, 1e-6), max(1.0 - s, 1e-6)
                tt = torch.full((B,), t, device=self.device)
                logits = self._uniform_forward(ids, kpm, tt)
                x = torch.softmax(logits[..., :V].float(), dim=-1)                 # x_theta
                zt = torch.nn.functional.one_hot(ids, V).float()
                num = (V * a_t * zt * x + (a_t / a_s - a_t) * zt + (a_s - a_t) * x
                       + (a_s - a_t) * (1 - a_s) / (V * a_s))
                den = (V * a_t * (zt * x).sum(-1, keepdim=True) + 1 - a_t)
                probs = (num / den).clamp_min(0)
                probs = probs / probs.sum(-1, keepdim=True)
                nxt = torch.multinomial(probs.view(-1, V), 1, generator=gen).view(B, L)
                for i, (a, b) in enumerate(span):
                    ids[i, a:b] = nxt[i, a:b]      # prompt is never resampled
            out = []
            for i, (a, b) in enumerate(span):
                text = self.tok_decode(ids[i, a:b].tolist())
                for stop in until:
                    if stop in text:
                        text = text[: text.index(stop)]
                out.append(text)
            return out

        # ---- batched loglikelihood (verbatim from validated run_batched_mc.py) --
        def loglikelihood(self, requests):
            if self.arch in ("mdm", "ldlm"):
                return self._mdm_loglikelihood(requests)
            if self.arch in ("uniform", "uniform-looped"):
                return self._uniform_loglikelihood(requests)
            prepared = []  # (orig_idx, full_tokens, cont_start, cont_tokens)
            trivial = {}   # orig_idx -> (0.0, True) for empty continuations
            maxlen = self.max_length
            for idx, req in enumerate(requests):
                context, continuation = req.args
                ctx = self.tok_encode(context)
                full = self.tok_encode(context + continuation)
                if ctx != full[:len(ctx)]:
                    context = context.rstrip()
                    ctx = self.tok_encode(context)
                    full = self.tok_encode(context + continuation)
                cont = full[len(ctx):]
                if len(cont) == 0:
                    trivial[idx] = (0.0, True)
                    continue
                cont_start = len(ctx)
                if len(full) > maxlen:                       # left-truncate, keep cont intact
                    overflow = len(full) - maxlen
                    full = full[overflow:]
                    cont_start -= overflow
                prepared.append((idx, full, cont_start, cont))
            prepared.sort(key=lambda x: len(x[1]))           # tight padding
            results = [None] * len(requests)
            for k, v in trivial.items():
                results[k] = v
            pad_id = self.eot_token_id or 0
            for start in tqdm(range(0, len(prepared), self.batch_size),
                              desc="loglikelihood(batched)", disable=self._rank != 0):
                chunk = prepared[start:start + self.batch_size]
                blen = max(len(f) for _, f, _, _ in chunk)
                ids = torch.full((len(chunk), blen), pad_id, dtype=torch.long, device=self.device)
                for i, (_, full, _, _) in enumerate(chunk):
                    ids[i, :len(full)] = torch.tensor(full, device=self.device)
                logits = self._forward_logits(ids)           # [B, blen, V]
                for i, (oidx, full, cstart, cont) in enumerate(chunk):
                    L = len(full)
                    lp = torch.log_softmax(logits[i, :L].float(), dim=-1)
                    clp = 0.0
                    for j, tok in enumerate(cont):
                        pos = cstart + j - 1
                        if pos >= 0:
                            clp += lp[pos, tok].item()
                    greedy = logits[i, max(0, cstart - 1):L - 1].argmax(dim=-1).tolist()
                    results[oidx] = (clp, greedy == cont)
            return results

        # ---- generation with KV cache + early stop ------------------------------
        # Batched path: left-padding + the key-padding-mask support added to the
        # parcae clone's SDPA attention (padded keys masked everywhere; RoPE is
        # relative, so each row's uniform position shift is exact). Rows that hit
        # a stop string are frozen; the batch exits when all rows are done.
        def generate_until(self, requests):
            if self.gen_batch_size <= 1:
                return self._generate_until_single(requests)
            from collections import defaultdict
            results = [None] * len(requests)
            groups = defaultdict(list)
            for idx, req in enumerate(requests):
                context, gen_kwargs = req.args
                until = tuple(s for s in gen_kwargs.get("until", []) if s)
                max_toks = min(gen_kwargs.get("max_gen_toks", self.max_gen_cap), self.max_gen_cap)
                groups[(until, max_toks)].append((idx, context))
            for (until, max_toks), items in groups.items():
                keep = self.max_length - max_toks
                toks = []
                for idx, ctx in items:
                    t = self.tok_encode(ctx)
                    toks.append((idx, t[-keep:] if len(t) > keep else t))
                toks.sort(key=lambda x: -len(x[1]))          # batch similar lengths together
                for start in tqdm(range(0, len(toks), self.gen_batch_size),
                                  desc="generate_until(batched)", disable=self._rank != 0):
                    chunk = toks[start:start + self.gen_batch_size]
                    texts = self._batched_greedy_decode([t for _, t in chunk], max_toks, list(until))
                    for (idx, _), text in zip(chunk, texts):
                        for stop in until:
                            if stop in text:
                                text = text[: text.index(stop)]
                        results[idx] = text
            return results

        def _batched_greedy_decode(self, token_lists, max_toks, until):
            if self.arch in ("mdm", "ldlm"):
                # IDENTITY: _relay_stats is None unless --relay on / --relay_probe, so
                # the default path is one `is None` test and then the legacy call --
                # no hook, no wrapper frame around the denoising loop, no tensor work.
                if self._relay_stats is None:
                    return self._mdm_generate(token_lists, max_toks, until)
                return self._relay_mdm_generate(token_lists, max_toks, until)
            if self.arch in ("uniform", "uniform-looped"):
                return self._uniform_generate(token_lists, max_toks, until)
            B = len(token_lists)
            L = max(len(t) for t in token_lists)
            pad_id = self.eot_token_id or 0
            ids = torch.full((B, L), pad_id, dtype=torch.long, device=self.device)
            kpm = torch.zeros((B, L), dtype=torch.bool, device=self.device)
            for i, t in enumerate(token_lists):
                ids[i, L - len(t):] = torch.tensor(t, device=self.device)
                kpm[i, L - len(t):] = True
            gen = [[] for _ in range(B)]
            done = [False] * B
            with torch.no_grad(), self.settings._get_autocast_context():
                # Both archs decode with a KV cache + the key-padding-mask support
                # added to the attention backends (parcae: ParcaeDynamicCache;
                # gpt: GPTKVCache, masked SDPA fallback in flash_attn_with_kvcache).
                if self.arch == "gpt":
                    past = self.model.create_cache(batch_size=B, max_seq_len=L + max_toks,
                                                   dtype=torch.bfloat16
                                                   if self.settings.precision == "bf16" else None)
                else:
                    past = self.model.create_cache(num_steps=self.num_steps)
                cur, mask = ids, kpm
                for _ in range(max_toks):
                    if self.arch == "gpt":
                        out = self.model.forward_for_generation(cur, attention_mask=mask, kv_cache=past)
                    else:
                        out = self.model.forward_for_generation(
                            cur, attention_mask=mask, num_steps=self.num_steps, past_key_values=past)
                    nxt = out["logits"][:, -1, :].argmax(dim=-1)          # [B]
                    for i, tid in enumerate(nxt.tolist()):
                        if done[i]:
                            continue
                        gen[i].append(tid)
                        if (self.eot_token_id is not None and tid == self.eot_token_id) or \
                           (until and any(s in self.tok_decode(gen[i]) for s in until)):
                            done[i] = True
                    if all(done):
                        break
                    mask = torch.cat(
                        [mask, torch.ones((B, 1), dtype=torch.bool, device=self.device)], dim=1)
                    cur = nxt.unsqueeze(1)
            return [self.tok_decode(g) for g in gen]

        def _generate_until_single(self, requests):
            results = []
            for req in tqdm(requests, desc="generate_until", disable=self._rank != 0):
                context, gen_kwargs = req.args
                until = [s for s in gen_kwargs.get("until", []) if s]
                max_toks = min(gen_kwargs.get("max_gen_toks", self.max_gen_cap), self.max_gen_cap)
                ctx = self.tok_encode(context)
                if len(ctx) > self.max_length - max_toks:    # left-truncate like HFLM
                    ctx = ctx[-(self.max_length - max_toks):]
                text = self._batched_greedy_decode([ctx], max_toks, until)[0]
                for stop in until:
                    if stop in text:
                        text = text[: text.index(stop)]
                results.append(text)
            return results

        def _greedy_decode(self, input_ids, max_toks, until):
            toks = []
            with torch.no_grad(), self.settings._get_autocast_context():
                past = self.model.create_cache(num_steps=self.num_steps)
                cur = input_ids
                for _ in range(max_toks):
                    out = self.model.forward_for_generation(
                        cur, num_steps=self.num_steps, past_key_values=past)
                    nxt = out["logits"][:, -1, :].argmax(dim=-1, keepdim=True)
                    tid = int(nxt.item())
                    toks.append(tid)
                    if self.eot_token_id is not None and tid == self.eot_token_id:
                        break
                    if until and any(s in self.tok_decode(toks) for s in until):
                        break
                    cur = nxt
            return self.tok_decode(toks)

    return ParcaeFixedLoopLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="local snapshot dir (preferred on compute nodes: avoids the GPFS "
                         "HF-filelock deadlock) or HF repo id; omit when using --checkpoint_path")
    ap.add_argument("--checkpoint_path", default=None,
                    help="trainer checkpoint file (runs/<run>/checkpoints-*/step-*) — "
                         "requires --model_name")
    ap.add_argument("--model_name", default=None,
                    help="parcae_lm registry config name for --checkpoint_path, "
                         "e.g. gpt-medium-370m or parcae-medium-370m")
    ap.add_argument("--arch", default="auto", choices=["auto", "parcae", "gpt", "mdm", "ldlm", "uniform", "uniform-looped"],
                    help="model family; auto = infer from --model_name/config.json. "
                         "gpt ignores --num_steps (plain deterministic forward). "
                         "mdm = masked diffusion (bidirectional GPT trunk + mask token); "
                         "ldlm = LOOPED masked diffusion (parcae trunk, loop count pinned "
                         "by --num_steps). Both must be passed explicitly.")
    ap.add_argument("--uniform_t_steps", type=int, default=8,
                    help="uniform: deterministic t-grid points for the conditional ELBO")
    ap.add_argument("--uniform_mc_num", type=int, default=2,
                    help="uniform: z_t Monte-Carlo draws per t-grid point")
    ap.add_argument("--uniform_gen_steps", type=int, default=24,
                    help="uniform: reverse-diffusion steps for generation")
    ap.add_argument("--mdm_mc_num", type=int, default=64,
                    help="MC samples for the MDM loglikelihood ELBO estimator "
                         "(1-token continuations are exact with a single sample)")
    ap.add_argument("--mdm_gen_steps", type=int, default=None,
                    help="unmasking steps for MDM generation (default: one per token)")
    # ---- cross-step loop-state carry (--arch ldlm only; off == legacy behaviour) --
    ap.add_argument("--mdm_carry", default="off",
                    choices=["off", "warm", "warm_scaled", "shuffled", "scaled_noise"],
                    help="carry the loop-EXIT state h^(S) of denoising step t+1 into "
                         "step t as h^(0), instead of re-drawing noise every step. "
                         "GENERATE_UNTIL ONLY -- the loglikelihood/ELBO path (*_mc, "
                         "*_cont, CORE) is deliberately uncarried, so on a mixed task "
                         "list only the generative tasks are a carry arm and on an "
                         "MC-only list the run is identical to off (it says so loudly). "
                         "off = current behaviour (bit-identical). warm = unscaled. "
                         "warm_scaled = renormalised per position to the ANALYTIC "
                         "like-init magnitude std*sqrt(d)*emb_scale, ~1.3%% above an "
                         "actual draw (the CONTROL; expected to be a null, since the "
                         "audit's scale-matched arm reproduced the fresh baseline). "
                         "shuffled = the same tensor ROLLED BY ONE along the batch dim "
                         "(sequence i gets sequence i-1's exit state) at its natural "
                         "magnitude -- tests whether the content is SEQUENCE-SPECIFIC; "
                         "on a B=1 batch a roll of 1 is the identity, so such batches "
                         "fall back to scaled_noise and are counted "
                         "(shuffled_degenerate_B1_steps, carry_arm_contaminated), which "
                         "means --gen_batch_size 1 cannot produce this arm. "
                         "scaled_noise = a FRESH like-init draw renormalised per "
                         "position to ||h^(S)|| of the state that would have been "
                         "carried: magnitude with NO content, the decisive cell of the "
                         "content x magnitude 2x2. scaled_noise ~= warm => the effect is "
                         "magnitude; scaled_noise ~= off => the content does the work. "
                         "NB the target COMPOUNDS (noise at the carry magnitude is not a "
                         "fixed point of the loop): measured 125x like-init on the first "
                         "carried step but 3118x averaged over 23 at 370M, so check "
                         "h0_norm_over_like_init_carry_first/_last and "
                         "h0_norm_carry_drift_last_over_first before calling this arm "
                         "magnitude-matched to warm.")
    ap.add_argument("--mdm_carry_S", type=int, default=None,
                    help="loop count for steps that HAVE a carry (e.g. 1 or 2) -- the "
                         "point of the carry is fewer iterations from a warm start. "
                         "0 = the pure-carry arm (state passed straight to the coda). "
                         "Default None = --num_steps everywhere. GENERATION ONLY: the "
                         "loglikelihood path always runs at --num_steps and is never "
                         "carried, so on a mixed task list only the generative tasks "
                         "are a carry arm. Compare against --mdm_carry off --num_steps "
                         "<this value> for an EQUAL-BLOCK control.")
    ap.add_argument("--mdm_carry_S0", type=int, default=None,
                    help="loop count for UNCARRIED steps (the first executed step of "
                         "each batch, and any step whose carry is dropped). Default "
                         "None = --num_steps. Set it equal to --mdm_carry_S to get the "
                         "audit's SELF-CONSISTENT warm_S arm while --num_steps stays 8 "
                         "for the loglikelihood path; leaving it at 8 with "
                         "--mdm_carry_S 1 gives a HYBRID (one deep step then shallow) "
                         "that the audit never scored.")
    ap.add_argument("--rcd", default="off", choices=["off", "on"],
                    help="RCD (arXiv 2601.22954) residual-context injection at the "
                         "INPUT EMBEDDING of still-masked positions. Orthogonal to "
                         "--mdm_carry (which rewrites the LOOP STATE). off = legacy.")
    ap.add_argument("--rcd_T_res", type=float, default=1.0,
                    help="Eq.3 entropy temperature. The paper never states it. "
                         "MEASURED on our 1.3B: alpha = .026/.080/.178/.327/.643/.826 "
                         "at T_res = .25/.5/.75/1/1.5/2. T_res>=1.5 is the known "
                         "destruction zone (their Fig.5 fixed-0.3 collapsed to 0.3%%).")
    ap.add_argument("--rcd_gain", type=float, default=1.0,
                    help="multiplies alpha. 0 = path-matched identity control.")
    # SOURCED FROM rcd.CONTENT_MODES, not hardcoded: the two lists drifted apart when
    # "topk" was added for Soft-Masked, and argparse rejected every Table-B cell at parse
    # time (job 1828316 -- only the alpha-probe cells, which pass no content flag,
    # survived).  Deriving the choices makes that class of drift impossible.
    import rcd as _rcd_modes
    ap.add_argument("--rcd_content", default="soft",
                    choices=list(_rcd_modes.CONTENT_MODES),
                    help="soft = Eq.1 as published; zero = PURE MAGNITUDE control; "
                         "centroid = content-free at ~right scale; shuffled = "
                         "wrong-sequence content; soft_normed = Eq.1 rescaled to "
                         "||E([MASK])||; topk = Soft-Masked DLM's top-k renormalised "
                         "mixture (use with a softmdlm checkpoint).")
    ap.add_argument("--rcd_topk", type=int, default=3,
                    help="k for --rcd_content topk (Soft-Masked DLM; 3 for language)")
    ap.add_argument("--scmdm", default="off", choices=("off", "on", "zero"),
                    help="SCMDM (2604.26985) concat fusion. 'on' carries the previous "
                         "step's full clean-state distribution; 'zero' feeds the paper's "
                         "own null 0_sc at every step (its Table-A analogue -- note the "
                         "additive fusion, paper variant 2, so 0_sc adds exactly zero); 'off' leaves "
                         "the model untouched.")
    ap.add_argument("--relay_drift", action="store_true",
                    help="log cosine(h_t, h_1) across the denoising trajectory: measures how "
                         "far the deployed carry moves from the one-hop distribution the "
                         "trainer showed the model. Diagnostic only; does not change sampling.")
    ap.add_argument("--loopcarry", default="off",
                    choices=("off", "on", "shuffled", "zero", "scaled", "3sr"),
                    help="LOOP-STATE carry: the recurrent block's exit state at denoising "
                         "step t becomes its INITIAL state at t+1. 'shuffled' rolls it "
                         "across the batch (structure-matched wrong state); 'zero' inits "
                         "at zero; 'scaled' multiplies by --loopcarry_gamma.")
    ap.add_argument("--loopcarry_gamma", type=float, default=1.0,
                    help="dose for --loopcarry scaled")
    ap.add_argument("--reveal_order", default="confidence",
                    choices=("confidence", "random"),
                    help="which masked positions commit each denoising step. "
                         "'confidence' (default, unchanged) takes the most confident; "
                         "'random' takes them uniformly, which is HoReKa's sampler "
                         "order. Values are the argmax either way -- this varies only "
                         "WHICH positions commit. The last cross-site axis alpha cannot "
                         "see.")
    # ---- 3SR gate knobs. Defaults are HoReKa's CODE defaults (Cofre/src/
    # load_looped_reuse.py:20-21,45-46), which is what their every 3SR ModelSpec
    # actually runs -- NOT the CoFRe paper's quoted row (masked 0.75-0.90, changed
    # max 0.2). Those are different gates; see eval/loopcarry.py's docstring.
    ap.add_argument("--loopcarry_visible", type=float, default=1.0,
                    help="3SR alpha for a visible token unchanged since the last step")
    ap.add_argument("--loopcarry_masked", type=float, nargs=2, default=(0.6, 0.9),
                    metavar=("MIN", "MAX"),
                    help="3SR alpha ramp for still-masked tokens, interpolated on vf")
    ap.add_argument("--loopcarry_changed", type=float, nargs=2, default=(0.0, 0.3),
                    metavar=("MIN", "MAX"),
                    help="3SR alpha ramp for newly-revealed/changed tokens")
    ap.add_argument("--loopcarry_vf_basis", default="maskable",
                    choices=("maskable", "seq"),
                    help="what vf is a fraction OF. 'maskable' (default) = the span "
                         "generation fills, which is what HoReKa's whole-sequence mean "
                         "computes in their unprompted OWT setting. 'seq' is their "
                         "literal expression, which in a few-shot prompted setting is "
                         "pinned near 1 by the always-visible prompt.")
    ap.add_argument("--rcd_probe", action="store_true",
                    help="report alpha/confidence/delta-norm/self-agreement per "
                         "denoising step WITHOUT injecting. Safe with --rcd off.")
    ap.add_argument("--relay", default="off", choices=["off", "on"],
                    help="RELAY / Loopholing cross-step carry (arXiv 2605.22967 Eq.2 / "
                         "2510.19304): ADD LN_relay(h_{t+1}) -- the previous denoising "
                         "step's TERMINAL HIDDEN STATE (ln_f) -- to the next step's "
                         "token embedding, with a cold start h_0 = 0. Needs a "
                         "runs/ldlm-1_3b-relay2-* checkpoint: it carries the trained "
                         "ln_relay.{weight,bias}, which the stock class does not have "
                         "and which are SILENTLY DISCARDED if this flag is off. "
                         "Orthogonal to --mdm_carry (loop state) and mutually exclusive "
                         "with --rcd (both swap the wte class). off = legacy.")
    ap.add_argument("--relay_content", default="real",
                    choices=["real", "zero", "shuffled"],
                    help="passed straight to relay.make_delta: real = Eq.2 as "
                         "published; zero = delta:=0 on the SAME code path (the "
                         "path-matched inert control); shuffled = another sequence's "
                         "carry at identical norm (wrong-content control; degenerate "
                         "on a B=1 batch, which is counted and reported).")
    ap.add_argument("--relay_gain", type=float, default=1.0,
                    help="multiplies delta. 0.0 is the path-matched identity control "
                         "(the state is captured and LN'd, only the addition is inert).")
    ap.add_argument("--relay_site", default="post_ln_f",
                    choices=["post_ln_f", "pre_ln_f"],
                    help="which tensor is carried: post_ln_f = transformer.ln_f's "
                         "OUTPUT (Relay's terminal hidden state); pre_ln_f = the same "
                         "call's INPUT (Loopholing's). Must match the arm's training "
                         "manifest -- a mismatch is warned about at load time.")
    ap.add_argument("--relay_cold", default="skip", choices=["skip", "zeros"],
                    help="what a trajectory's FIRST denoising step receives. skip "
                         "(default, and every number in results/ to date) parks nothing, "
                         "so that step is bitwise a vanilla step. zeros is LDDM's "
                         "convention (Cofre/src/dit_lddm.py:487-488): a missing "
                         "predecessor becomes zeros_like(x) and the LayerNorm STILL "
                         "runs, injecting LN(0) = beta. These coincide only while beta "
                         "== 0 -- true at init, false after training (||beta|| = 0.42 / "
                         "0.63 on our relayanneal checkpoints, 0.732 on the released "
                         "LDDM-M, where HoReKa measure 47,054 vs 21.87 val PPL for "
                         "skip vs zeros). REQUIRED for a loophole-arm checkpoint: it was "
                         "trained with beta as its 'no predecessor' token and never saw "
                         "an uninjected step.")
    ap.add_argument("--relay_probe", action="store_true",
                    help="measure and report the carry statistics WITHOUT injecting "
                         "(the analogue of --rcd_probe): the ln_f state is captured and "
                         "LN_relay(h) is built and measured, but nothing is parked on "
                         "the embedding. Safe with --relay off, including on a "
                         "checkpoint that predates the gate (ln_relay then stays at its "
                         "fresh init, and that is reported loudly).")
    ap.add_argument("--mdm_carry_account", action="store_true",
                    help="install the block-forward/wall-clock accounting even with "
                         "--mdm_carry off. Use it on the EQUAL-BLOCK CONTROL arm "
                         "(--mdm_carry off --num_steps <mdm_carry_S>) so its measured "
                         "blocks/step can be matched against the carry arm's. "
                         "Numerically inert (proven bit-identical), but it adds 12 "
                         "forward hooks + 2 device barriers per denoising step, so a "
                         "run with it is NOT wall-clock-comparable to the recorded "
                         "pre-carry runs. Off by default: the default path stays "
                         "instrumentation-free.")
    ap.add_argument("--mdm_carry_dropout", type=float, default=0.0,
                    help="probability of ignoring the carry at a step (robustness "
                         "diagnostic); a dropped step falls back to --mdm_carry_S0. "
                         "1.0 gives a PATH-MATCHED baseline: the hand-rolled trunk on "
                         "every step with no carry, bit-identical to --mdm_carry off. "
                         "Keyed by --seed, so two seeds give two drop realisations.")
    ap.add_argument("--tasks", required=True, help="comma-separated lm_eval task names")
    ap.add_argument("--num_fewshot", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=48, help="loglikelihood batch size")
    ap.add_argument("--gen_batch_size", type=int, default=32,
                    help="generation batch size (left-padding + key-padding mask); "
                         "1 = legacy per-sample decoding")
    ap.add_argument("--num_steps", type=int, default=8,
                    help="fixed loop count for the recurrent core (checkpoints trained with "
                         "mean_recurrence=8)")
    ap.add_argument("--max_gen_toks", type=int, default=24,
                    help="generation cap; tasks early-stop at '\\n' anyway (use ~160 for CoT)")
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer dir/repo; default SandyResearch/parcae-tokenizer")
    ap.add_argument("--seed", type=int, default=1234,
                    help="seeds the random recurrent-state init (state_init='like-init')")
    ap.add_argument("--output_path", default=None)
    ap.add_argument("--confirm_run_unsafe_code", action="store_true",
                    help="forward confirm_run_unsafe_code=True to lm_eval. REQUIRED for "
                         "the code benchmarks (humaneval, mbpp, humaneval_plus, "
                         "mbpp_plus): their yaml sets `unsafe_code: true`, and "
                         "lm_eval/evaluator.py:492 raises ValueError unless this is "
                         "set. Those tasks ALSO need HF_ALLOW_CODE_EVAL=1 exported in "
                         "the environment (evaluate's code_eval metric checks the env "
                         "var itself, at task-module IMPORT time). Off by default, so "
                         "every existing job script is byte-identical: no task without "
                         "`unsafe_code: true` is affected. Enabling it lets the harness "
                         "exec model-generated python in a subprocess on the compute "
                         "node -- only ever do that for the vetted code tasks above.")
    ap.add_argument("--include_path", default=None,
                    help="comma-separated EXTRA task dirs, appended after my_tasks (default: "
                         "none = unchanged behaviour). Used to score the baselines on LDLM's "
                         "generative-letter twins of the MC primitives "
                         "so they are "
                         "comparable to the generation-only ELF arm. NB that tree also defines "
                         "math tasks whose names collide with my_tasks' — only pass it when the "
                         "tasks you request are unambiguous (e.g. the *_gen ones).")
    args = ap.parse_args()
    if args.output_path is not None:
        args.output_path = str(Path(args.output_path).resolve())

    # my_tasks data files are loaded via paths relative to the harness repo root
    if HARNESS_REPO is not None:
        os.chdir(HARNESS_REPO)
    os.environ.setdefault("HF_DATASETS_TRUST_REMOTE_CODE", "1")

    import torch
    from accelerate import Accelerator
    from receval.tasks.lm_eval import LMEvalModel
    from receval.models.parcae import ModelingParcae
    from parcae_lm.tokenizer import Tokenizer
    from lm_eval import evaluator
    from lm_eval.tasks import TaskManager

    # Multi-GPU request sharding: under `accelerate launch --num_processes N`, each
    # rank evaluates a 1/N shard of every task's docs (lm-eval handles the split via
    # lm.rank/world_size and gathers metrics to rank 0 with torch.distributed).
    acc = Accelerator()
    rank, world = acc.process_index, acc.num_processes
    if world > 1:
        device = torch.device(f"cuda:{acc.local_process_index % max(torch.cuda.device_count(), 1)}")
    else:
        device = torch.device(args.device)

    torch.manual_seed(args.seed + rank)

    arch = args.arch
    if arch == "auto":
        name = (args.model_name or args.model or "").lower()
        arch = "gpt" if "gpt" in name else "parcae"

    if rank == 0:
        print(f"model={args.model or args.checkpoint_path}  arch={arch}\n"
              f"num_steps(fixed)={args.num_steps}{' (ignored: gpt)' if arch == 'gpt' else ''}  "
              f"batch_size={args.batch_size}  gen_batch_size={args.gen_batch_size}  "
              f"max_gen_toks={args.max_gen_toks}  fewshot={args.num_fewshot}  seed={args.seed}  "
              f"world_size={world}", flush=True)

    # Validate the carry flags BEFORE the (slow) checkpoint load, and validate them
    # even when the carry is off -- a stray --mdm_carry_S in a job script used to be
    # silently ignored and then echoed into the baseline run's accounting.
    assert 0.0 <= args.mdm_carry_dropout <= 1.0, args.mdm_carry_dropout
    assert args.mdm_carry_S is None or args.mdm_carry_S >= 0, args.mdm_carry_S
    assert args.mdm_carry_S0 is None or args.mdm_carry_S0 >= 1, args.mdm_carry_S0
    if args.mdm_carry != "off":
        assert arch == "ldlm", (f"--mdm_carry {args.mdm_carry} requires --arch ldlm "
                                f"(got {arch}): only the looped trunk has a loop state")
        if rank == 0:
            print(f"mdm_carry={args.mdm_carry} "
                  f"(content={_CARRY_2X2[args.mdm_carry][0]}, "
                  f"magnitude={_CARRY_2X2[args.mdm_carry][1]})  "
                  f"mdm_carry_S={args.mdm_carry_S}  "
                  f"mdm_carry_S0={args.mdm_carry_S0}  "
                  f"mdm_carry_dropout={args.mdm_carry_dropout}  "
                  f"mdm_gen_steps={args.mdm_gen_steps}  "
                  f"(carry applies to generate_until ONLY; loglikelihood runs "
                  f"uncarried at num_steps={args.num_steps})", flush=True)
    if rank == 0 and args.mdm_carry == "off" and args.mdm_carry_account:
        print(f"mdm_carry=off with --mdm_carry_account: this is the EQUAL-BLOCK CONTROL "
              f"arm at num_steps={args.num_steps}; block counts are measured, ids/scores "
              f"are bit-identical to a plain off run, wall clock is not comparable to "
              f"the recorded pre-carry runs", flush=True)
    if rank == 0 and args.mdm_carry == "off" and (
            args.mdm_carry_S is not None or args.mdm_carry_S0 is not None
            or args.mdm_carry_dropout != 0.0):
        print(f"WARNING: --mdm_carry off, so --mdm_carry_S={args.mdm_carry_S} "
              f"--mdm_carry_S0={args.mdm_carry_S0} "
              f"--mdm_carry_dropout={args.mdm_carry_dropout} are IGNORED; this is the "
              f"baseline arm at num_steps={args.num_steps}", flush=True)

    # ---- RELAY flag validation + LayerNorm eps resolution, BEFORE the slow load ----
    # IDENTITY: with --relay off and no --relay_probe this block does nothing at all and
    # relay_ln_eps stays None, which is what gates every relay branch further down.
    relay_ln_eps = None
    relay_manifest = None
    if args.relay != "off" or args.relay_probe:
        assert arch == "ldlm", (
            f"--relay needs the LOOPED masked-diffusion trunk (--arch ldlm), got {arch}")
        assert args.checkpoint_path, (
            "--relay/--relay_probe needs --checkpoint_path (a Stage-2 relay checkpoint); "
            "the --model from_pretrained path has no ln_relay to load")
        assert not (args.relay != "off" and args.rcd != "off"), (
            "--relay on and --rcd on both reassign model.transformer.wte.__class__; run "
            "them as separate arms")
        sys.path.insert(0, str(Path(__file__).resolve().parent))   # eval/ -> import relay
        import relay as _relay_boot
        assert args.relay_site in _relay_boot.SITES, args.relay_site
        assert args.relay_content in _relay_boot.CONTENT_MODES, args.relay_content
        relay_ln_eps = float(_relay_boot.RELAY_LN_EPS)
        eps_src = "eval/relay.py RELAY_LN_EPS (no training manifest found)"
        # train_relay_stage2.py writes <out_dir>/relay_stage2_manifest.json, and out_dir
        # is the run dir, i.e. the GRANDPARENT of checkpoints-DDPStrategy/step-*.
        man_p = (Path(args.checkpoint_path).resolve().parent.parent
                 / "relay_stage2_manifest.json")
        if man_p.exists():
            relay_manifest = json.loads(man_p.read_text())
            if relay_manifest.get("ln_eps") is not None:
                relay_ln_eps = float(relay_manifest["ln_eps"])
                eps_src = f"manifest {man_p}"
            # Train/eval drift in the carried TENSOR is silent and would look like a
            # weak-but-real effect, so say so loudly rather than assert (a deliberate
            # cross-site sensitivity arm is a legitimate thing to run).
            m_site = relay_manifest.get("site")
            if m_site and m_site != args.relay_site and rank == 0:
                print(f"WARNING: --relay_site {args.relay_site} but this arm was TRAINED "
                      f"at site={m_site} (manifest {man_p}). The gate was fitted to a "
                      f"different tensor; this is only valid as a deliberate sensitivity "
                      f"arm.", flush=True)
            if relay_manifest.get("enabled") is False and args.relay != "off" and rank == 0:
                print(f"WARNING: manifest arm={relay_manifest.get('arm')} has "
                      f"enabled=false (the CONTROL arm: the gate never left its zero "
                      f"init), so --relay on will inject an identically-zero delta.",
                      flush=True)
        if rank == 0:
            print(f"relay={args.relay} content={args.relay_content} "
                  f"gain={args.relay_gain} site={args.relay_site} "
                  f"probe={args.relay_probe} ln_eps={relay_ln_eps} "
                  f"(eps source: {eps_src})  "
                  f"(relay applies to generate_until ONLY; the loglikelihood path runs "
                  f"uncarried at num_steps={args.num_steps})", flush=True)

    if args.checkpoint_path:
        assert args.model_name, "--checkpoint_path requires --model_name (registry config name)"
        # trainer checkpoints pickle a FLOPBreakdown from scripts/cost.py
        sys.path.insert(0, str(PARCAE_REPO / "scripts"))
        import parcae_lm
        from receval.models.gpt import ModelingGPT
        if arch == "mdm":
            config = parcae_lm.create_config(args.model_name, vocab_size=32769,
                                             causal=False, use_fused_head="pytorch")
        elif arch == "ldlm":
            config = parcae_lm.create_config(args.model_name, vocab_size=32769,
                                             causal=False, use_fused_head="pytorch",
                                             prelude_norm=True)
        elif arch == "uniform":
            # uniform noise -> NO mask row, real vocab 32768; needs time conditioning
            config = parcae_lm.create_config(args.model_name, vocab_size=32768,
                                             causal=False, use_fused_head="pytorch",
                                             time_conditioning=True)
        elif arch == "uniform-looped":
            config = parcae_lm.create_config(args.model_name, vocab_size=32768,
                                             causal=False, use_fused_head="pytorch",
                                             prelude_norm=True, time_conditioning=True)
        else:
            config = parcae_lm.create_config(args.model_name)
        cls = ModelingGPT if arch in ("gpt", "mdm", "uniform") else ModelingParcae
        model = cls(config)
        state = torch.load(args.checkpoint_path, map_location="cpu", weights_only=False)
        sd = state.get("model", state)
        cleaned = {}
        for k, v in sd.items():
            for pre in ["module.", "_orig_mod.", "model."]:
                if k.startswith(pre):
                    k = k[len(pre):]
            cleaned[k] = v
        # ---- RELAY: attach the gate BEFORE load_state_dict --------------------
        # THE BUG THIS PREVENTS: load_state_dict(..., strict=False) returns
        # (missing, unexpected) and only `missing` is asserted below; `unexpected` is
        # merely printed. A relay checkpoint loaded into the STOCK class therefore puts
        # ln_relay.weight/bias into `unexpected`, DISCARDS the trained gate, and scores
        # the base model -- a perfect-looking null. Creating the module first makes
        # those keys expected. Assigned after the constructor, so (as in
        # RelayParcae.__init__) it sorts LAST in state_dict() and no pre-existing key
        # moves. IDENTITY: relay_ln_eps is None unless --relay on / --relay_probe, so a
        # default run attaches nothing and reaches load_state_dict unchanged.
        _relay_keys = ("ln_relay.weight", "ln_relay.bias")
        if relay_ln_eps is not None:
            model.ln_relay = torch.nn.LayerNorm(config.n_embd, eps=relay_ln_eps)
        # ---- THE TWO ADJACENT PAPERS: same pre-load attach, same reason -------------
        # A softmdlm checkpoint carries sm_gate.raw_{s,a,b} and an scmdm one carries
        # transformer.wte.{proj_sc,fuse}.weight.  Loaded into the stock classes those keys
        # land in `unexpected`, are SILENTLY discarded, and the run scores the base model
        # -- a perfect-looking null.  Create them first so the keys are expected.
        _sm_keys = ("sm_gate.raw_s", "sm_gate.raw_a", "sm_gate.raw_b")
        _sc_keys = ("transformer.wte.proj_sc.weight",)
        if args.rcd_content == "topk":
            import rcd as _rm
            model.add_module("sm_gate", _rm.SoftMaskGate())
        if args.scmdm != "off":
            import carry_papers as _cp
            # DETECT THE FUSION FROM THE CHECKPOINT, never from the environment. Which
            # variant a checkpoint was trained with is a property OF THE FILE; making the
            # eval depend on SCMDM_FUSION being exported would mean a concat checkpoint
            # evaluated without it silently builds the ADDITIVE embedding, `fuse.weight`
            # lands in `unexpected`, is discarded, and the run scores a different model.
            _has_fuse = any(k.endswith("wte.fuse.weight") for k in cleaned)
            _cp.SCMDMEmbedding.ADDITIVE = not _has_fuse
            if _has_fuse:
                _sc_keys = _sc_keys + ("transformer.wte.fuse.weight",)
            _cp.install_scmdm(model, int(config.padded_vocab_size), int(config.n_embd))
            if rank == 0:
                print(f"[SCMDM] checkpoint fusion = "
                      f"{'CONCAT (fuse.weight present)' if _has_fuse else 'ADDITIVE'}",
                      flush=True)
        missing, unexpected = model.load_state_dict(cleaned, strict=False)
        # hand the extra tensors to the driver (it re-reads the gate from here)
        model._eval_extra_sd = {k: v for k, v in cleaned.items()
                               if k.startswith(("sm_gate.", "transformer.wte.proj_sc",
                                                "transformer.wte.fuse"))}
        if args.rcd_content == "topk":
            _m = [k for k in _sm_keys if k in missing]
            assert not _m, (
                f"--rcd_content topk but {_m} are NOT in {args.checkpoint_path}: this is "
                f"not a softmdlm checkpoint and the learned gate would run at its ~1e-6 "
                f"init, i.e. lambda == 0 and the arm would score as the plain model.")
            assert not unexpected, f"unexpected keys would be DISCARDED: {unexpected[:8]}"
        if args.scmdm != "off":
            _m = [k for k in _sc_keys if k in missing]
            assert not _m, (
                f"--scmdm but {_m} are NOT in {args.checkpoint_path}: this is not an "
                f"scmdm checkpoint; proj_sc would run at its ZERO init, which makes the "
                f"fusion the exact identity, and the arm would score as the plain model.")
            assert not unexpected, f"unexpected keys would be DISCARDED: {unexpected[:8]}"
            if _has_fuse:
                _fw = cleaned["transformer.wte.fuse.weight"]
                _d = int(_fw.shape[0])
                _carry = float(_fw[:, _d:].float().norm())
                assert _carry > 0.0, (
                    f"--scmdm on a CONCAT checkpoint whose fuse carry half is exactly "
                    f"zero ({args.checkpoint_path}): the carry path never trained, so the "
                    f"fusion is the identity on e and this would score the plain model "
                    f"under an SCMDM label.")
                if rank == 0:
                    print(f"[SCMDM] ||fuse carry half|| = {_carry:.6f}", flush=True)
        if rank == 0:
            print(f"loaded {args.checkpoint_path}: {len(missing)} missing / "
                  f"{len(unexpected)} unexpected keys", flush=True)
        if args.relay != "off":
            # 1. the trained gate must really be in the file. A non-relay checkpoint
            #    would otherwise run at the fresh LayerNorm init (gamma=1, beta=0) and
            #    report a "relay" number produced by an untrained gate.
            _rmiss = [k for k in _relay_keys if k in missing]
            assert not _rmiss, (
                f"--relay on but {_rmiss} are NOT in {args.checkpoint_path}: this is a "
                f"NON-RELAY checkpoint and the gate would run at its fresh, untrained "
                f"init. Point --checkpoint_path at a "
                f"runs/ldlm-1_3b-relay2-<arm>/checkpoints-DDPStrategy/step-* file.")
            # 2. nothing may be dropped. Unexpected keys are SILENTLY discarded by
            #    load_state_dict, which is exactly how a trained gate goes missing.
            assert not unexpected, (
                f"--relay on and load_state_dict reported {len(unexpected)} UNEXPECTED "
                f"key(s), which are silently DISCARDED: {list(unexpected)[:8]}. The run "
                f"would score a different model than the one on disk.")
        elif relay_ln_eps is not None:
            # --relay_probe on a checkpoint that predates the gate: the ONLY two keys
            # excused from `assert not missing`, and excused loudly.
            _rmiss = [k for k in missing if k in _relay_keys]
            if _rmiss:
                missing = [k for k in missing if k not in _relay_keys]
                print(f"WARNING: --relay_probe with no trained gate in this checkpoint "
                      f"({_rmiss}); ln_relay stays at its FRESH init (gamma=1, beta=0), "
                      f"so the probe measures the carry GEOMETRY, not a trained gate. "
                      f"Nothing is injected (--relay off).", flush=True)
        assert not missing, f"missing model keys, first: {missing[:3]}"
        model = model.to(device)
        model.eval()
    else:
        assert args.model, "need --model or --checkpoint_path"
        model = ModelingParcae.from_pretrained(args.model, device=device)
    # Fail fast if the model didn't land on the GPU (a CPU fallback would crawl for
    # hours and starve sibling ranks instead of erroring). See job 969148 post-mortem.
    mdev = next(model.parameters()).device
    print(f"model on device: {mdev} (visible={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)
    assert mdev.type == "cuda", f"model is on {mdev}, expected CUDA — aborting to avoid CPU crawl"

    if args.tokenizer is not None:
        tokenizer = Tokenizer.from_directory(args.tokenizer) if Path(args.tokenizer).is_dir() \
            else Tokenizer.from_pretrained(args.tokenizer)
    elif args.model and (Path(args.model) / "tokenizer.json").exists():
        tokenizer = Tokenizer.from_directory(Path(args.model))
    elif os.environ.get("PARCAE_TOKENIZER_DIR") and \
            (Path(os.environ["PARCAE_TOKENIZER_DIR"]) / "tokenizer.json").exists():
        tokenizer = Tokenizer.from_directory(os.environ["PARCAE_TOKENIZER_DIR"])
    else:
        tokenizer = Tokenizer.from_pretrained("SandyResearch/parcae-tokenizer")

    seq_len = getattr(model.config, "block_size", 2048)
    settings = Settings(device, args.precision, seq_len, rank=rank, world_size=world)
    LMClass = build_lm_class(LMEvalModel, torch)
    lm = LMClass(model, tokenizer, settings, args.num_steps, args.batch_size, args.max_gen_toks,
                 gen_batch_size=args.gen_batch_size, arch=arch,
                 mdm_mc_num=args.mdm_mc_num, mdm_gen_steps=args.mdm_gen_steps,
                 uniform_t_steps=args.uniform_t_steps, uniform_mc_num=args.uniform_mc_num,
                 uniform_gen_steps=args.uniform_gen_steps,
                 rcd=args.rcd, rcd_T_res=args.rcd_T_res, rcd_gain=args.rcd_gain,
                 rcd_content=args.rcd_content, rcd_probe=args.rcd_probe,
                 rcd_topk=args.rcd_topk, scmdm=args.scmdm,
                 relay_drift=args.relay_drift,
                 loopcarry=args.loopcarry, loopcarry_gamma=args.loopcarry_gamma,
                 loopcarry_vf_basis=args.loopcarry_vf_basis,
                 loopcarry_visible=args.loopcarry_visible,
                 loopcarry_masked=args.loopcarry_masked,
                 loopcarry_changed=args.loopcarry_changed,
                 relay=args.relay, relay_content=args.relay_content,
                 relay_gain=args.relay_gain, relay_site=args.relay_site,
                 relay_probe=args.relay_probe, relay_ln_eps=relay_ln_eps,
                 relay_cold=args.relay_cold, reveal_order=args.reveal_order,
                 mdm_carry=args.mdm_carry, mdm_carry_S=args.mdm_carry_S,
                 mdm_carry_dropout=args.mdm_carry_dropout,
                 mdm_carry_S0=args.mdm_carry_S0, mdm_carry_seed=args.seed,
                 mdm_carry_account=args.mdm_carry_account)

    _inc = [str(HARNESS_REPO / "my_tasks")] if HARNESS_REPO is not None else []
    if args.include_path:
        _inc += [p for p in args.include_path.split(",") if p]
    # _inc may be empty when LM_EVAL_REPO is unset and no --include_path was given;
    # lm-eval wants None for 'no extra task dirs', a str for one, a list for several.
    tm = TaskManager(include_path=(None if not _inc else
                                   _inc if len(_inc) > 1 else _inc[0]))
    t0 = time.time()
    results = evaluator.simple_evaluate(model=lm, tasks=args.tasks.split(","),
                                        num_fewshot=args.num_fewshot, limit=args.limit,
                                        task_manager=tm,
                                        confirm_run_unsafe_code=args.confirm_run_unsafe_code)
    print(f"evaluation took {time.time() - t0:.1f}s", flush=True)
    # Measured block-forward + wall-clock accounting for the mdm/ldlm sampler.
    # Printed (rank 0 only) whenever a carry was REQUESTED -- including when it never
    # engaged, which is exactly the case a gate on denoising_steps used to hide -- or
    # when --mdm_carry_account asked for it. Never on a default run, so plain
    # `--mdm_carry off` stdout and output-file shape are unchanged.
    rcd_rep = lm.rcd_report() if hasattr(lm, "rcd_report") else None
    if rcd_rep is not None and rank == 0:
        print("RCD report (rank-local): " + json.dumps(rcd_rep, default=str),
              flush=True)
        _pb = rcd_rep.get("probe")
        if isinstance(_pb, dict):
            print(f"RCD probe: alpha(T=1) mean={_pb['alpha_T1_mean']} "
                  f"p50={_pb['alpha_T1_p50']} p90={_pb['alpha_T1_p90']} | "
                  f"top1_conf={_pb['top1_conf_mean']} | "
                  f"||delta||={_pb['delta_norm_mean']} "
                  f"||E[MASK]||={_pb['emb_mask_norm']} "
                  f"ratio={_pb['delta_over_embmask']} | "
                  f"self_agree={_pb['top1_self_agree']} "
                  f"over {_pb['n_steps_recorded']} steps", flush=True)
    # RELAY report. Emitted whenever the flag was set -- INCLUDING when the carry never
    # engaged (a loglikelihood-only task list), which is the case a gate on the step
    # count would hide. relay_report() is non-None from __init__ onward, so this fires.
    # ---- LOOP-STATE CARRY report. Printed for every mode, but it EARNS its place in
    # 3sr: that gate degenerates to full reuse if every alpha is 1 and to no reuse if
    # every alpha is 0, and in both cases the run still produces a plausible accuracy
    # with no error anywhere. alpha_spread and the per-class alphas are the only thing
    # that distinguishes a live gate from a dead one after the fact.
    _lc_rep = None
    if getattr(lm, "_lc", None) is not None:
        _lc_rep = lm._lc.report(lm.model)
    if _lc_rep is not None and rank == 0:
        print("LOOPCARRY report (rank-local): " + json.dumps(_lc_rep, default=str), flush=True)
        if _lc_rep.get("mode") == "3sr":
            print(f"LOOPCARRY 3SR: vf_basis={_lc_rep['vf_basis']} "
                  f"gate_calls={_lc_rep['gate_calls']} "
                  f"carries_applied={_lc_rep['carries_applied']} | "
                  f"mean_vf={_lc_rep['mean_vf']:.4f} mean_alpha={_lc_rep['mean_alpha']:.4f} "
                  f"alpha_spread={_lc_rep['alpha_spread']:.4f} | "
                  f"alpha vis={_lc_rep['alpha_vis']} mask={_lc_rep['alpha_mask']} "
                  f"chg={_lc_rep['alpha_chg']} | "
                  f"frac vis={_lc_rep['frac_vis']:.3f} mask={_lc_rep['frac_mask']:.3f} "
                  f"chg={_lc_rep['frac_chg']:.3f}", flush=True)
            assert _lc_rep["gate_calls"] > 0, (
                "LOOPCARRY 3SR: the gate never fired -- every forward took the cold "
                "start, so this run is NO-REUSE wearing a 3sr name")
            assert _lc_rep["alpha_spread"] > 1e-6, (
                "LOOPCARRY 3SR: alpha is constant across all three token classes "
                f"({_lc_rep['alpha_spread']}), so the gate is dead and this run is "
                "either full reuse or no reuse, not 3SR")
            # alpha_spread alone CANNOT distinguish 3SR from a 2-state gate: with the
            # "changed" class empty, vis (1.0) and masked (~0.7) still differ, so the
            # spread assert passes. Only this one catches the id-aliasing failure mode.
            assert _lc_rep["frac_chg"] > 0.0, (
                "LOOPCARRY 3SR: the 'changed' token class never fired "
                f"(frac_chg={_lc_rep['frac_chg']}, alpha_chg={_lc_rep['alpha_chg']}). "
                "Every denoising step after the first reveals at least one token, so "
                "this means x and x_prev are the same tensor -- the gate is 2-state "
                "and this run is NOT 3SR")
    # Keep it with the numbers it produced: a log line is lost the moment the
    # results json is copied anywhere.
    if _lc_rep is not None:
        try:
            lm._loopcarry_report = _lc_rep
        except Exception:
            pass
    relay_rep = lm.relay_report() if hasattr(lm, "relay_report") else None
    if relay_rep is not None and rank == 0:
        print("RELAY report (rank-local): " + json.dumps(relay_rep, default=str),
              flush=True)
        _rm = relay_rep.get("mean") or {}
        _dr = getattr(getattr(lm, "model", lm), "_drift_rows", None) or getattr(lm, "_drift_rows", None)
        if _dr:
            import statistics as _st
            _by = {}
            for hop, c1, cp, nrm in _dr:
                _by.setdefault(hop, []).append((c1, cp, nrm))
            print("RELAY-DRIFT hop cos_to_h1 cos_to_prev ||h||   (n trajectories per hop)")
            for hop in sorted(_by):
                if hop > 64 and hop % 16:      # dense early, sparse late
                    continue
                v = _by[hop]
                print(f"RELAY-DRIFT {hop:4d} {_st.mean(x[0] for x in v):+.4f} "
                      f"{_st.mean(x[1] for x in v):+.4f} {_st.mean(x[2] for x in v):8.3f}  n={len(v)}")
        print(f"RELAY summary: relay={relay_rep['relay']} site={relay_rep['site']} "
              f"content={relay_rep['content']} gain={relay_rep['gain']} "
              f"ln_eps={relay_rep['ln_eps']} | batches={relay_rep['batches']} "
              f"forwards={relay_rep['forwards']} "
              f"injections={relay_rep['injections']} "
              f"(expected {relay_rep['expected_injections']}) "
              f"cold_starts={relay_rep['cold_starts']} "
              f"accounting_ok={relay_rep['accounting_ok']} | "
              f"gamma_rms={_rm.get('gamma_rms')} beta_rms={_rm.get('beta_rms')} "
              f"||h||={_rm.get('h_norm_mean')} ||delta||={_rm.get('delta_norm_mean')} "
              f"(closed form {_rm.get('predicted_delta_norm')}) "
              f"delta/||E[MASK]||={_rm.get('delta_over_embmask')} "
              f"delta/||E[real]||={_rm.get('delta_over_embreal')} "
              f"over {relay_rep['n_stat_steps']} measured steps", flush=True)
    if relay_rep is not None and relay_rep["relay_never_engaged"]:
        # NOT gated on rank 0: the counters are rank-local and only rank 0's report is
        # written to the results file, so a rank-0-only warning could miss a shard that
        # got no generative task at all.
        print(f"WARNING: rank {rank}: --relay {args.relay} was requested but NO "
              f"denoising step ever received a carry (forwards="
              f"{relay_rep['forwards']}, batches={relay_rep['batches']}). This run is "
              f"IDENTICAL to --relay off and must NOT be filed as a relay arm. Causes: "
              f"a loglikelihood-only task list (the carry is generate_until only), or "
              f"--mdm_gen_steps 1 (a single step has no predecessor).", flush=True)
    carry_rep = lm.carry_report() if hasattr(lm, "carry_report") else None
    if (carry_rep is not None and rank == 0
            and (args.mdm_carry != "off" or args.mdm_carry_account)):
        print(f"mdm_carry accounting (rank {rank}/{world}, rank-local): "
              + json.dumps(carry_rep, default=str), flush=True)
        print(f"mdm_carry summary: denoising_steps={carry_rep['denoising_steps']} "
              f"steps_with_carry={carry_rep['steps_with_carry']} "
              f"steps_without_carry={carry_rep['steps_without_carry']} "
              f"loglikelihood_forwards={carry_rep['loglikelihood_forwards']} "
              f"blocks/step={carry_rep['block_forwards_per_denoising_step']:.3f} "
              f"(uncarried share {carry_rep['uncarried_share_of_block_forwards']}) "
              f"S_hist={carry_rep['step_S_producer_hist']}", flush=True)
        if carry_rep["carry_never_engaged"]:
            print(f"WARNING: --mdm_carry {args.mdm_carry} was requested but NO denoising "
                  f"step ever received a carry (generate_until denoising steps: "
                  f"{carry_rep['denoising_steps']}, uncarried loglikelihood forwards: "
                  f"{carry_rep['loglikelihood_forwards']}). This run is IDENTICAL to "
                  f"--mdm_carry off and must NOT be filed as a carry arm. Causes: a "
                  f"loglikelihood-only task list (the carry is generate_until only), or "
                  f"--mdm_gen_steps 1 (a single step has no predecessor).", flush=True)
    if carry_rep is not None and carry_rep.get("carry_arm_contaminated"):
        # NOT gated on rank 0, unlike the accounting block above: the counters are
        # rank-local and rank 0's shard is not the one most likely to end in a tail
        # batch of one, so a rank-0-only warning would miss a shuffled arm that
        # degenerated on another rank (whose report is never written to the file).
        print(f"WARNING: rank {rank}: --mdm_carry shuffled ran "
              f"{carry_rep['shuffled_degenerate_B1_steps']} step(s) on "
              f"{carry_rep['shuffled_degenerate_B1_batches']} batch(es) of size 1, "
              f"where a roll of one is the IDENTITY; those steps fell back to "
              f"scaled_noise. This arm is NOT purely shuffled on this rank -- raise "
              f"--gen_batch_size, or --limit to a multiple of it, before filing it.",
              flush=True)
    if torch.cuda.is_available():
        print(f"rank {rank}: peak GPU memory {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB",
              flush=True)

    if results is not None:
        if carry_rep is not None and (args.mdm_carry != "off"
                                      or args.mdm_carry_account):
            # additive: this key is ABSENT on a default run, so no existing result
            # file changes shape. NB the counts are THIS RANK's (rank 0 under
            # accelerate), i.e. a 1/world_size shard of the denoising steps, and the
            # carry applied to the generate_until tasks ONLY (carry_scope).
            results["mdm_carry"] = carry_rep
        if relay_rep is not None:
            # additive: absent on a default run, so no existing result file changes
            # shape. Rank-local counters, generate_until scope -- see carry_scope.
            results["relay"] = relay_rep
        print(json.dumps(results["results"], indent=2, default=str))
        out = args.output_path
        if out is None:
            src = args.model or args.checkpoint_path
            tag = src.rstrip("/").split("/")[-1].replace("/", "__")
            steps = "" if arch in ("gpt", "mdm") else f"_steps{args.num_steps}"
            lim = f"_limit{args.limit}" if args.limit else ""
            # encode the carry config: without it a carry run auto-derives the SAME
            # path as its baseline and silently overwrites a recorded result.
            cr = ""
            if args.mdm_carry != "off":
                cr = f"_carry{args.mdm_carry}S{args.mdm_carry_S}"
                if args.mdm_carry_S0 is not None:
                    cr += f"S0{args.mdm_carry_S0}"
                if args.mdm_carry_dropout:
                    cr += f"drop{args.mdm_carry_dropout}"
            elif args.mdm_carry_account:
                cr = "_acct"        # same scores, extra mdm_carry key in the file
            # encode the relay config for the same reason: without it a relay arm
            # auto-derives the SAME path as its baseline and overwrites a recorded
            # result. Empty string on a default run, so no existing name changes.
            if args.relay != "off":
                cr += (f"_relay{args.relay_content}g{args.relay_gain}"
                       f"{args.relay_site}")
            elif args.relay_probe:
                cr += "_relayprobe"
            out = OUT_DIR / f"{tag}{steps}{cr}_{args.num_fewshot}shot{lim}.json"
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nSaved full results to {out}")


if __name__ == "__main__":
    main()
