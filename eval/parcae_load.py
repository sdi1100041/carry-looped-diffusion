"""ONE canonical loader for LDLM checkpoints, plus the config gate that would have caught
the 2026-10-26 `causal` bug on its first run.

THE BUG THIS EXISTS TO PREVENT. Two diagnostic scripts built their config with

    parcae_lm.create_config("parcae-xlarge-1_3b", vocab_size=32769)

which loads with **0 missing / 0 unexpected keys** and is still WRONG: `create_config`
defaults `causal=True`, while every LDLM checkpoint is `causal=False`. The model therefore
ran as a left-to-right LM. A masked token could see only its LEFT context, so CE at
t=0.05 read ~5.1 nats instead of ~1.5, the depth sweep was flat, and the realised
injection gain measured on 2026-10-26 had to be withdrawn. `load_state_dict` compares
NAMES and SHAPES; `causal` is not a parameter, so nothing complained.

RULE: never hand-build a config for an LDLM checkpoint. Call `load_ldlm()`, which
(1) uses the SAME construction as eval/run_parcae_eval.py's `arch == "ldlm"` branch, and
(2) GATES the result against the run's own model_config.json, which is the ground truth
the trainer wrote.
"""
import json, sys
from pathlib import Path
import torch

# Fields that may legitimately differ from the trainer's json, with the reason. Anything
# NOT in here that differs raises -- the point of the gate is that the allowlist is short
# and every entry is argued.
BENIGN = {
    # the trainer records the real vocab; the eval path pads to a multiple of 64 for the
    # fused head, which changes the embedding SHAPE and is checked by load_state_dict.
    "vocab_size",
    # set per-call by the carry/eval driver, not a property of the checkpoint.
    "mean_recurrence", "mean_backprop_depth", "sampling_scheme",
    # how the TRAINER was parallelised ('ddp'); eval runs single-process. Affects no math.
    "strategy",
}


def build_ldlm_config(model_name, vocab_size=32769):
    """Exactly eval/run_parcae_eval.py:2287-2290. Keep the two in sync."""
    import parcae_lm
    return parcae_lm.create_config(model_name, vocab_size=vocab_size,
                                   causal=False, use_fused_head="pytorch",
                                   prelude_norm=True)


def gate_config(cfg, ckpt_path, strict=True):
    """Compare the built config against the trainer's model_config.json. Returns the list
    of (field, built, recorded) mismatches outside BENIGN."""
    run_dir = Path(ckpt_path).parent.parent
    j = run_dir / "model_config.json"
    if not j.exists():
        msg = f"[config-gate] NO model_config.json at {j} -- cannot verify the config"
        if strict:
            raise AssertionError(msg + "; pass strict=False only if you accept an unverified config")
        print(msg, flush=True)
        return []
    rec = json.loads(j.read_text())
    bad = []
    for k, v in rec.items():
        if k in BENIGN or not hasattr(cfg, k):
            continue
        got = getattr(cfg, k)
        if isinstance(got, (bool, int, float, str, type(None))) and got != v:
            bad.append((k, got, v))
    if bad:
        lines = "\n".join(f"    {k}: built={g!r} but checkpoint recorded {w!r}" for k, g, w in bad)
        msg = (f"[config-gate] {len(bad)} field(s) disagree with {j}:\n{lines}\n"
               "    These are NOT caught by load_state_dict -- it checks names and shapes only.")
        if strict:
            raise AssertionError(msg)
        print(msg, flush=True)
    else:
        print(f"[config-gate] OK: every comparable field matches {j.name}", flush=True)
    return bad


def load_ldlm(ckpt, model_name, device, vocab_size=32769, strict_config=True):
    from receval.models.parcae import ModelingParcae
    cfg = build_ldlm_config(model_name, vocab_size)
    gate_config(cfg, ckpt, strict=strict_config)
    m = ModelingParcae(cfg)
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = st.get("model", st)
    cleaned = {}
    for k, v in sd.items():
        for pre in ("module.", "_orig_mod.", "model."):
            if k.startswith(pre):
                k = k[len(pre):]
        cleaned[k] = v
    missing, unexpected = m.load_state_dict(cleaned, strict=False)
    assert not unexpected, f"unexpected keys: {list(unexpected)[:5]}"
    print(f"[load_ldlm] {len(missing)} missing / {len(unexpected)} unexpected; "
          f"causal={cfg.causal} prelude_norm={cfg.prelude_norm}", flush=True)
    return m.to(device).eval(), cfg, missing
