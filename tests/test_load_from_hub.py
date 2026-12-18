"""Load every published model straight from the Hub and assert nothing is dropped.

    python tests/test_load_from_hub.py

Downloads ~21 GB. Each model is freed before the next is loaded, so peak RAM is one model.
"""
import gc, json, sys
import torch
from huggingface_hub import hf_hub_download
from parcae_lm.compat import drop_retired_fields

ORG = "carry-looped-diffusion"
MODELS = [
    ("mdm-1.3b-mix2-packed", False),
    ("ldlm-1.3b-r8-mix2-packed", False),
    ("ldlm-1.3b-control-anneal-s1337", False),
    ("ldlm-1.3b-scmdm-concat-anneal-s1337", True),
]

ok_all = True
for name, is_scmdm in MODELS:
    repo = f"{ORG}/{name}"
    cfg = json.load(open(hf_hub_download(repo, "config.json")))
    cls_name = cfg.pop("_class_name")
    cfg.pop("rope_settings", None)
    if cls_name == "ParcaeConfig":
        from parcae_lm.models.parcae.config import ParcaeConfig as C
    else:
        from parcae_lm.models.gpt.config import GPTConfig as C
    drop_retired_fields(cfg, f"{repo}/config.json")
    config = C(**cfg)

    # These are DIFFUSION models. A config built by name instead defaults causal=True,
    # loads with zero missing keys, and silently runs as a left-to-right LM.
    assert config.causal is False, f"{name}: causal is {config.causal!r}, expected False"

    model = config.construct_model()
    sd = torch.load(hf_hub_download(repo, "pytorch_model.bin"),
                    map_location="cpu", weights_only=True)

    if is_scmdm:
        # proj_sc/fuse are not created by config.json; without attaching them first they
        # land in `unexpected` and are silently discarded, leaving the control model.
        import carry_papers as cp
        cp.SCMDMEmbedding.ADDITIVE = not any(k.endswith("wte.fuse.weight") for k in sd)
        cp.install_scmdm(model, int(config.padded_vocab_size), int(config.n_embd))

    sd.pop("freqs_cis", None)                      # recomputed by the constructor
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.endswith("freqs_cis")]
    good = not missing and not unexpected
    ok_all &= good
    print(f"  {'PASS' if good else 'FAIL'}  {name:38s} {cls_name:12s} "
          f"{len(missing)} missing / {len(unexpected)} unexpected")
    if not good:
        print(f"        missing={missing[:5]}  unexpected={unexpected[:5]}")
    del model, sd
    gc.collect()

print("\nall models loaded cleanly" if ok_all else "\nFAILURES")
sys.exit(0 if ok_all else 1)
