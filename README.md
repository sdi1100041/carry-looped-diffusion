# Looped masked diffusion language models (LDLM)

Code to load, sample from, and evaluate the four 1.3B models released at
[`carry-looped-diffusion`](https://huggingface.co/carry-looped-diffusion) on the Hugging Face Hub.

Paper: **[Don't Restart the Loop: Carrying State in Looped Diffusion Language Models](https://arxiv.org/abs/2612.24815)**
(arXiv:2612.24815).

| model | what it is |
|---|---|
| [`mdm-1.3b-mix2-packed`](https://huggingface.co/carry-looped-diffusion/mdm-1.3b-mix2-packed) | non-looped masked diffusion LM, 24 flat layers |
| [`ldlm-1.3b-r8-mix2-packed`](https://huggingface.co/carry-looped-diffusion/ldlm-1.3b-r8-mix2-packed) | looped: 8 prelude / 8 recurrent / 8 coda, mean recurrence 8 |
| [`ldlm-1.3b-control-anneal-s1337`](https://huggingface.co/carry-looped-diffusion/ldlm-1.3b-control-anneal-s1337) | the looped model, math-annealed |
| [`ldlm-1.3b-scmdm-concat-anneal-s1337`](https://huggingface.co/carry-looped-diffusion/ldlm-1.3b-scmdm-concat-anneal-s1337) | same, plus SCMDM self-conditioning |

The first two are an iso-parameter, iso-token pair (1.335 B vs 1.340 B, 0.35 % apart, both 104 B
tokens, both step 198,363) differing only in whether the model loops. The last two branch from
the identical checkpoint and differ only in self-conditioning.

## Provenance

This builds on [**sandyresearch/parcae**](https://github.com/sandyresearch/parcae), MIT,
(c) 2026 Hayden Prairie, whose `LICENSE` is kept here unchanged.

- Base commit: **`6e4519556e5a9d444793c56aa9fd9ac2965f097b`** (2026-05-16)
- `upstream/CHANGES-vs-upstream.patch` is the exact diff of every upstream file we modified
  (643 insertions across 14 files). To see it against upstream yourself:

```bash
git clone https://github.com/sandyresearch/parcae && cd parcae
git checkout 6e4519556e5a9d444793c56aa9fd9ac2965f097b
git apply --stat /path/to/upstream/CHANGES-vs-upstream.patch
```

**Upstream Parcae cannot load these checkpoints.** It is causal-only: its `ParcaeConfig` has no
`causal` field, so `ParcaeConfig(**config.json)` raises `TypeError` on the first key. The masked
diffusion objective (`parcae_lm/objectives/diffusion.py`), the non-causal attention path, the
loop-state modules and the whole of `eval/` are added here.

## Install

```bash
pip install -e .
```

Requires Python >= 3.11 and a recent PyTorch. Built and run on aarch64 / GH200.

## Loading a model

```python
import json, torch
from parcae_lm.models.parcae.config import ParcaeConfig
from huggingface_hub import hf_hub_download

repo = "carry-looped-diffusion/ldlm-1.3b-r8-mix2-packed"
cfg = json.load(open(hf_hub_download(repo, "config.json")))
cfg.pop("_class_name"); cfg.pop("rope_settings", None)
config = ParcaeConfig(**cfg)
assert config.causal is False          # see the warning below

model = config.construct_model()
sd = torch.load(hf_hub_download(repo, "pytorch_model.bin"),
                map_location="cpu", weights_only=True)
sd.pop("freqs_cis", None)              # recomputed by the constructor
missing, unexpected = model.load_state_dict(sd, strict=False)
assert not missing and not unexpected
```

### Always build the config from the shipped `config.json`

`create_config(name)` defaults `causal=True`, while every checkpoint here is `causal=False`.
A hand-built config loads with **0 missing and 0 unexpected keys** and silently turns the model
into a left-to-right LM, in which a masked token sees only its left context. There is no error.
This invalidated a measurement on this checkpoint family once already. `eval/parcae_load.py`
exists to gate exactly this; prefer it over hand-rolling.

### The self-conditioned model needs its modules attached first

`ldlm-1.3b-scmdm-concat-anneal-s1337` carries `transformer.wte.proj_sc.weight` and
`transformer.wte.fuse.weight`, which nothing in `config.json` creates. Loaded into a stock model
with `strict=False` they land in `unexpected` and are **silently discarded**, leaving you the
control model under an SCMDM label. Attach them before loading:

```python
import carry_papers as cp
cp.SCMDMEmbedding.ADDITIVE = not any(k.endswith("wte.fuse.weight") for k in sd)
cp.install_scmdm(model, int(config.padded_vocab_size), int(config.n_embd))
```

Detect the fusion variant from the state dict, as above, never from the `SCMDM_FUSION`
environment variable: a concat checkpoint built as additive loses `fuse.weight` the same silent
way. That model's Hub repo also ships a standalone `modeling_scmdm.py` which does all of this
and loads strictly.

## Reproducing the published numbers

GSM8K-CoT, 8-shot, n=1319, 256 denoising steps, greedy, eval seed 1234.

```bash
# looped, carry off, at the trained depth S=8
accelerate launch --num_processes 4 --mixed_precision no --dynamo_backend no \
  eval/run_parcae_eval.py --checkpoint_path <ckpt> --model_name parcae-xlarge-1_3b \
  --arch ldlm --seed 1234 --tasks gsm8k_cot --num_fewshot 8 \
  --max_gen_toks 256 --mdm_gen_steps 256 --num_steps 8

# carry on: add --loopcarry on
# non-looped control: --model_name gpt-xlarge-1_3b --arch mdm, and drop --num_steps
```


`--checkpoint_path` accepts either a training checkpoint or the `pytorch_model.bin` downloaded
from the Hub — the loader takes `state["model"]` if present and the bare state dict otherwise.

Note that the harness rebuilds the config from `--model_name` plus forced overrides
(`causal=False`, `vocab_size=32769`, `use_fused_head="pytorch"`, and `prelude_norm=True` for
`ldlm`) rather than reading `config.json`. We verified that this reproduces the shipped config
exactly: for both `parcae-xlarge-1_3b` and `gpt-xlarge-1_3b` the only fields that differ are
`hf_config` (a provenance label) and `strategy` (`single` vs `ddp`, a parallelism setting).
**Every architectural field matches.** Pass the `--model_name` that belongs to the checkpoint;
mismatching them is not detected.

**A number from a looped model is meaningless without stating both `S` and the carry setting.**
Neither is baked into the checkpoint, and they are worth several points each. `--num_steps` pins
the loop count, which matters because Parcae's per-sequence sampler is stochastic even in eval
mode.

## What is here

```
parcae_lm/            model code (upstream + our masked-diffusion and loop changes)
parcae_lm/objectives/ the masked diffusion objective (new)
receval/, recpre/     upstream eval and training support
scripts/train.py      training entry point
eval/                 our sampler, loop-state carry, and evaluation harness (new)
upstream/             base commit and the diff against upstream Parcae
```

`eval/run_parcae_eval.py` holds the denoising sampler and the cross-step loop-state carry; there
is no sampler in `parcae_lm` itself, upstream or here.

### `config.json` lists a few fields the code no longer has

The published `config.json` files were written by the trainer while two architecture-ablation
directions — loop-level hyper-connections and depth attention — still existed in this codebase.
Neither is used by any released model: all four have `hyper_connections: false` and
`depth_attention: false`. The modules have been removed, so those recorded settings
(`hc_*`, `da_*`) are no longer constructor arguments.

Every loader here calls `parcae_lm.compat.drop_retired_fields()` to drop them. The drop is not
silently permissive: if a config had either ablation switched **on**, it raises instead of
quietly building a different architecture.

## What is not here

- **Weights**: on the Hub, linked above.
- **Training data**: `mix2` is 80 % FineWeb-Edu (ODC-By 1.0) / 20 % Nemotron (NVIDIA terms); the
  anneal corpus adds OpenMathInstruct-2 (**CC-BY-4.0**, attribution required). We redistribute
  none of it; the recipes are described on the model cards.
- **Our training run configs** for these four models are not in this first release.

## Citation

```bibtex
@article{angelis2026carry,
  title   = {{Don't Restart the Loop: Carrying State in Looped Diffusion Language Models}},
  author  = {Angelis, Emmanouil and H{\"o}ppe, Tobias and Pauline, Vincent and
             Nadimpalli, Kalyan Varma and Bauer, Stefan},
  journal = {arXiv preprint arXiv:2612.24815},
  year    = {2026}
}
```

## License

MIT, as upstream. See `LICENSE`.
