"""LOOPED (Parcae/LDLM) Llama/SmolLM-family models at the ~370M budget, diagonal injection."""

from parcae_lm.registry import DEFAULT_HF_ORG


# Looped twins of configs/gpt/gpt-llama-370m.py (plan record: notes/llama-370m-depths-2026-10-20.md).
# The MIDDLE THIRD of the flat model is looped: prelude/core/coda 4/4/4 (12L) and 8/8/8 (24L).
# Every layer is the flat model's layer: head_dim 64, GQA 3:1 in prelude, core AND coda, SwiGLU with
# separate gate/up (LLaMAMLP), RMSNorm 1e-5, RoPE base 10000, tied embeddings, no biases, NO value
# embeddings, no softcap, qk_norm off (user, 2026-10-20: off, and we monitor stability). The core gets
# GQA through recurrent_num_key_value_heads (None would make it MHA, the upstream behaviour).
# The loop machinery is parcae-medium-370m's (our LDLM), field for field: prelude_norm, diagonal
# injection (A_log = 0, dt_bias -> decay 0.447, B = I), readout C, like-init state, depth
# poisson-truncated-full per sequence (total ~ max(1, Poisson(8)), gradient through the last
# min(total, 4)); A_log/dt_bias/B/C go to AdamW (recpre/optim/muon_adamw.py routes them by name).
#
# Params (registry vocab 32768 | MDM vocab 32769 padded to 32832 = the trainer's "Total parameters"):
# parcae-llama12-370m: 4/4/4 x d1536, 24 q / 8 kv heads, FFN 4096 (12 x 25,168,896 per layer)
#   357,083,136 | 357,181,440 (nominal, 32769 real rows: 357,084,672); 357,181,440 = wte 50,429,952
#   + 12 layers 302,026,752 + adapter 2,362,368 (B 1536^2, A_log, dt_bias) + C 2,359,296 + ln_f, ln_prelude.
#   Core 100,675,584 params; flat gpt-llama12-370m + 4,723,200 (adapter, C, ln_prelude).
# parcae-llama24-370m: 8/8/8 x d1152, 18 q / 6 kv heads, FFN 2816 (24 x 13,273,344 per layer)
#   358,967,808 | 359,041,536 (nominal: 358,968,960); = wte 37,822,464 + 24 layers 318,560,256
#   + adapter 1,329,408 + C 1,327,104 + ln_f, ln_prelude. Core 106,186,752; flat + 2,657,664.
# FLOPs/token (fwd+bwd, bidirectional attention at T=2048, tied head over 32832 rows, injection
# matmul e @ B^T counted every iteration; one iteration = core + injection):
#   12L: fixed 1.827e9 + 0.2564e9 per no-grad / 0.7691e9 per grad iteration
#        mean      5.90e9 (8.0003 iterations per sequence, 3.94 of them with gradient)
#        executed  7.30e9 at micro 16 (the batch runs its deepest sample: 13.35 iterations, 4 with grad)
#   24L: fixed 1.962e9 + 0.2905e9 / 0.8715e9 -> mean 6.58e9, executed 8.16e9.
#   (flat gpt-llama12/24-370m: 2.568e9 / 2.817e9.) The trainer logs its own estimate, 5.565e9 / 6.349e9
#   (scripts/cost.py: nominal 8 iterations, 4 with grad, head and per-iteration injection not counted).
_llama12_370m = dict(
    name="parcae-llama12-370m",
    hf_config=dict(org=DEFAULT_HF_ORG, name="parcae-llama12-370m"),
    # Context
    block_size=2048,
    vocab_size=32768,
    padding_multiple=64,
    n_embd=1536,
    num_attention_heads=24,
    num_key_value_heads=8,
    intermediate_size=4096,
    bias=False,
    tie_embeddings=True,
    rope_settings=dict(rope_base=10_000),
    use_value_embeds=False,
    prelude_norm=True,
    # Model class
    architecture_class_name="Parcae",
    block_class_name="TransformerPreNormBlock",
    norm_class_name="RMSNorm",
    norm_eps=1e-5,
    mlp_class_name="LLaMAMLP",
    nonlin_name="SiLU",
    qk_norm=False,
    logit_softcap=None,
    # Initialization
    init_strategy="scaled-zero",
    init_orthogonal=True,
    # Recurrent settings - diagonal injection (as parcae-medium-370m)
    injection_type="diagonal",
    state_init="like-init",
    recurrent_embedding_dimension=1536,
    recurrent_intermediation_embedding_dimension=4096,
    recurrent_num_attention_heads=24,
    recurrent_num_key_value_heads=8,
    n_layers_in_recurrent_block=4,
    n_layers_in_prelude=4,
    n_layers_in_coda=4,
    mean_recurrence=8,
    sampling_scheme="poisson-truncated-full",
    mean_backprop_depth=4,
    recurrent_iteration_method="per-sequence",
)

_llama24_370m = dict(
    _llama12_370m,
    name="parcae-llama24-370m",
    hf_config=dict(org=DEFAULT_HF_ORG, name="parcae-llama24-370m"),
    rope_settings=dict(rope_base=10_000),  # own copy: from_name() mutates this dict in place
    n_embd=1152,
    num_attention_heads=18,
    num_key_value_heads=6,
    intermediate_size=2816,
    recurrent_embedding_dimension=1152,
    recurrent_intermediation_embedding_dimension=2816,
    recurrent_num_attention_heads=18,
    recurrent_num_key_value_heads=6,
    n_layers_in_recurrent_block=8,
    n_layers_in_prelude=8,
    n_layers_in_coda=8,
)

# -qkn twins: identical except qk_norm=True (parameter-free RMS norm on q/k after RoPE, as every
# Parcae/LDLM model in this project; the core block inherits it through the recurrent config). Added
# 2026-10-21 after the qk_norm-off looped runs showed attention-logit growth / entropy collapse in the
# CODA (max |q.k|/sqrt(hd) 2.7k-3.9k, head entropy ~0 by step 16-20k; flat qk-off runs stay at ~40):
# notes/llama-370m-depths-2026-10-20.md. Same parameter counts as the qk-off entries.
_llama12_370m_qkn = dict(
    _llama12_370m,
    name="parcae-llama12-370m-qkn",
    hf_config=dict(org=DEFAULT_HF_ORG, name="parcae-llama12-370m-qkn"),
    rope_settings=dict(rope_base=10_000),
    qk_norm=True,
)
_llama24_370m_qkn = dict(
    _llama24_370m,
    name="parcae-llama24-370m-qkn",
    hf_config=dict(org=DEFAULT_HF_ORG, name="parcae-llama24-370m-qkn"),
    rope_settings=dict(rope_base=10_000),
    qk_norm=True,
)

configs = [
    _llama12_370m,
    _llama24_370m,
    _llama12_370m_qkn,
    _llama24_370m_qkn,
]
