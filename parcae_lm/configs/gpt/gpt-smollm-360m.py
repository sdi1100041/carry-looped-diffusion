from parcae_lm.registry import DEFAULT_HF_ORG


# The SmolLM-360M ARCHITECTURE (HuggingFaceTB/SmolLM-360M config.json), trained with
# OUR recipe and tokenizer -- not the SmolLM weights or init.
#
#   Llama-style, 32 layers, d=960, 15 query heads x 64, 5 KV heads (GQA 3:1),
#   SwiGLU FFN 2560 with SEPARATE gate/up matrices (mlp_class_name="LLaMAMLP",
#   see modules/mlp.py for why not the fused GatedMLP under Muon), RMSNorm eps 1e-5
#   (learnable), RoPE base 10000 (our default is 50000), tied embeddings, no biases,
#   NO value embeddings (use_value_embeds=False), no logit softcap.
#
# Parameters (dedup, tied head counted once), per layer 9,832,320
# (attn 2,457,600 + MLP 7,372,800 + 2 norms 1,920), wte 32,832 x 960 = 31,518,720:
#   our vocab (32768 +1 MDM mask -> padded 32832):  346,153,920
#   SmolLM's own vocab 49152:                         361,821,120 (= HF's 361.82M)
# The split MLP has exactly the fused GatedMLP's parameter count.
#
# FLOPs/token at T=2048 (6 x params excluding value-embedding lookups, tied head
# counted once, + 3 x 4*d*T attention per layer):
#   gpt-smollm-360m    2,831,898,240  (2.832e9)
#   gpt-medium24-370m  1,211,550,720  (1.21e9; its 391.2M params are 64% VE tables)
# i.e. 2.34x the compute per token of the 24-layer reference at equal tokens.
#
# n_layer=32 is the FINAL depth. A LIDAS-grown run (b=4, L0=4, k=8: 4->32) builds
# this config at depth 4 and grows to it; every depth on that ladder is even and
# every middle block starts on an even index, but with no value embeddings the VE
# parity argument is moot anyway.
#
# Initialisation is our recipe (scaled-zero + orthogonal: q/k/v and gate/up at std
# sqrt(2/(5d)), attention-out and MLP-down exactly zero), not SmolLM's std-0.02 normal.
#
# Two variants, identical except qk_norm:
#   gpt-smollm-360m      qk_norm=False  (faithful to SmolLM)
#   gpt-smollm-360m-qkn  qk_norm=True   (parameter-free RMS norm on q/k after RoPE, as in
#                                        every other config here; same parameter count)
_smollm_360m = dict(
    name="gpt-smollm-360m",
    hf_config=dict(org=DEFAULT_HF_ORG, name="gpt-smollm-360m"),
    # Context
    block_size=2048,
    vocab_size=32768,
    padding_multiple=64,
    n_embd=960,
    n_layer=32,
    num_attention_heads=15,
    num_key_value_heads=5,
    intermediate_size=2560,
    bias=False,
    tie_embeddings=True,
    rope_settings=dict(rope_base=10_000),
    use_value_embeds=False,
    # Model class
    architecture_class_name="GPT",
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
)

configs = [
    _smollm_360m,
    dict(
        _smollm_360m,
        name="gpt-smollm-360m-qkn",
        hf_config=dict(org=DEFAULT_HF_ORG, name="gpt-smollm-360m-qkn"),
        rope_settings=dict(rope_base=10_000),  # own copy: from_name() mutates this dict in place
        qk_norm=True,
    ),
]
