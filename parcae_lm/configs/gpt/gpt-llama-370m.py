from parcae_lm.registry import DEFAULT_HF_ORG


# Llama/SmolLM-family MDLM backbones at the ~370M budget, at other depths than the 32-layer
# gpt-smollm-360m (plan record: notes/llama-370m-depths-2026-10-20.md). Same layout as
# gpt-smollm-360m: head_dim 64, GQA 3:1, SwiGLU with SEPARATE gate/up matrices (LLaMAMLP),
# RMSNorm 1e-5, RoPE base 10000, tied embeddings, no biases, NO value embeddings, no softcap,
# qk_norm off. Width is chosen so the total stays near SmolLM-360M's 346M with our vocab.
#
# gpt-llama12-370m: 12 layers, d=1536, 24 q heads / 8 kv heads x 64, FFN 4096 (= 8/3 d)
#   352,458,240 params (wte 50,429,952 + 12 x 25,168,896 + ln_f); matmul params 302M;
#   FLOPs/token (fwd+bwd, bidirectional attention at T=2048, tied head) 2.568e9
#   = 0.91x gpt-smollm-360m (2.832e9) and 1.82x gpt-medium-370m (1.410e9).
_llama12_370m = dict(
    name="gpt-llama12-370m",
    hf_config=dict(org=DEFAULT_HF_ORG, name="gpt-llama12-370m"),
    # Context
    block_size=2048,
    vocab_size=32768,
    padding_multiple=64,
    n_embd=1536,
    n_layer=12,
    num_attention_heads=24,
    num_key_value_heads=8,
    intermediate_size=4096,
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

# gpt-llama24-370m: 24 layers, d=1152, 18 q heads / 6 kv heads x 64, FFN 2816 (2.44 d: trimmed from
#   8/3 d = 3072 so the 12/24/32-layer family is parameter-matched within 3%; user, 2026-10-20)
#   356,383,872 params (wte 37,822,464 + 24 x 13,273,344 + ln_f); matmul params 319M;
#   FLOPs/token 2.817e9 = 0.99x gpt-smollm-360m. n_layer=24 is the FINAL depth: a LIDAS-grown run
#   (b=4, L0=4, k=6) builds it at depth 4 (90,916,992 params) and adds 53,093,376 per event.
_llama24_370m = dict(
    _llama12_370m,
    name="gpt-llama24-370m",
    hf_config=dict(org=DEFAULT_HF_ORG, name="gpt-llama24-370m"),
    rope_settings=dict(rope_base=10_000),  # own copy: from_name() mutates this dict in place
    n_embd=1152,
    n_layer=24,
    num_attention_heads=18,
    num_key_value_heads=6,
    intermediate_size=2816,
)

configs = [
    _llama12_370m,
    _llama24_370m,
]
