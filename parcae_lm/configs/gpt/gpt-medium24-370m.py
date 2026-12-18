from parcae_lm.registry import DEFAULT_HF_ORG


# 24-layer, parameter-matched sibling of gpt-medium-370m (12L, d=1024).
#
# The LIDAS ladder needs a final depth divisible by b=4 with 6 stages, i.e. 24
# layers, at both scales; gpt-xlarge-1_3b is already 24 layers, this is the 370M
# equivalent. Width is chosen to hold the parameter count, NOT halved:
#
#   d=512 -> 293.6M (0.76x)   d=640 -> 391.2M (1.012x)   d=768 -> 497.3M (1.29x)
#
# so d=640 with 5 heads of 128 (same head_size as every other config here).
# Measured against the real 12-layer MDM 370M (386,361,856 params with the +1
# mask row): 391,160,320 / 386,361,856 = 1.0124x.
#
# NB ~64% of that is value-embedding tables (12 x 32832 x 640 = 252.1M): the
# parameter count is dominated by embeddings, not depth, so the compute saving
# from growing tracks DEPTH (stage 1 is 4/24 of the layer FLOPs), not the 0.21x
# parameter ratio. Report FLOPs or GPU-hours, never the parameter ratio.
#
# Every field other than n_embd / n_layer / heads / intermediate_size is copied
# verbatim from gpt-medium-370m.py so the two are comparable by construction.
configs = [
    dict(
        name="gpt-medium24-370m",
        hf_config=dict(org=DEFAULT_HF_ORG, name="gpt-medium24-370m"),
        # Context
        block_size=2048,
        vocab_size=32768,
        padding_multiple=64,
        n_embd=640,
        n_layer=24,
        num_attention_heads=5,
        num_key_value_heads=5,
        intermediate_size=2560,  # 4x n_embd
        bias=False,
        tie_embeddings=True,
        # Model class
        architecture_class_name="GPT",
        block_class_name="TransformerPreNormBlock",
        norm_class_name="RMSNorm",
        norm_eps=1e-5,
        mlp_class_name="BaseMLP",
        nonlin_name="ReLU2",
        qk_norm=True,
        logit_softcap=None,
        # Initialization
        init_strategy="scaled-zero",
        init_orthogonal=True,
    ),
]
