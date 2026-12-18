"""Backward compatibility for config.json files written before the architecture
ablations were removed.

Two ablation directions -- loop-level hyper-connections and depth attention --
were explored during this project and are NOT part of the released models. Their
modules and config fields have been deleted. Every published checkpoint has both
OFF, so the released weights are unaffected.

A config.json written by the trainer while those fields still existed records
them anyway (``hyper_connections: false``, ``hc_n_streams: 4``, ...). Feeding such
a dict straight into ``ParcaeConfig(**cfg)`` now raises

    TypeError: __init__() got an unexpected keyword argument 'hc_n_streams'

so every loader drops them first. The drop is NOT silent-and-permissive: if either
ablation was actually ENABLED in that config, the checkpoint is a model this code
can no longer build, and loading it would quietly give you a different architecture
(the ablation parameters would land in `unexpected` and be discarded). That case
raises instead.
"""

# Inert settings of the two removed ablations. Dropped from a config dict on load.
RETIRED_FIELDS = frozenset({
    "hyper_connections", "hc_n_streams", "hc_res_mode", "hc_alpha_init",
    "hc_sinkhorn_iterations", "hc_step_conditioning", "hc_res_nonneg",
    "hc_stream_bias_init", "hc_n_freq",
    "depth_attention", "da_anchor_policy", "da_max_anchors", "da_stride", "da_uniform",
})

# The two master switches. Anything else above is inert while these are False.
_RETIRED_SWITCHES = ("hyper_connections", "depth_attention")


def drop_retired_fields(config_dict: dict, source: str = "config.json") -> dict:
    """Remove retired ablation fields from `config_dict` IN PLACE; return it.

    Raises ValueError if the config has one of the ablations switched on.
    """
    enabled = [f for f in _RETIRED_SWITCHES if config_dict.get(f)]
    if enabled:
        raise ValueError(
            f"{source} has {', '.join(enabled)} enabled, but the architecture-ablation "
            "modules were removed from this codebase. That checkpoint cannot be built "
            "here; it is not one of the released models (all of which have both off)."
        )
    for field in RETIRED_FIELDS:
        config_dict.pop(field, None)
    return config_dict
