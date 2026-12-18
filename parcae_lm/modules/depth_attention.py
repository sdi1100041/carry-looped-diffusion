"""
Anchor bookkeeping for depth attention (arXiv:2606.05014) inside Parcae's loop.

The mixing itself is ``parcae_lm.modules.mixer.depth_mix_values`` and adds no
parameters. This module only decides *which* depths become anchors, which in a
looped model is the entire design question: Parcae's depth axis is
(loop iteration x core layer), its length is Poisson-sampled at train time and
chosen freely at eval time, and neither source paper faces that.

The carrier is passed down through the existing ``**kwargs`` path
(``core_block_forward`` -> block -> ``CausalSelfAttention``) and is mutated only
from ``iterate_forward``, which is ``@torch._dynamo.disable``d.
"""

from typing import List, Optional, Tuple

from torch import Tensor


class DepthAnchorState:
    """
    policy:
      'once'     -- capture during loop iteration 0 only; the set is then frozen
                    for every later iteration and every test-time recurrence
                    count. The anchor count is independent of r, which (a) keeps
                    torch.compile to a single graph shape even though r is
                    Poisson-sampled per sequence, and (b) means depth
                    extrapolation past the trained r cannot drift. This is also
                    what Nanbeige requires when depth attention meets its looped
                    execution order (`depth_attention_static_anchor_once`).
      'per_loop' -- one anchor per loop iteration (captured at the last core
                    layer), capped at `max_anchors`. This is the variant
                    Depth-Attention itself used for its looped experiment
                    ("the value states it produced at earlier loop steps serve
                    as additional depth sources"). Anchor count grows with r.
      'within'   -- NOT IMPLEMENTED, see __init__.

    Note on gradients: with `mean_backprop_depth=4` and Poisson-truncated
    sampling, iteration 0 nearly always falls in the no-grad warmup phase, so
    under 'once' the anchors are a detached memory -- no gradient flows into the
    anchor-producing computation. That is cheap and matches eval (where every
    iteration is no-grad), but it is a real train/eval asymmetry and it is the
    reason 'per_loop' is worth running as well: its later anchors are produced
    inside the backprop window.

    Implementation note: neither supported policy needs a per-iteration hook.
    'once' fills its anchor slots during the first pass and the cap then stops
    all further capture by itself; 'per_loop' is bounded by `max_anchors`. So
    `maybe_capture` is a pure function of (layer position, current count) and no
    Python state is mutated at an iteration boundary -- which matters because
    `core_block_forward` and everything below it are inside the torch.compile
    region, where mutating interpreter state forces graph breaks or recompiles
    (the loop already generates one graph per distinct sampled r against
    `cache_size_limit = 64`).
    """

    __slots__ = ("policy", "max_anchors", "stride", "uniform", "n_core_layers", "anchors", "capture_limit")

    def __init__(
        self,
        policy: str = "once",
        max_anchors: int = 8,
        stride: int = 0,
        uniform: bool = False,
        n_core_layers: int = 1,
    ) -> None:
        if policy == "within":
            raise NotImplementedError(
                "da_anchor_policy='within' needs a per-iteration reset, which would mutate "
                "Python state inside the compiled region. Not implemented; use 'once' or 'per_loop'."
            )
        assert policy in ("once", "per_loop"), policy
        self.policy = policy
        self.stride = max(1, stride)
        self.uniform = uniform
        self.n_core_layers = max(1, n_core_layers)
        self.anchors: List[Tuple[Tensor, Tensor]] = []
        if policy == "once":
            # exactly the capture sites of ONE iteration -> r-independent count
            self.capture_limit = len(range(0, self.n_core_layers, self.stride))
        else:
            self.capture_limit = max_anchors
        self.max_anchors = max_anchors

    def maybe_capture(self, layer_id: int, k: Tensor, v: Tensor) -> None:
        """
        Called from CausalSelfAttention *after* the mix, so `v` is the mixed
        value -- anchors are recursive, matching the reference implementation.
        `layer_id` is the global layer index; core layers are contiguous, so the
        position within the core block is `layer_id % n_core_layers`.
        """
        if len(self.anchors) >= self.capture_limit:
            return
        pos = layer_id % self.n_core_layers
        if self.policy == "per_loop":
            if pos != self.n_core_layers - 1:  # one anchor per iteration, at its last layer
                return
        elif self.stride > 1 and (pos % self.stride) != 0:
            return
        self.anchors.append((k, v))

    def reset(self) -> None:
        self.anchors = []


def make_depth_state(config, n_core_layers: int) -> Optional["DepthAnchorState"]:
    """Build the carrier from a ParcaeConfig, or None when the ablation is off."""
    if not getattr(config, "depth_attention", False):
        return None
    return DepthAnchorState(
        policy=config.da_anchor_policy,
        max_anchors=config.da_max_anchors,
        stride=config.da_stride,
        uniform=config.da_uniform,
        n_core_layers=n_core_layers,
    )
