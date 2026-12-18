"""UNPICKLE-ONLY stub of parcae_grow/recpre/schedulers/trapezoid_1sqrt.py (added 2026-11-21).

Training checkpoints pickle the LR-scheduler object. The growing-paper-recipe AR pair
(ar-smol32{,g}-paper-370m-mix2-packed, lr_schedule "trapezoid-1sqrt") was trained from the
parcae_grow/ tree, while eval/run_parcae_eval.py imports THIS parcae/ tree, so torch.load of
those checkpoints needs the class to exist here under the same module path.

Unpickling never calls __init__ (it restores __dict__ directly), so this stub refuses
construction: the parcae/ tree's base scheduler has no `_get_cooldown_lr` hook, and a
real instance built here would silently decay linearly instead of 1-sqrt. Train with the
parcae_grow/ tree.
"""
from .constant import ConstantLRScheduler


class Trapezoid1SqrtLRScheduler(ConstantLRScheduler):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "parcae/recpre/schedulers/trapezoid_1sqrt.py is an unpickle-only stub for loading "
            "checkpoints in eval; the real 1-sqrt scheduler lives in parcae_grow/recpre/schedulers/."
        )
