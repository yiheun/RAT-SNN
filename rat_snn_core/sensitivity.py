"""One-factor sweeps. Context-local settings leave the other experiments unchanged."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace

from . import settings as cfg


@dataclass(frozen=True)
class Hyperparameters:
    window: int = cfg.WINDOW_LENGTH
    trial: float = cfg.TRIAL_LOSS_WEIGHT
    rate: float = cfg.FIRING_RATE_WEIGHT
    rehearsal: float = cfg.SOURCE_REHEARSAL_WEIGHT


BASE = Hyperparameters()
CONDITIONS = {
    "base": BASE,
    "T1": replace(BASE, window=1),
    "T8": replace(BASE, window=8),
    "tri0": replace(BASE, trial=0.0),
    "tri1": replace(BASE, trial=1.0),
    "rate0": replace(BASE, rate=0.0),
    "rate01": replace(BASE, rate=0.01),
    "reh0": replace(BASE, rehearsal=0.0),
    "reh1": replace(BASE, rehearsal=1.0),
}
_active = ContextVar("rat_options", default=BASE)


def current():
    return _active.get()


@contextmanager
def use(name):
    token = _active.set(CONDITIONS[name])
    try:
        yield current()
    finally:
        _active.reset(token)
