"""Windowing strategy executors (`decsim.executors`)."""

from __future__ import annotations

from decsim.executors.base import WindowExecutor
from decsim.executors.double_window import AbsorbingDoubleWindowExecutor
from decsim.executors.nonblocking import NonBlockingSlidingExecutor
from decsim.executors.parallel import ParallelExecutor
from decsim.executors.sliding import AdaptiveSlidingExecutor, SlidingExecutor
from decsim.executors.speculative import SpeculativeExecutor

__all__ = [
    "AbsorbingDoubleWindowExecutor",
    "AdaptiveSlidingExecutor",
    "NonBlockingSlidingExecutor",
    "ParallelExecutor",
    "SlidingExecutor",
    "SpeculativeExecutor",
    "WindowExecutor",
]
