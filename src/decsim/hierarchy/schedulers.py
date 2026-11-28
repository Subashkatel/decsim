"""Scheduler policies for shared multi-patch / multi-tier decoder pools.

Implements 9 literature-grounded policies conforming to the Scheduler Protocol:
- FifoScheduler: strict FCFS
- NonPreemptiveEDF: Earliest Deadline First (VQD)
- LongestUndecoded: MLS (SWIPER, arXiv:2412.05115)
- RoundRobin: RR across streams (SWIPER)
- MostCritical: MFD prioritizing critical / multi-patch jobs (SWIPER)
- TriageDualMode: Triage dual-mode latency/throughput scheduler (2605.04459)
- WorkStealingScheduler: ZygOS (SOSP '17) per-worker queues + work stealing
- PreemptiveScheduler: Shinjuku (NSDI '19) time-sliced preemption for tail SLO
- ShallowSpeculationsFirst: Speculative QEC shallowest speculation depth first
"""

from __future__ import annotations

import collections
from typing import Any

import numpy as np

from decsim.core.engine import us_to_ticks
from decsim.core.interfaces import QueueJob


class FifoScheduler:
    """First-In First-Out dispatch."""

    name: str = "fifo"

    def pop_next(self, queue: list[QueueJob], now: int) -> QueueJob:
        """Pop the oldest job in queue order."""
        del now
        return queue.pop(0)


class NonPreemptiveEDF:
    """Earliest Deadline First (VQD); jobs without deadlines fall back to FIFO."""

    name: str = "edf"

    def pop_next(self, queue: list[QueueJob], now: int) -> QueueJob:
        """Pop the job with minimum `deadline_ticks`."""
        del now
        inf = 1 << 62
        best_idx = min(
            range(len(queue)),
            key=lambda i: (
                queue[i].deadline_ticks if queue[i].deadline_ticks is not None else inf,
                queue[i].arrival_ticks,
                queue[i].job_id,
            ),
        )
        return queue.pop(best_idx)


class LongestUndecoded:
    """Lightweight arrival-order proxy heuristic for SWIPER MLS.

    Selects the earliest `arrival_ticks` job. For full per-stream undecoded-round
    lag tracking (Maurya et al., arXiv:2406.17995), plug in a custom `Scheduler`
    using `pop_next_with_context(...)` / `QueueJob.metadata`.
    """

    name: str = "mls"

    def pop_next(self, queue: list[QueueJob], now: int) -> QueueJob:
        """Pop the job belonging to the most-lagging stream (earliest arrival)."""
        del now
        best_idx = min(
            range(len(queue)),
            key=lambda i: (queue[i].arrival_ticks, queue[i].job_id),
        )
        return queue.pop(best_idx)


class RoundRobin:
    """SWIPER Round-Robin across active `stream_id`s."""

    name: str = "rr"

    def __init__(self) -> None:
        self._stream_order: collections.deque[Any] = collections.deque()

    def reset_for_shot(self) -> None:
        """Clear per-shot stream rotation order."""
        self._stream_order.clear()

    def reset_stats(self) -> None:
        """Clear stream rotation order for idempotent runs."""
        self._stream_order.clear()

    def pop_next(self, queue: list[QueueJob], now: int) -> QueueJob:
        """Pop the oldest job from the next stream in round-robin order."""
        del now
        present = {j.stream_id for j in queue}
        for j in queue:
            if j.stream_id not in self._stream_order:
                self._stream_order.append(j.stream_id)
        # Prune absent streams
        self._stream_order = collections.deque(s for s in self._stream_order if s in present)
        target_stream = self._stream_order.popleft()
        self._stream_order.append(target_stream)
        for i, job in enumerate(queue):
            if job.stream_id == target_stream:
                return queue.pop(i)
        return queue.pop(0)


class MostCritical:
    """SWIPER MFD (Most-Critical / Final-Dependency first).

    Prioritizes `is_critical` jobs (e.g. non-Clifford T-gate dependencies), then
    `is_multi_patch` surgery windows, then earliest deadline / arrival.
    """

    name: str = "mfd"

    def pop_next(self, queue: list[QueueJob], now: int) -> QueueJob:
        """Pop the highest-criticality job."""
        del now
        inf = 1 << 62
        best_idx = min(
            range(len(queue)),
            key=lambda i: (
                0 if queue[i].is_critical else 1,
                0 if queue[i].is_multi_patch else 1,
                -queue[i].priority,
                queue[i].deadline_ticks if queue[i].deadline_ticks is not None else inf,
                queue[i].arrival_ticks,
            ),
        )
        return queue.pop(best_idx)


class TriageDualMode:
    """Lightweight queue-depth dual-mode baseline heuristic inspired by Triage (2605.04459).

    Switches between critical/EDF ordering (`len(queue) < congestion_threshold`)
    and shortest-expected-work ordering under queue buildup. For full constraint-
    graph mutual exclusion, causal-cone coloring, and non-work-conserving backfill
    (Chen et al., arXiv:2605.04459), plug in a custom `Scheduler` using
    `pop_next_with_context(...)` and `on_job_complete(...)`.
    """

    name: str = "triage_dual_mode"

    def __init__(self, *, congestion_threshold: int = 8) -> None:
        if congestion_threshold <= 0:
            raise ValueError("congestion_threshold must be > 0")
        self.congestion_threshold = congestion_threshold
        self.latency_mode_dispatches: int = 0
        self.throughput_mode_dispatches: int = 0

    def reset_stats(self) -> None:
        """Reset mode-dispatch counters for idempotent runs."""
        self.latency_mode_dispatches = 0
        self.throughput_mode_dispatches = 0

    def pop_next(self, queue: list[QueueJob], now: int) -> QueueJob:
        """Select next job using latency mode or congested throughput mode."""
        del now
        inf = 1 << 62
        if len(queue) < self.congestion_threshold:
            self.latency_mode_dispatches += 1
            best_idx = min(
                range(len(queue)),
                key=lambda i: (
                    0 if queue[i].is_critical else 1,
                    queue[i].deadline_ticks if queue[i].deadline_ticks is not None else inf,
                    queue[i].arrival_ticks,
                ),
            )
            return queue.pop(best_idx)

        self.throughput_mode_dispatches += 1
        best_idx = min(
            range(len(queue)),
            key=lambda i: (
                0 if queue[i].is_auxiliary else 1,
                queue[i].service_ticks
                if queue[i].service_ticks is not None
                else queue[i].defect_weight,
                queue[i].arrival_ticks,
            ),
        )
        return queue.pop(best_idx)


class WorkStealingScheduler:
    """ZygOS (SOSP '17) randomized work-stealing across per-worker queues.

    Maintains per-worker FIFO deques; idle workers steal from the head of the
    busiest peer's queue (or random non-empty peer) to eliminate head-of-line
    blocking and achieve near-centralized-FCFS tail latency without lock
    contention. Also satisfies the single-queue `Scheduler` protocol.
    """

    name: str = "zygos_work_stealing"

    def __init__(self, *, num_workers: int = 4, seed: int = 0) -> None:
        if num_workers <= 0:
            raise ValueError("num_workers must be > 0")
        self.num_workers = num_workers
        self._queues: list[collections.deque[QueueJob]] = [
            collections.deque() for _ in range(num_workers)
        ]
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self.steals: int = 0
        self.local_pops: int = 0

    def reset_for_shot(self) -> None:
        """Clear per-shot worker queues between independent shots."""
        for q in self._queues:
            q.clear()

    def reset_stats(self) -> None:
        """Reset worker queues, steal counters, and RNG for idempotent runs."""
        self.reset_for_shot()
        self._rng = np.random.default_rng(self._seed)
        self.steals = 0
        self.local_pops = 0

    def enqueue_for_worker(self, worker_id: int, job: QueueJob) -> None:
        """Push `job` onto `worker_id`'s local queue."""
        self._queues[worker_id % self.num_workers].append(job)

    def pop_for_worker(self, worker_id: int) -> QueueJob | None:
        """Pop locally if non-empty, else steal from the busiest non-empty peer."""
        idx = worker_id % self.num_workers
        if self._queues[idx]:
            self.local_pops += 1
            return self._queues[idx].popleft()
        victims = [i for i in range(self.num_workers) if i != idx and self._queues[i]]
        if not victims:
            return None
        # Steal from busiest victim (breaking ties deterministically via RNG)
        max_len = max(len(self._queues[v]) for v in victims)
        busiest = [v for v in victims if len(self._queues[v]) == max_len]
        victim = int(self._rng.choice(busiest))
        self.steals += 1
        return self._queues[victim].popleft()

    def pop_next(self, queue: list[QueueJob], now: int) -> QueueJob:
        """Single-queue Scheduler protocol fallback (FIFO)."""
        del now
        return queue.pop(0)


class PreemptiveScheduler:
    """Shinjuku (NSDI '19) centralized preemptive time-sliced scheduler.

    Slices heavy-tail decode jobs into `quantum_ticks` quanta with
    `preempt_overhead_ticks` context-switch cost so short jobs never wait
    behind long tail decodes. Tracks remaining service time per `job_id`.
    """

    name: str = "shinjuku_preemptive"

    def __init__(
        self,
        *,
        quantum_ticks: int | None = None,
        preempt_overhead_ticks: int = 5_000,
    ) -> None:
        self.quantum_ticks = quantum_ticks if quantum_ticks is not None else us_to_ticks(5.0)
        if self.quantum_ticks <= 0:
            raise ValueError("quantum_ticks must be > 0")
        if preempt_overhead_ticks < 0:
            raise ValueError("preempt_overhead_ticks must be >= 0")
        self.preempt_overhead_ticks = preempt_overhead_ticks
        self.preemptions: int = 0

    def reset_stats(self) -> None:
        """Reset preemption counter for idempotent runs."""
        self.preemptions = 0

    def next_quantum_ticks(self, remaining_ticks: int, job: QueueJob | None = None) -> int:
        """Return the time slice for `job` without charging preemption overhead yet."""
        del job
        return min(remaining_ticks, self.quantum_ticks)

    def on_preempt(self, job: QueueJob | None = None) -> int:
        """Record an actual preemption when waiters exist and return yield overhead ticks."""
        del job
        self.preemptions += 1
        return self.preempt_overhead_ticks

    def slice_service(self, remaining_ticks: int) -> tuple[int, int, bool]:
        """Compute `(run_ticks, left_ticks, preempted)` for one time slice."""
        if remaining_ticks <= self.quantum_ticks:
            return remaining_ticks, 0, False
        self.preemptions += 1
        return (
            self.quantum_ticks + self.preempt_overhead_ticks,
            remaining_ticks - self.quantum_ticks,
            True,
        )

    def pop_next(self, queue: list[QueueJob], now: int) -> QueueJob:
        """FIFO round-robin queue pop for Shinjuku time-slicing."""
        del now
        return queue.pop(0)


class ShallowSpeculationsFirst:
    """Speculative QEC scheduler: dispatch lowest `speculation_depth` first."""

    name: str = "shallow_speculations_first"

    def pop_next(self, queue: list[QueueJob], now: int) -> QueueJob:
        """Pop the job with smallest `speculation_depth`, then `is_critical`, then FIFO."""
        del now
        best_idx = min(
            range(len(queue)),
            key=lambda i: (
                queue[i].speculation_depth,
                0 if queue[i].is_critical else 1,
                queue[i].arrival_ticks,
                queue[i].job_id,
            ),
        )
        return queue.pop(best_idx)
