"""Link and interconnect channel models with serialization, credits, BER, and replication.

Implements:
- Channel: bandwidth serialization, propagation latency, jitter, warmup, thermal pJ/bit.
- CreditChannel: credit-based backpressure flow control over a Channel.
- ReliableChannel: Linux Soft-RoCE (`rxe_comp.c` / `rxe_resp.c`) go-back-N
  retransmission over a lossy BER channel with ACK/NAK, retry_count=7, timeout.
- PacketReplication: NVQLink (`arXiv:2510.25213`) k-copy packet replication
  delivering on the first uncorrupted copy.
- MultiHopLink: sequential chain of LinkModel hops.
"""

from __future__ import annotations

import collections
import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from decsim.core.engine import TICKS_PER_SEC, Engine, ns_to_ticks, us_to_ticks
from decsim.core.interfaces import EvidenceTag, LinkModel, ThermalDomain, TransferItem


@dataclasses.dataclass
class LinkStats:
    """Counters and latency totals collected by any link or fabric."""

    packets_sent: int = 0
    packets_delivered: int = 0
    packets_dropped: int = 0
    retransmissions: int = 0
    credit_stalls: int = 0
    total_bits: int = 0
    total_latency_ticks: int = 0
    total_energy_pj: float = 0.0
    max_latency_ticks: int = 0


class Channel:
    """Point-to-point serial link with bandwidth, propagation, jitter, and thermal pJ/bit."""

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        bandwidth_bps: float = 10e9,
        latency_ticks: int = 0,
        jitter_std_ticks: int = 0,
        warmup_ticks: int = 0,
        bit_error_rate: float = 0.0,
        energy_pj_per_bit: float = 0.0,
        thermal_domain: ThermalDomain | None = None,
        evidence: EvidenceTag = EvidenceTag.ANALYTICAL,
        seed: int = 0,
        name: str = "channel",
    ) -> None:
        if bandwidth_bps <= 0:
            raise ValueError(f"bandwidth_bps must be > 0, got {bandwidth_bps!r}")
        if latency_ticks < 0:
            raise ValueError(f"latency_ticks must be >= 0, got {latency_ticks!r}")
        if not (0.0 <= bit_error_rate <= 1.0):
            raise ValueError(f"bit_error_rate must be in [0, 1], got {bit_error_rate!r}")
        self.engine = engine
        self.bandwidth_bps = bandwidth_bps
        self.latency_ticks = latency_ticks
        self.jitter_std_ticks = jitter_std_ticks
        self.warmup_ticks = warmup_ticks
        self.bit_error_rate = bit_error_rate
        self.energy_pj_per_bit = energy_pj_per_bit
        self.thermal_domain = thermal_domain or ThermalDomain()
        self.evidence = evidence
        self.name = name
        self._seed = seed
        self._rng = np.random.default_rng(seed)

        self._tx_free_at: int = 0
        self._warmed_up: bool = warmup_ticks == 0
        self.stats = LinkStats()

    def attach_engine(self, engine: Engine) -> None:
        """Bind this channel to a discrete-event Engine and reset wire clock."""
        self.engine = engine
        self._tx_free_at = 0

    def reset_for_shot(self) -> None:
        """Reset per-shot serialization clock and warmup state between shots."""
        self._tx_free_at = 0
        self._warmed_up = self.warmup_ticks == 0

    def reset_stats(self) -> None:
        """Reset cumulative stats, RNG, and wire state for idempotent runs."""
        self.reset_for_shot()
        self._rng = np.random.default_rng(self._seed)
        self.stats = LinkStats()

    def serialization_ticks(self, total_bits: int) -> int:
        """Exact serialization time for `total_bits` at `bandwidth_bps`."""
        if total_bits <= 0:
            return 0
        return max(1, int(round((total_bits / self.bandwidth_bps) * TICKS_PER_SEC)))

    def _sample_jitter(self) -> int:
        if self.jitter_std_ticks <= 0:
            return 0
        j = int(round(float(self._rng.normal(0.0, self.jitter_std_ticks))))
        return max(-self.latency_ticks, j)

    def _is_corrupted(self, total_bits: int) -> bool:
        if self.bit_error_rate <= 0.0 or total_bits <= 0:
            return False
        # Exact packet error rate: 1 - (1 - ber)^bits via expm1 for stability
        p_err = -math.expm1(total_bits * math.log1p(-self.bit_error_rate))
        return float(self._rng.random()) < p_err

    def send(
        self,
        item: TransferItem,
        now: int,
        on_delivered: Callable[[TransferItem, int, bool], None],
    ) -> None:
        """Serialize and transmit `item`; invoke `on_delivered(item, tick, dropped)`."""
        bits = item.total_bits
        ser = self.serialization_ticks(bits)
        start = max(now, self._tx_free_at)
        if not self._warmed_up:
            start += self.warmup_ticks
            self._warmed_up = True
        tx_done = start + ser
        self._tx_free_at = tx_done
        prop = max(0, self.latency_ticks + self._sample_jitter())
        arrive = tx_done + prop
        dropped = self._is_corrupted(bits)

        self.stats.packets_sent += 1
        self.stats.total_bits += bits
        self.stats.total_energy_pj += bits * self.energy_pj_per_bit
        lat = arrive - now
        if dropped:
            self.stats.packets_dropped += 1
        else:
            self.stats.packets_delivered += 1
            self.stats.total_latency_ticks += lat
            if lat > self.stats.max_latency_ticks:
                self.stats.max_latency_ticks = lat

        if self.engine is not None:
            self.engine.schedule_at(
                arrive,
                lambda: on_delivered(item, arrive, dropped),
                label=f"{self.name}:rx:{item.item_id}",
            )
        else:
            on_delivered(item, arrive, dropped)

    def energy_pj_by_stage(self) -> tuple[dict[str, float], dict[str, float]]:
        """Return `(stage_energy_pj, stage_budgets_mw)` accumulated on this channel."""
        stage = self.thermal_domain.stage if self.thermal_domain is not None else "300K"
        energy: dict[str, float] = {}
        if self.stats.total_energy_pj > 0.0:
            energy[stage] = self.stats.total_energy_pj
        budgets: dict[str, float] = {}
        if self.thermal_domain is not None and self.thermal_domain.budget_mw is not None:
            budgets[stage] = self.thermal_domain.budget_mw
        return energy, budgets


class CreditChannel:
    """Credit-based backpressure channel wrapping an underlying Channel."""

    def __init__(
        self,
        channel: Channel,
        *,
        credits: int = 8,
    ) -> None:
        if credits <= 0:
            raise ValueError(f"credits must be > 0, got {credits!r}")
        self.channel = channel
        self.max_credits = credits
        self.available_credits = credits
        self._pending: collections.deque[
            tuple[TransferItem, Callable[[TransferItem, int, bool], None]]
        ] = collections.deque()

    @property
    def stats(self) -> LinkStats:
        """Return underlying channel statistics."""
        return self.channel.stats

    def attach_engine(self, engine: Engine) -> None:
        """Bind the underlying channel to `engine` and reset shot credit state."""
        self.channel.attach_engine(engine)

    def reset_for_shot(self) -> None:
        """Reset per-shot credits and pending queue between shots."""
        self.available_credits = self.max_credits
        self._pending.clear()
        self.channel.reset_for_shot()

    def reset_stats(self) -> None:
        """Reset cumulative credit/link stats and queues for idempotent runs."""
        self.available_credits = self.max_credits
        self._pending.clear()
        self.channel.reset_stats()

    def send(
        self,
        item: TransferItem,
        now: int,
        on_delivered: Callable[[TransferItem, int, bool], None],
    ) -> None:
        """Transmit immediately if credits > 0, else queue until `release_credit`."""
        if self.available_credits > 0:
            self.available_credits -= 1
            self.channel.send(item, now, on_delivered)
        else:
            self.channel.stats.credit_stalls += 1
            self._pending.append((item, on_delivered))

    def release_credit(self, now: int, count: int = 1) -> None:
        """Return `count` credits from receiver and drain queued packets."""
        for _ in range(count):
            if self._pending:
                item, cb = self._pending.popleft()
                self.channel.send(item, now, cb)
            elif self.available_credits < self.max_credits:
                self.available_credits += 1

    def energy_pj_by_stage(self) -> tuple[dict[str, float], dict[str, float]]:
        """Delegate thermal-stage energy accounting to the underlying channel."""
        return self.channel.energy_pj_by_stage()


class ReliableChannel:
    """Linux Soft-RoCE (`rxe_comp.c`/`rxe_resp.c`) go-back-N reliable channel.

    Models RDMA RC transport over a lossy BER physical channel:
    - Sender maintains a sliding send window up to `window_size` in-flight packets.
    - Receiver enforces strict PSN ordering: an out-of-order arrival triggers an
      immediate NAK (go-back-N from `expected_psn`), and corrupted packets cause
      either a subsequent out-of-order NAK or a sender retransmit timeout.
    - Retransmits up to `retry_count` (Soft-RoCE default 7) before declaring
      unrecoverable drop.
    """

    def __init__(
        self,
        *,
        engine: Engine | None = None,
        bandwidth_bps: float = 100e9,
        latency_ticks: int | None = None,
        ack_latency_ticks: int | None = None,
        retransmit_timeout_ticks: int | None = None,
        bit_error_rate: float = 0.0,
        retry_count: int = 7,
        window_size: int = 32,
        energy_pj_per_bit: float = 0.0,
        thermal_domain: ThermalDomain | None = None,
        evidence: EvidenceTag = EvidenceTag.ANALYTICAL,
        seed: int = 0,
        name: str = "soft_roce",
    ) -> None:
        if retry_count < 0:
            raise ValueError(f"retry_count must be >= 0, got {retry_count!r}")
        self.engine = engine
        self.latency_ticks = latency_ticks if latency_ticks is not None else ns_to_ticks(500.0)
        self.ack_latency_ticks = (
            ack_latency_ticks if ack_latency_ticks is not None else self.latency_ticks
        )
        self.retransmit_timeout_ticks = (
            retransmit_timeout_ticks
            if retransmit_timeout_ticks is not None
            else max(us_to_ticks(4.0), 4 * (self.latency_ticks + self.ack_latency_ticks))
        )
        self.retry_count = retry_count
        self.window_size = window_size
        self.thermal_domain = thermal_domain
        self.evidence = evidence
        self.name = name

        self._phy = Channel(
            engine=engine,
            bandwidth_bps=bandwidth_bps,
            latency_ticks=self.latency_ticks,
            bit_error_rate=bit_error_rate,
            energy_pj_per_bit=energy_pj_per_bit,
            thermal_domain=thermal_domain,
            seed=seed,
            name=f"{name}_phy",
        )
        self.stats = LinkStats()
        self.nak_count: int = 0
        self.window_stalls: int = 0
        self._next_psn: int = 0
        self._expected_rx_psn: int = 0
        self._acked_psn: int = -1
        # psn -> [item, origin_time, retries_left, on_delivered, last_epoch_sent]
        self._in_flight: dict[int, list] = {}
        self._send_queue: collections.deque[
            tuple[int, TransferItem, int, Callable[[TransferItem, int, bool], None]]
        ] = collections.deque()
        self._rtx_epoch: int = 0
        self._reset_gen: int = 0
        self._gbn_guard_until: int = -1

    def attach_engine(self, engine: Engine) -> None:
        """Bind both reliable transport and physical channel to `engine`."""
        self.engine = engine
        self._phy.attach_engine(engine)
        self._phy._tx_free_at = 0

    def reset_for_shot(self) -> None:
        """Reset per-shot PSN / in-flight state while keeping cumulative stats."""
        self._phy.reset_for_shot()
        self._next_psn = 0
        self._expected_rx_psn = 0
        self._acked_psn = -1
        self._in_flight.clear()
        self._send_queue.clear()
        self._rtx_epoch = 0
        self._reset_gen += 1
        self._gbn_guard_until = -1

    def energy_pj_by_stage(self) -> tuple[dict[str, float], dict[str, float]]:
        """Return thermal-stage wire energy accumulated on this reliable channel."""
        stage = self.thermal_domain.stage if self.thermal_domain is not None else "300K"
        energy: dict[str, float] = {}
        if self.stats.total_energy_pj > 0.0:
            energy[stage] = self.stats.total_energy_pj
        budgets: dict[str, float] = {}
        if self.thermal_domain is not None and self.thermal_domain.budget_mw is not None:
            budgets[stage] = self.thermal_domain.budget_mw
        return energy, budgets

    def reset_stats(self) -> None:
        """Reset cumulative stats, RNG, and transport state for idempotent runs."""
        self.reset_for_shot()
        self._phy.reset_stats()
        self.stats = LinkStats()
        self.nak_count = 0
        self.window_stalls = 0

    def send(
        self,
        item: TransferItem,
        now: int,
        on_delivered: Callable[[TransferItem, int, bool], None],
    ) -> None:
        """Transmit `item` with Soft-RoCE sliding window and Go-Back-N retries."""
        psn = self._next_psn
        self._next_psn += 1
        self.stats.packets_sent += 1

        if self.engine is None:
            # Synchronous fallback when no discrete-event Engine is attached
            self._sync_transmit(item, psn, now, on_delivered)
            return

        if self._send_queue or len(self._in_flight) >= self.window_size:
            self.window_stalls += 1
            self._send_queue.append((psn, item, now, on_delivered))
            return

        self._launch_psn(psn, item, now, now, on_delivered)

    def _sync_transmit(
        self,
        item: TransferItem,
        psn: int,
        now: int,
        on_delivered: Callable[[TransferItem, int, bool], None],
    ) -> None:
        t = now
        for attempt in range(self.retry_count + 1):
            box: dict[str, Any] = {"arrive": t, "corrupted": False}

            def _cb(_it: TransferItem, arr: int, corr: bool, _b: dict[str, Any] = box) -> None:
                _b["arrive"] = arr
                _b["corrupted"] = corr

            self._phy.send(item, t, _cb)
            self.stats.total_bits += item.total_bits
            self.stats.total_energy_pj += item.total_bits * self._phy.energy_pj_per_bit
            arrive = int(box["arrive"])
            if not box["corrupted"]:
                self._expected_rx_psn = max(self._expected_rx_psn, psn + 1)
                self._acked_psn = max(self._acked_psn, psn)
                self.stats.packets_delivered += 1
                lat = arrive - now
                self.stats.total_latency_ticks += lat
                if lat > self.stats.max_latency_ticks:
                    self.stats.max_latency_ticks = lat
                on_delivered(item, arrive, False)
                return
            if attempt < self.retry_count:
                self.stats.retransmissions += 1
                t = max(t + self.retransmit_timeout_ticks, arrive + self.ack_latency_ticks)
            else:
                self.stats.packets_dropped += 1
                on_delivered(item, arrive, True)

    def _launch_psn(
        self,
        psn: int,
        item: TransferItem,
        send_time: int,
        origin_time: int,
        on_delivered: Callable[[TransferItem, int, bool], None],
    ) -> None:
        self._in_flight[psn] = [item, origin_time, self.retry_count, on_delivered, self._rtx_epoch]
        self._send_wire_copy(psn, send_time, self._rtx_epoch)
        self._schedule_timeout(psn, send_time, self._rtx_epoch)

    def _schedule_timeout(self, psn: int, send_time: int, epoch: int) -> None:
        assert self.engine is not None
        to_tick = send_time + self.retransmit_timeout_ticks

        def _on_timeout() -> None:
            entry = self._in_flight.get(psn)
            if entry is None or entry[4] != epoch:
                return
            # Only trigger Go-Back-N if this PSN is still the oldest unacked head
            if psn == min(self._in_flight):
                self._trigger_go_back_n(psn, to_tick, from_nak=False)

        self.engine.schedule_at(to_tick, _on_timeout, label=f"{self.name}:to:{psn}")

    def _send_wire_copy(self, psn: int, send_time: int, epoch: int) -> None:
        entry = self._in_flight.get(psn)
        if entry is None:
            return
        item: TransferItem = entry[0]
        origin_time: int = entry[1]
        on_delivered: Callable[[TransferItem, int, bool], None] = entry[3]
        gen = self._reset_gen

        def _on_phy_rx(_it: TransferItem, arrive_tick: int, corrupted: bool) -> None:
            if gen != self._reset_gen:
                return
            self.stats.total_bits += item.total_bits
            self.stats.total_energy_pj += item.total_bits * self._phy.energy_pj_per_bit
            cur = self._in_flight.get(psn)
            if psn < self._expected_rx_psn or cur is None or cur[4] != epoch:
                return  # Duplicate or superseded wire copy from prior epoch
            if self.retry_count == 0:
                # Zero-retry mode: deliver/drop each PSN independently without Go-Back-N stalls
                self._in_flight.pop(psn, None)
                self._expected_rx_psn = max(self._expected_rx_psn, psn + 1)
                if corrupted:
                    self.stats.packets_dropped += 1
                    on_delivered(item, arrive_tick, True)
                else:
                    self._acked_psn = max(self._acked_psn, psn)
                    self.stats.packets_delivered += 1
                    lat = arrive_tick - origin_time
                    self.stats.total_latency_ticks += lat
                    if lat > self.stats.max_latency_ticks:
                        self.stats.max_latency_ticks = lat
                    on_delivered(item, arrive_tick, False)
                ack_t = arrive_tick + self.ack_latency_ticks
                assert self.engine is not None

                def _ack_drain(t: int = ack_t) -> None:
                    self._drain_send_queue(t)

                self.engine.schedule_at(
                    ack_t,
                    _ack_drain,
                    label=f"{self.name}:ack:{psn}",
                )
                return
            if corrupted:
                return  # Wait for out-of-order NAK or retransmit timeout

            if psn == self._expected_rx_psn:
                # Strict in-order delivery -> advance window & send ACK
                self._expected_rx_psn += 1
                self._acked_psn = max(self._acked_psn, psn)
                self._in_flight.pop(psn, None)
                self.stats.packets_delivered += 1
                lat = arrive_tick - origin_time
                self.stats.total_latency_ticks += lat
                if lat > self.stats.max_latency_ticks:
                    self.stats.max_latency_ticks = lat
                on_delivered(item, arrive_tick, False)
                ack_t = arrive_tick + self.ack_latency_ticks
                assert self.engine is not None

                def _ack_in_order(t: int = ack_t) -> None:
                    self._drain_send_queue(t)

                self.engine.schedule_at(
                    ack_t,
                    _ack_in_order,
                    label=f"{self.name}:ack:{psn}",
                )
                # RFC 6298 / Soft-RoCE: re-arm head retransmit timer for new oldest unacked PSN
                if self._in_flight:
                    new_head = min(self._in_flight)
                    self._schedule_timeout(new_head, arrive_tick, int(self._in_flight[new_head][4]))
                return

            # Out-of-order arrival (psn > expected_rx_psn): Soft-RoCE receiver
            # discards out-of-order packet and emits immediate NAK for expected PSN!
            self.nak_count += 1
            nak_psn = self._expected_rx_psn
            nak_arrive = arrive_tick + self.ack_latency_ticks
            assert self.engine is not None

            def _fire_nak(p: int = nak_psn, t: int = nak_arrive) -> None:
                self._trigger_go_back_n(p, t, from_nak=True)

            self.engine.schedule_at(
                nak_arrive,
                _fire_nak,
                label=f"{self.name}:nak:{nak_psn}",
            )

        self._phy.send(item, send_time, _on_phy_rx)

    def _drain_send_queue(self, now: int) -> None:
        while self._send_queue and len(self._in_flight) < self.window_size:
            psn, item, origin_t, cb = self._send_queue.popleft()
            self._launch_psn(psn, item, now, origin_t, cb)

    def _trigger_go_back_n(self, from_psn: int, now: int, *, from_nak: bool) -> None:
        if from_psn not in self._in_flight:
            return
        if from_nak and now < self._gbn_guard_until:
            return  # Suppress duplicate NAK storm during an active GBN burst
        head = self._in_flight[from_psn]
        if head[2] <= 0:
            # Retry budget exhausted on head PSN -> declare fatal drop & advance past it
            self._in_flight.pop(from_psn, None)
            if self._expected_rx_psn == from_psn:
                self._expected_rx_psn = from_psn + 1
            self.stats.packets_dropped += 1
            head[3](head[0], now, True)
            # Resend ONLY already-in-flight peers BEFORE draining new send-queue items
            # so newly drained packets are not double-transmitted on the wire.
            if self._in_flight:
                self._rtx_epoch += 1
                ep = self._rtx_epoch
                self._gbn_guard_until = now + self.latency_ticks + self.ack_latency_ticks
                rem = sorted(self._in_flight)
                for p in rem:
                    self._in_flight[p][4] = ep
                    self._send_wire_copy(p, now, ep)
                self._schedule_timeout(rem[0], now, ep)
            self._drain_send_queue(now)
            return

        head[2] -= 1
        self._rtx_epoch += 1
        epoch = self._rtx_epoch
        self._gbn_guard_until = now + self.latency_ticks + self.ack_latency_ticks

        # Go-Back-N: retransmit EVERY unacked PSN >= from_psn in order
        unacked = sorted(p for p in self._in_flight if p >= from_psn)
        for p in unacked:
            self._in_flight[p][4] = epoch
            self.stats.retransmissions += 1
            self._send_wire_copy(p, now, epoch)
        if unacked:
            self._schedule_timeout(unacked[0], now, epoch)


class PacketReplication:
    """NVQLink (`arXiv:2510.25213`) k-copy packet replication across parallel lanes.

    Sends `copies` independent replicas over parallel Channel lanes and invokes
    `on_delivered` once on the earliest uncorrupted arrival (or drops only if
    all `copies` are corrupted). Aggregates wire bits & energy across all lanes.
    """

    def __init__(
        self,
        lanes: Sequence[Channel],
        *,
        name: str = "packet_replication",
    ) -> None:
        if not lanes:
            raise ValueError("PacketReplication requires at least one lane")
        self.lanes = tuple(lanes)
        self.name = name
        self.stats = LinkStats()

    def attach_engine(self, engine: Engine) -> None:
        """Bind all replication lanes to `engine`."""
        for lane in self.lanes:
            lane.attach_engine(engine)

    def reset_for_shot(self) -> None:
        """Reset per-shot wire state across all replication lanes."""
        for lane in self.lanes:
            if hasattr(lane, "reset_for_shot"):
                lane.reset_for_shot()

    def reset_stats(self) -> None:
        """Reset cumulative stats and lane RNGs for idempotent runs."""
        for lane in self.lanes:
            if hasattr(lane, "reset_stats"):
                lane.reset_stats()
        self.stats = LinkStats()

    def send(
        self,
        item: TransferItem,
        now: int,
        on_delivered: Callable[[TransferItem, int, bool], None],
    ) -> None:
        """Replicate `item` across all lanes; deliver on first clean copy."""
        self.stats.packets_sent += 1
        state = {"done": False, "failed": 0, "last_tick": now}
        n_lanes = len(self.lanes)
        # Charge wire bits & energy across all k replicated lanes upfront
        self.stats.total_bits += item.total_bits * n_lanes
        self.stats.total_energy_pj += sum(
            item.total_bits * lane.energy_pj_per_bit for lane in self.lanes
        )

        def _on_copy(it: TransferItem, tick: int, dropped: bool) -> None:
            if tick > state["last_tick"]:
                state["last_tick"] = tick
            if state["done"]:
                return
            if not dropped:
                state["done"] = True
                self.stats.packets_delivered += 1
                lat = tick - now
                self.stats.total_latency_ticks += lat
                if lat > self.stats.max_latency_ticks:
                    self.stats.max_latency_ticks = lat
                on_delivered(it, tick, False)
            else:
                state["failed"] += 1
                if state["failed"] == n_lanes:
                    state["done"] = True
                    self.stats.packets_dropped += 1
                    on_delivered(it, state["last_tick"], True)

        for lane in self.lanes:
            lane.send(item, now, _on_copy)

    def energy_pj_by_stage(self) -> tuple[dict[str, float], dict[str, float]]:
        """Aggregate thermal-stage wire energy across all replicated lanes."""
        energy: dict[str, float] = {}
        budgets: dict[str, float] = {}
        for lane in self.lanes:
            le, lb = lane.energy_pj_by_stage()
            for stg, val in le.items():
                energy[stg] = energy.get(stg, 0.0) + val
            for stg, bmw in lb.items():
                budgets[stg] = min(budgets[stg], bmw) if stg in budgets else bmw
        return energy, budgets


class MultiHopLink:
    """Sequential chain of LinkModel hops."""

    def __init__(self, hops: Sequence[LinkModel], *, name: str = "multi_hop") -> None:
        if not hops:
            raise ValueError("MultiHopLink requires at least one hop")
        self.hops = tuple(hops)
        self.name = name
        self.stats = LinkStats()

    def attach_engine(self, engine: Engine) -> None:
        """Bind any hops that support `attach_engine`."""
        for hop in self.hops:
            if hasattr(hop, "attach_engine"):
                hop.attach_engine(engine)

    def reset_for_shot(self) -> None:
        """Reset per-shot state across every hop."""
        for hop in self.hops:
            if hasattr(hop, "reset_for_shot"):
                hop.reset_for_shot()

    def reset_stats(self) -> None:
        """Reset cumulative stats, RNGs, and transport state across every hop."""
        for hop in self.hops:
            if hasattr(hop, "reset_stats"):
                hop.reset_stats()
        self.stats = LinkStats()

    def release_credit(self, now: int, count: int = 1) -> None:
        """Forward credit release to any credit-controlled hops."""
        for hop in self.hops:
            if hasattr(hop, "release_credit"):
                hop.release_credit(now, count)

    def energy_pj_by_stage(self) -> tuple[dict[str, float], dict[str, float]]:
        """Aggregate thermal-stage wire energy across all hops."""
        energy: dict[str, float] = {}
        budgets: dict[str, float] = {}
        for hop in self.hops:
            if hasattr(hop, "energy_pj_by_stage"):
                he, hb = hop.energy_pj_by_stage()
                for stg, val in he.items():
                    energy[stg] = energy.get(stg, 0.0) + val
                for stg, bmw in hb.items():
                    budgets[stg] = min(budgets[stg], bmw) if stg in budgets else bmw
        return energy, budgets

    def send(
        self,
        item: TransferItem,
        now: int,
        on_delivered: Callable[[TransferItem, int, bool], None],
    ) -> None:
        """Forward `item` hop-by-hop; short-circuit immediately on any drop."""
        self.stats.packets_sent += 1

        def _forward(hop_idx: int, cur_tick: int) -> None:
            def _after(it: TransferItem, arr_tick: int, dropped: bool) -> None:
                if dropped:
                    self.stats.packets_dropped += 1
                    on_delivered(it, arr_tick, True)
                    return
                if hop_idx + 1 == len(self.hops):
                    self.stats.packets_delivered += 1
                    lat = arr_tick - now
                    self.stats.total_latency_ticks += lat
                    if lat > self.stats.max_latency_ticks:
                        self.stats.max_latency_ticks = lat
                    on_delivered(it, arr_tick, False)
                else:
                    _forward(hop_idx + 1, arr_tick)

            self.hops[hop_idx].send(item, cur_tick, _after)

        _forward(0, now)
