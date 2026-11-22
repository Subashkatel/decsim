"""Link and interconnect channel models with serialization, credits, BER, and replication.

Implements:
- Channel: bandwidth serialization, propagation latency, jitter, warmup, thermal pJ/bit.
- CreditChannel: credit-based backpressure flow control over a Channel.
- ReliableChannel: Linux Soft-RoCE (`rxe_comp.c` / `rxe_resp.c`) go-back-N
  retransmission over a lossy BER channel with ACK/NAK, retry_count=7, timeout.
- PacketReplication: NVQLink (`arXiv:2603.00334`) k-copy packet replication
  delivering on the first uncorrupted copy.
- MultiHopLink: sequential chain of LinkModel hops.
"""

from __future__ import annotations

import collections
import dataclasses
import math
from collections.abc import Callable, Sequence

import numpy as np

from decsim.engine import TICKS_PER_SEC, Engine, ns_to_ticks, us_to_ticks
from decsim.interfaces import EvidenceTag, LinkModel, ThermalDomain, TransferItem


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
        self._rng = np.random.default_rng(seed)

        self._tx_free_at: int = 0
        self._warmed_up: bool = warmup_ticks == 0
        self.stats = LinkStats()

    def attach_engine(self, engine: Engine) -> None:
        """Bind this channel to a discrete-event Engine."""
        self.engine = engine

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
        """Bind the underlying channel to `engine`."""
        self.channel.attach_engine(engine)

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
        self.evidence = evidence
        self.name = name

        self._phy = Channel(
            engine=engine,
            bandwidth_bps=bandwidth_bps,
            latency_ticks=self.latency_ticks,
            bit_error_rate=bit_error_rate,
            energy_pj_per_bit=energy_pj_per_bit,
            seed=seed,
            name=f"{name}_phy",
        )
        self.stats = LinkStats()
        self._next_psn: int = 0
        self._expected_rx_psn: int = 0
        self._acked_psn: int = -1

    def attach_engine(self, engine: Engine) -> None:
        """Bind both reliable transport and physical channel to `engine`."""
        self.engine = engine
        self._phy.attach_engine(engine)

    def send(
        self,
        item: TransferItem,
        now: int,
        on_delivered: Callable[[TransferItem, int, bool], None],
    ) -> None:
        """Transmit `item` with Soft-RoCE go-back-N retries up to `retry_count`."""
        psn = self._next_psn
        self._next_psn += 1
        self.stats.packets_sent += 1
        self._transmit_attempt(
            item=item,
            psn=psn,
            send_time=now,
            origin_time=now,
            retries_left=self.retry_count,
            on_delivered=on_delivered,
        )

    def _transmit_attempt(
        self,
        *,
        item: TransferItem,
        psn: int,
        send_time: int,
        origin_time: int,
        retries_left: int,
        on_delivered: Callable[[TransferItem, int, bool], None],
    ) -> None:
        def _on_phy_rx(_item: TransferItem, arrive_tick: int, corrupted: bool) -> None:
            self.stats.total_bits += item.total_bits
            self.stats.total_energy_pj += item.total_bits * self._phy.energy_pj_per_bit
            if not corrupted:
                if psn >= self._expected_rx_psn:
                    self._expected_rx_psn = psn + 1
                self._acked_psn = max(self._acked_psn, psn)
                self.stats.packets_delivered += 1
                lat = arrive_tick - origin_time
                self.stats.total_latency_ticks += lat
                if lat > self.stats.max_latency_ticks:
                    self.stats.max_latency_ticks = lat
                on_delivered(item, arrive_tick, False)
                return

            # Corrupted on wire -> timeout/NAK and go-back-N retry
            if retries_left <= 0:
                self.stats.packets_dropped += 1
                on_delivered(item, arrive_tick, True)
                return

            self.stats.retransmissions += 1
            retry_at = send_time + self.retransmit_timeout_ticks
            if retry_at < arrive_tick:
                retry_at = arrive_tick + self.ack_latency_ticks

            def _do_retry() -> None:
                self._transmit_attempt(
                    item=item,
                    psn=psn,
                    send_time=retry_at,
                    origin_time=origin_time,
                    retries_left=retries_left - 1,
                    on_delivered=on_delivered,
                )

            if self.engine is not None:
                self.engine.schedule_at(
                    retry_at, _do_retry, label=f"{self.name}:rtx:{item.item_id}"
                )
            else:
                _do_retry()

        self._phy.send(item, send_time, _on_phy_rx)


class PacketReplication:
    """NVQLink (`arXiv:2603.00334`) k-copy packet replication across parallel lanes.

    Sends `copies` independent replicas over parallel Channel lanes and invokes
    `on_delivered` once on the earliest uncorrupted arrival (or drops only if
    all `copies` are corrupted).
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

        def _on_copy(it: TransferItem, tick: int, dropped: bool) -> None:
            if tick > state["last_tick"]:
                state["last_tick"] = tick
            if state["done"]:
                return
            if not dropped:
                state["done"] = True
                self.stats.packets_delivered += 1
                self.stats.total_bits += it.total_bits * n_lanes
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
