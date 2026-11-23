"""Readout & control plane: Digitizer, RoundPacker, EventFormer, PulseGenerator.

Models the physical readout-to-decoder and decoder-to-QPU pipeline stages:
1. Digitizer: ADC + IQ discrimination (`adc_latency_ticks`, optional soft IQ).
2. EventFormer: XOR detection-event formation (`d_t = m_t XOR m_{t-1}`) with a
   bounded history buffer; relocatable inside Controller OR inside L1 DecoderChip.
3. RoundPacker: frames syndrome bits + erasure/leakage sideband into wire packets.
4. PulseGenerator: converts Pauli-frame / logical feed-forward updates into RF/AWG
   pulses back to the QPU (`pulse_latency_ticks`).
"""

from __future__ import annotations

import collections
import dataclasses
from typing import Any

import numpy as np

from decsim.engine import ns_to_ticks
from decsim.interfaces import SyndromePacket, TransferItem


@dataclasses.dataclass
class Digitizer:
    """Readout ADC + IQ discriminator stage."""

    adc_latency_ticks: int = 80_000  # 80 ns
    soft_iq_bits: int = 0
    packets_digitized: int = 0

    def process(self, packet: SyndromePacket, now: int) -> tuple[SyndromePacket, int]:
        """Charge digitization delay and return `(packet, ready_tick)`."""
        self.packets_digitized += 1
        ready = max(now, packet.t_ready_ticks) + self.adc_latency_ticks
        bits = packet.size_bits * (1 + self.soft_iq_bits)
        out = SyndromePacket(
            block_id=packet.block_id,
            round_idx=packet.round_idx,
            t_ready_ticks=ready,
            detectors=packet.detectors,
            size_bits=bits,
            erasure_flags=packet.erasure_flags,
            leakage_flags=packet.leakage_flags,
            soft_iq=packet.soft_iq,
            is_final_round=packet.is_final_round,
        )
        return out, ready


class EventFormer:
    """XOR detection-event former (`d_t = m_t XOR m_{t-1}`) with bounded state.

    Can be placed inside `Controller` (close to ADC) OR inside `L1` /
    `DecoderChip` (if raw measurements cross the cryo link). Tracks history
    buffer overflow if more than `max_blocks` concurrent blocks are active.
    """

    def __init__(
        self,
        *,
        xor_latency_ticks: int | None = None,
        max_blocks: int = 256,
        already_detection_events: bool = True,
    ) -> None:
        self.xor_latency_ticks = (
            xor_latency_ticks if xor_latency_ticks is not None else ns_to_ticks(8.0)
        )
        self.max_blocks = max(1, max_blocks)
        self.already_detection_events = already_detection_events
        self._prev_meas: collections.OrderedDict[Any, np.ndarray] = collections.OrderedDict()
        self.events_formed: int = 0
        self.history_evictions: int = 0

    def form(self, packet: SyndromePacket, now: int) -> tuple[SyndromePacket, int]:
        """Form detection events for `packet` and return `(updated_packet, ready_tick)`."""
        self.events_formed += 1
        ready = max(now, packet.t_ready_ticks) + self.xor_latency_ticks
        if self.already_detection_events:
            out = SyndromePacket(
                block_id=packet.block_id,
                round_idx=packet.round_idx,
                t_ready_ticks=ready,
                detectors=packet.detectors,
                size_bits=packet.size_bits,
                erasure_flags=packet.erasure_flags,
                leakage_flags=packet.leakage_flags,
                soft_iq=packet.soft_iq,
                is_final_round=packet.is_final_round,
            )
            return out, ready

        raw = np.asarray(packet.detectors, dtype=np.uint8)
        prev = self._prev_meas.get(packet.block_id)
        if prev is None or prev.shape != raw.shape:
            det = raw.copy()
        else:
            det = np.bitwise_xor(raw, prev)

        self._prev_meas[packet.block_id] = raw.copy()
        self._prev_meas.move_to_end(packet.block_id)
        while len(self._prev_meas) > self.max_blocks:
            self._prev_meas.popitem(last=False)
            self.history_evictions += 1

        out = SyndromePacket(
            block_id=packet.block_id,
            round_idx=packet.round_idx,
            t_ready_ticks=ready,
            detectors=det,
            size_bits=packet.size_bits,
            erasure_flags=packet.erasure_flags,
            leakage_flags=packet.leakage_flags,
            soft_iq=packet.soft_iq,
            is_final_round=packet.is_final_round,
        )
        return out, ready

    def reset(self) -> None:
        """Clear previous-round measurement state between shots."""
        self._prev_meas.clear()


@dataclasses.dataclass
class RoundPacker:
    """Packs syndrome + erasure sideband bits into wire-level TransferItems."""

    header_bits: int = 64
    erasure_bits_per_flag: int = 16
    pack_latency_ticks: int = 12_000  # 12 ns
    _seq: int = 0

    def pack(
        self,
        packet: SyndromePacket,
        now: int,
        *,
        deadline_ticks: int | None = None,
    ) -> tuple[TransferItem, int]:
        """Frame `packet` into a `TransferItem` and return `(item, ready_tick)`."""
        self._seq += 1
        ready = max(now, packet.t_ready_ticks) + self.pack_latency_ticks
        payload_bits = packet.size_bits + len(packet.erasure_flags) * self.erasure_bits_per_flag
        item = TransferItem(
            item_id=self._seq,
            flow_id=packet.block_id,
            arrival_ticks=ready,
            size_bits=max(1, payload_bits),
            header_bits=self.header_bits,
            deadline_ticks=deadline_ticks,
            payload=packet,
        )
        return item, ready


@dataclasses.dataclass
class PulseGenerator:
    """Feed-forward / conditional Clifford control pulse generator."""

    pulse_latency_ticks: int = 120_000  # 120 ns AWG + RF path
    pulses_emitted: int = 0

    def issue_feedback(self, now: int) -> int:
        """Charge pulse generation + RF line delay; return QPU arrival tick."""
        self.pulses_emitted += 1
        return now + self.pulse_latency_ticks


class Controller:
    """Composable QPU-to-decoder readout & feed-forward controller."""

    def __init__(
        self,
        *,
        digitizer: Digitizer | None = None,
        event_former: EventFormer | None = None,
        packer: RoundPacker | None = None,
        pulse_gen: PulseGenerator | None = None,
        event_former_in_controller: bool = True,
    ) -> None:
        self.digitizer = digitizer if digitizer is not None else Digitizer()
        self.event_former = event_former if event_former is not None else EventFormer()
        self.packer = packer if packer is not None else RoundPacker()
        self.pulse_gen = pulse_gen if pulse_gen is not None else PulseGenerator()
        self.event_former_in_controller = event_former_in_controller

    @property
    def readout_pipeline_ticks(self) -> int:
        """Total deterministic readout path latency through the controller."""
        total = self.digitizer.adc_latency_ticks + self.packer.pack_latency_ticks
        if self.event_former_in_controller:
            total += self.event_former.xor_latency_ticks
        return total

    def ingest_round(
        self,
        packet: SyndromePacket,
        now: int,
        *,
        deadline_ticks: int | None = None,
    ) -> tuple[SyndromePacket, TransferItem, int]:
        """Process one QPU round through ADC -> [EventFormer] -> Packer."""
        pkt, t = self.digitizer.process(packet, now)
        if self.event_former_in_controller:
            pkt, t = self.event_former.form(pkt, t)
        item, t = self.packer.pack(pkt, t, deadline_ticks=deadline_ticks)
        return pkt, item, t

    def send_feedback(self, now: int) -> int:
        """Send a feed-forward correction pulse back to the QPU."""
        return self.pulse_gen.issue_feedback(now)

    def reset(self) -> None:
        """Reset stateful controller sub-blocks between shots."""
        self.event_former.reset()

    def reset_stats(self) -> None:
        """Reset cumulative controller counters at the start of a new run."""
        self.reset()
        self.digitizer.packets_digitized = 0
        self.event_former.events_formed = 0
        self.event_former.history_evictions = 0
        self.packer._seq = 0
        self.pulse_gen.pulses_emitted = 0
