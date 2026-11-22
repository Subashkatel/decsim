"""External decoder adapters: Sinter, Subprocess (C++/CUDA/Verilator), and Hardware Trace Replay."""

from __future__ import annotations

import csv
import json
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from decsim.dem.model import WindowErrorModel
from decsim.engine import ROOM_CLOCK_1GHZ, ns_to_ticks
from decsim.interfaces import DecodeJob, DecodeResult, EvidenceTag, StageCycles


def _window_to_stim_dem(model: WindowErrorModel) -> Any:
    """Build a Stim DetectorErrorModel from `model` with owned observables."""
    import stim

    h_csc = model.check_matrix.tocsc()
    lines: list[str] = []
    for col in range(model.fault_count):
        p = min(max(float(model.priors[col]), 1e-12), 1.0 - 1e-12)
        rows = h_csc.indices[h_csc.indptr[col] : h_csc.indptr[col + 1]]
        toks = [f"D{int(r)}" for r in rows]
        for obs_i in range(model.observable_count):
            if int(model.owned_observable_matrix[obs_i, col]) & 1:
                toks.append(f"L{obs_i}")
        if toks:
            lines.append(f"error({p!r}) " + " ".join(toks))
    if model.detector_count > 0:
        lines.append(f"detector D{model.detector_count - 1}")
    return stim.DetectorErrorModel("\n".join(lines))


class SinterDecoderAdapter:
    """Wrap any `sinter.Decoder` (`compile_decoder_for_dem`) as a native `decsim` `Decoder`."""

    def __init__(self, sinter_decoder: Any, *, name: str | None = None) -> None:
        self._sinter_decoder = sinter_decoder
        self.name = name or f"sinter:{type(sinter_decoder).__name__}"
        self._cache: dict[int, Any] = {}

    def _compiled(self, model: WindowErrorModel) -> Any:
        key = id(model)
        compiled = self._cache.get(key)
        if compiled is None:
            dem = _window_to_stim_dem(model)
            compiled = self._sinter_decoder.compile_decoder_for_dem(dem=dem)
            self._cache[key] = compiled
        return compiled

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Decode one window via `sinter.CompiledDecoder.decode_shots_bit_packed`."""
        model: WindowErrorModel | None = job.window_model
        if model is None:
            raise ValueError("SinterDecoderAdapter requires job.window_model")
        compiled = self._compiled(model)
        syn = np.asarray(job.syndrome, dtype=np.uint8).reshape(1, -1)
        packed = np.packbits(syn, axis=1, bitorder="little")
        t0 = time.perf_counter_ns()
        pred_packed = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
        elapsed_ns = max(1, time.perf_counter_ns() - t0)
        unpacked = np.unpackbits(pred_packed, axis=1, bitorder="little")[0]
        flips = tuple(int(unpacked[i]) & 1 for i in range(model.observable_count))
        ticks = ns_to_ticks(float(elapsed_ns))
        return DecodeResult(
            logical_flips=flips,
            converged=True,
            service_ticks=ticks,
            stage_cycles=StageCycles(
                compute=max(1, elapsed_ns),
                clock=ROOM_CLOCK_1GHZ,
                evidence=EvidenceTag.MEASURED_CLASSICAL_LOOP,
            ),
            tier_name=self.name,
        )


class SubprocessDecoder:
    """Wrap any external binary (C++, CUDA, Rust, Verilator, Python) over JSON-lines stdio.

    Protocol (one JSON object per line):
    - Request sent to stdin:
      `{"shot_idx": 0, "window_id": 0, "num_rounds": 3, "syndrome": [0, 1, ...]}`
    - Response read from stdout:
      `{"logical_flips": [0], "latency_ns": 420.0, "converged": true}`
      (`latency_ns` is optional; if omitted, measured host wall-clock ns is used).
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        name: str = "subprocess_decoder",
        evidence: EvidenceTag = EvidenceTag.MEASURED_CLASSICAL_LOOP,
        timeout_s: float = 30.0,
    ) -> None:
        if not command:
            raise ValueError("command must be a non-empty sequence of strings")
        self.command = tuple(command)
        self.name = name
        self.evidence = evidence
        self.timeout_s = timeout_s
        self._proc: subprocess.Popen[str] | None = None

    def _ensure_proc(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                list(self.command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        return self._proc

    def close(self) -> None:
        """Terminate the external decoder subprocess cleanly."""
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=2.0)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None

    def __enter__(self) -> SubprocessDecoder:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Send one window syndrome over stdin and read the predicted flips & latency."""
        proc = self._ensure_proc()
        assert proc.stdin is not None and proc.stdout is not None
        req = {
            "shot_idx": int(job.metadata.get("shot_idx", 0)),
            "window_id": int(job.window_id),
            "stream_id": str(job.stream_id),
            "num_rounds": int(job.num_rounds),
            "syndrome": [int(b) for b in job.syndrome],
        }
        t0 = time.perf_counter_ns()
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        elapsed_ns = max(1, time.perf_counter_ns() - t0)
        if not line:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"SubprocessDecoder exited unexpectedly: {err.strip()}")
        resp = json.loads(line)
        flips = tuple(int(b) & 1 for b in resp.get("logical_flips", (0,)))
        lat_ns = float(resp.get("latency_ns", elapsed_ns))
        ticks = ns_to_ticks(max(0.0, lat_ns))
        return DecodeResult(
            logical_flips=flips,
            converged=bool(resp.get("converged", True)),
            service_ticks=ticks,
            stage_cycles=StageCycles(
                compute=max(1, int(round(lat_ns))),
                clock=ROOM_CLOCK_1GHZ,
                evidence=self.evidence,
            ),
            tier_name=self.name,
        )


class HardwareTraceDecoder:
    """Replay externally measured hardware/software decoder traces in closed-loop `System`.

    Accepts a CSV or JSONL table with columns/fields:
        `shot_id` (int), `window_id` (int), `logical_flips` (e.g. `"0"` or `"0,1"` or `[0]`),
        `latency_ns` (float), optional `patch_id` (str), optional `converged` (bool).

    Allows FPGA, ASIC, CUDA, or C++ teams to export a locked `decsim` `.b8` trace,
    run their real hardware/kernel offline, and replay exact measured latencies and
    corrections through `decsim`'s closed-loop buffers, links, Pauli frame, and
    feed-forward `T`-gate stall engine.
    """

    def __init__(
        self,
        records: dict[tuple[int, int], tuple[tuple[int, ...], float, bool]],
        *,
        name: str = "hw_trace_replay",
        evidence: EvidenceTag = EvidenceTag.MEASURED_FPGA,
        default_latency_ns: float = 500.0,
    ) -> None:
        self._records = records
        self.name = name
        self.evidence = evidence
        self.default_latency_ns = default_latency_ns
        self.hits: int = 0
        self.misses: int = 0

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        name: str = "hw_trace_replay",
        evidence: EvidenceTag = EvidenceTag.MEASURED_FPGA,
    ) -> HardwareTraceDecoder:
        """Load hardware decode records from a `.csv` or `.jsonl` file."""
        p = Path(path)
        records: dict[tuple[int, int], tuple[tuple[int, ...], float, bool]] = {}
        if p.suffix.lower() == ".jsonl":
            for raw in p.read_text(encoding="utf-8").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                key = (int(row["shot_id"]), int(row.get("window_id", 0)))
                flips = _parse_flips(row["logical_flips"])
                lat_ns = float(row["latency_ns"])
                conv = bool(row.get("converged", True))
                records[key] = (flips, lat_ns, conv)
        else:
            with p.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    key = (int(row["shot_id"]), int(row.get("window_id", 0)))
                    flips = _parse_flips(row["logical_flips"])
                    lat_ns = float(row["latency_ns"])
                    conv = str(row.get("converged", "true")).strip().lower() not in (
                        "0",
                        "false",
                        "no",
                    )
                    records[key] = (flips, lat_ns, conv)
        return cls(records, name=name, evidence=evidence)

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Look up measured `(shot_idx, window_id)` flips & hardware latency."""
        shot_idx = int(job.metadata.get("shot_idx", 0))
        key = (shot_idx, int(job.window_id))
        entry = self._records.get(key)
        if entry is None:
            self.misses += 1
            n_obs = job.window_model.observable_count if job.window_model is not None else 1
            flips = tuple(0 for _ in range(n_obs))
            lat_ns = self.default_latency_ns
            conv = True
        else:
            self.hits += 1
            flips, lat_ns, conv = entry
        ticks = ns_to_ticks(max(0.0, lat_ns))
        return DecodeResult(
            logical_flips=flips,
            converged=conv,
            service_ticks=ticks,
            stage_cycles=StageCycles(
                compute=max(1, int(round(lat_ns))),
                clock=ROOM_CLOCK_1GHZ,
                evidence=self.evidence,
            ),
            tier_name=self.name,
        )


def _parse_flips(val: Any) -> tuple[int, ...]:
    if isinstance(val, (list, tuple)):
        return tuple(int(x) & 1 for x in val)
    s = str(val).strip()
    if s.startswith("[") and s.endswith("]"):
        return tuple(int(x) & 1 for x in json.loads(s))
    if "," in s:
        return tuple(int(tok.strip()) & 1 for tok in s.split(",") if tok.strip())
    if len(s) > 1 and set(s) <= {"0", "1"}:
        return tuple(int(ch) for ch in s)
    return (int(s) & 1,) if s else (0,)
