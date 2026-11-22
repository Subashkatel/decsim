"""External decoder adapters: Sinter, Subprocess (C++/CUDA/Verilator), and Hardware Trace Replay."""

from __future__ import annotations

import csv
import json
import math
import os
import select
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from decsim.dem.model import WindowErrorModel
from decsim.engine import ROOM_CLOCK_1GHZ, ns_to_ticks
from decsim.interfaces import DecodeJob, DecodeResult, EvidenceTag, SoftConfidence, StageCycles


def _weight_to_prob(w: float) -> float:
    """Convert log-odds weight `ln((1-p)/p)` to clipped probability in `[1e-12, 1 - 1e-12]`."""
    wf = float(w)
    if wf >= 27.631:
        return 1e-12
    if wf <= -27.631:
        return 1.0 - 1e-12
    p = 1.0 / (1.0 + math.exp(wf))
    return min(max(p, 1e-12), 1.0 - 1e-12)


def _window_to_stim_dem(model: WindowErrorModel, weights: np.ndarray | None = None) -> Any:
    """Build a Stim DetectorErrorModel from `model` with owned observables & optional weights."""
    import stim

    h_csc = model.check_matrix.tocsc()
    lines: list[str] = []
    for col in range(model.fault_count):
        if weights is not None:
            p = _weight_to_prob(float(weights[col]))
        else:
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


def _effective_weights_for_job(model: WindowErrorModel, job: DecodeJob) -> np.ndarray | None:
    """Return overlaid weight vector if `job.prior_weights` or `job.weight_overlay` is active."""
    has_prior = job.prior_weights is not None and len(job.prior_weights) == model.fault_count
    has_overlay = job.weight_overlay is not None and bool(
        job.weight_overlay.zero_weight_edges or job.weight_overlay.edge_weight_overrides
    )
    if not has_prior and not has_overlay:
        return None
    w = (
        np.asarray(job.prior_weights, dtype=np.float64).copy()
        if has_prior
        else model.weights.copy()
    )
    if has_overlay and job.weight_overlay is not None:
        for idx in job.weight_overlay.zero_weight_edges:
            if 0 <= idx < model.fault_count:
                w[idx] = 0.0
        for idx, new_w in job.weight_overlay.edge_weight_overrides:
            if 0 <= idx < model.fault_count:
                w[idx] = float(new_w)
    return w


class SinterDecoderAdapter:
    """Wrap any `sinter.Decoder` (`compile_decoder_for_dem`) as a native `decsim` `Decoder`."""

    def __init__(self, sinter_decoder: Any, *, name: str | None = None) -> None:
        self._sinter_decoder = sinter_decoder
        self.name = name or f"sinter:{type(sinter_decoder).__name__}"
        self._cache: dict[int, Any] = {}

    def _compiled(self, model: WindowErrorModel, weights: np.ndarray | None = None) -> Any:
        if weights is not None:
            dem = _window_to_stim_dem(model, weights=weights)
            return self._sinter_decoder.compile_decoder_for_dem(dem=dem)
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
        eff_w = _effective_weights_for_job(model, job)
        compiled = self._compiled(model, weights=eff_w)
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


def _parse_physical_edges(
    resp: dict[str, Any],
    num_faults: int | None,
) -> np.ndarray | None:
    """Parse optional dense `physical_edges` or sparse `lit_edges` into a uint8 array."""
    if "physical_edges" in resp and resp["physical_edges"] is not None:
        raw = resp["physical_edges"]
        if isinstance(raw, str):
            raw = raw.strip()
            if not raw:
                return None
            arr_list = json.loads(raw) if raw.startswith("[") else [int(x) for x in raw.split(",")]
        else:
            arr_list = list(raw)
        arr = np.asarray([int(x) & 1 for x in arr_list], dtype=np.uint8)
        if num_faults is not None and arr.size != num_faults:
            raise ValueError(
                f"physical_edges length {arr.size} does not match window fault_count {num_faults}"
            )
        return arr
    if "lit_edges" in resp and resp["lit_edges"] is not None:
        raw = resp["lit_edges"]
        if isinstance(raw, str):
            raw = raw.strip()
            if not raw:
                return None
            indices = (
                json.loads(raw)
                if raw.startswith("[")
                else [int(x.strip()) for x in raw.split(",") if x.strip()]
            )
        else:
            indices = [int(x) for x in raw]
        n = num_faults if num_faults is not None else (max(indices) + 1 if indices else 0)
        arr = np.zeros(n, dtype=np.uint8)
        for idx in indices:
            if 0 <= idx < n:
                arr[idx] = 1
        return arr
    return None


class SubprocessDecoder:
    """Wrap any external binary (C++, CUDA, Rust, Verilator, Python) over JSON-lines stdio.

    Protocol (one JSON object per line):
    - Request sent to stdin:
      `{"shot_idx": 0, "window_id": 0, "stream_id": "P0", "num_rounds": 3,
        "round_start": 0, "round_end": 6, "commit_start": 0, "commit_end": 3,
        "num_faults": 120, "syndrome": [0, 1, ...]}`
    - Response read from stdout:
      `{"logical_flips": [0], "latency_ns": 420.0, "converged": true,
        "confidence": 3.2, "physical_edges": [0, 1, ...]}`
      (`latency_ns`, `confidence`, `physical_edges`, and `lit_edges` are optional).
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
        if timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s!r}")
        self.command = tuple(command)
        self.name = name
        self.evidence = evidence
        self.timeout_s = float(timeout_s)
        self._proc: subprocess.Popen[bytes] | None = None
        self._rx_buf: bytearray = bytearray()

    def _ensure_proc(self) -> subprocess.Popen[bytes]:
        if self._proc is None or self._proc.poll() is not None:
            self._rx_buf.clear()
            self._proc = subprocess.Popen(
                list(self.command),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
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
                try:
                    self._proc.wait(timeout=1.0)
                except Exception:
                    pass
            finally:
                self._proc = None
                self._rx_buf.clear()

    def _kill_proc(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            except Exception:
                pass
            finally:
                self._proc = None
                self._rx_buf.clear()

    def _readline_with_timeout(self, proc: subprocess.Popen[bytes]) -> str:
        """Read one newline-terminated UTF-8 line enforcing `self.timeout_s` via `select`."""
        assert proc.stdout is not None
        fd = proc.stdout.fileno()
        deadline = time.monotonic() + self.timeout_s
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl != -1:
                line_bytes = bytes(self._rx_buf[: nl + 1])
                del self._rx_buf[: nl + 1]
                return line_bytes.decode("utf-8")
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                self._kill_proc()
                raise TimeoutError(
                    f"SubprocessDecoder {self.name!r} timed out after {self.timeout_s:g}s"
                )
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                self._kill_proc()
                raise TimeoutError(
                    f"SubprocessDecoder {self.name!r} timed out after {self.timeout_s:g}s"
                )
            chunk = os.read(fd, 65536)
            if not chunk:
                if self._rx_buf:
                    rem_bytes = bytes(self._rx_buf)
                    self._rx_buf.clear()
                    return rem_bytes.decode("utf-8")
                return ""
            self._rx_buf.extend(chunk)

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
        wm = job.window_model
        req: dict[str, Any] = {
            "shot_idx": int(job.metadata.get("shot_idx", 0)),
            "window_id": int(job.window_id),
            "stream_id": str(job.stream_id),
            "num_rounds": int(job.num_rounds),
            "round_start": int(wm.round_start) if wm is not None else 0,
            "round_end": int(wm.round_end) if wm is not None else int(job.num_rounds),
            "commit_start": int(wm.commit_start) if wm is not None else 0,
            "commit_end": int(wm.commit_end) if wm is not None else int(job.num_rounds),
            "num_faults": int(wm.fault_count) if wm is not None else 0,
            "syndrome": [int(b) for b in job.syndrome],
        }
        payload = (json.dumps(req) + "\n").encode("utf-8")
        t0 = time.perf_counter_ns()
        proc.stdin.write(payload)
        proc.stdin.flush()
        line = self._readline_with_timeout(proc)
        elapsed_ns = max(1, time.perf_counter_ns() - t0)
        if not line:
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            self._kill_proc()
            raise RuntimeError(f"SubprocessDecoder exited unexpectedly: {err.strip()}")
        resp = json.loads(line)
        flips = tuple(int(b) & 1 for b in resp.get("logical_flips", (0,)))
        lat_ns = float(resp.get("latency_ns", elapsed_ns))
        ticks = ns_to_ticks(max(0.0, lat_ns))

        conf: SoftConfidence | None = None
        if "confidence" in resp and resp["confidence"] is not None:
            raw_c = resp["confidence"]
            if isinstance(raw_c, dict):
                conf = SoftConfidence(
                    score=float(raw_c["score"]),
                    method=str(raw_c.get("method", self.name)),
                    compute_ticks=ns_to_ticks(float(raw_c.get("compute_ns", 0.0))),
                )
            else:
                conf = SoftConfidence(score=float(raw_c), method=self.name)

        phys_edges = _parse_physical_edges(resp, wm.fault_count if wm is not None else None)
        return DecodeResult(
            logical_flips=flips,
            physical_edges=phys_edges,
            converged=bool(resp.get("converged", True)),
            confidence=conf,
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
        `latency_ns` (float), optional `patch_id` (str), optional `converged` (bool),
        optional `physical_edges` (dense binary list) or `lit_edges` (sparse fault indices).

    When `patch_id` is present, records are keyed by `(patch_id, shot_id, window_id)` so
    multi-patch traces never collide. Defaults to `strict=True` (raises `KeyError` on missing
    records instead of silently returning zeros).
    """

    def __init__(
        self,
        records: dict[tuple[Any, ...], tuple[Any, ...]],
        *,
        name: str = "hw_trace_replay",
        evidence: EvidenceTag = EvidenceTag.MEASURED_FPGA,
        strict: bool = True,
        default_latency_ns: float = 500.0,
    ) -> None:
        # Normalize both 2-tuple (shot_id, window_id) and 3-tuple (patch_id, shot_id, window_id)
        self._records: dict[
            tuple[str | None, int, int],
            tuple[tuple[int, ...], float, bool, Any, Any],
        ] = {}
        for k, v in records.items():
            norm_k = (
                (None, int(k[0]), int(k[1]))
                if len(k) == 2
                else (str(k[0]) if k[0] is not None else None, int(k[1]), int(k[2]))
            )
            flips = v[0]
            lat_ns = float(v[1])
            conv = bool(v[2])
            phys = v[3] if len(v) > 3 else None
            lit = v[4] if len(v) > 4 else None
            self._records[norm_k] = (flips, lat_ns, conv, phys, lit)
        self.name = name
        self.evidence = evidence
        self.strict = bool(strict)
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
        strict: bool = True,
        default_latency_ns: float = 500.0,
    ) -> HardwareTraceDecoder:
        """Load hardware decode records from a `.csv` or `.jsonl` file."""
        p = Path(path)
        records: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        if p.suffix.lower() == ".jsonl":
            for raw in p.read_text(encoding="utf-8").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                pid_raw = row.get("patch_id")
                pid = str(pid_raw) if pid_raw is not None and str(pid_raw) != "" else None
                key = (pid, int(row["shot_id"]), int(row.get("window_id", 0)))
                flips = _parse_flips(row["logical_flips"])
                lat_ns = float(row["latency_ns"])
                conv = bool(row.get("converged", True))
                records[key] = (
                    flips,
                    lat_ns,
                    conv,
                    row.get("physical_edges"),
                    row.get("lit_edges"),
                )
        else:
            with p.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    pid_raw = row.get("patch_id")
                    pid = (
                        str(pid_raw).strip()
                        if pid_raw is not None and str(pid_raw).strip()
                        else None
                    )
                    key = (pid, int(row["shot_id"]), int(row.get("window_id", 0)))
                    flips = _parse_flips(row["logical_flips"])
                    lat_ns = float(row["latency_ns"])
                    conv = str(row.get("converged", "true")).strip().lower() not in (
                        "0",
                        "false",
                        "no",
                    )
                    phys_raw = row.get("physical_edges")
                    lit_raw = row.get("lit_edges")
                    records[key] = (
                        flips,
                        lat_ns,
                        conv,
                        phys_raw if phys_raw else None,
                        lit_raw if lit_raw else None,
                    )
        return cls(
            records,
            name=name,
            evidence=evidence,
            strict=strict,
            default_latency_ns=default_latency_ns,
        )

    def decode(self, job: DecodeJob) -> DecodeResult:
        """Look up measured `(patch_id, shot_idx, window_id)` flips & hardware latency."""
        shot_idx = int(job.metadata.get("shot_idx", 0))
        wid = int(job.window_id)
        pid = str(job.stream_id)
        entry = self._records.get((pid, shot_idx, wid))
        if entry is None:
            entry = self._records.get((None, shot_idx, wid))
        if entry is None:
            self.misses += 1
            if self.strict:
                raise KeyError(
                    f"HardwareTraceDecoder {self.name!r} missing record for "
                    f"(patch_id={pid!r}, shot_id={shot_idx}, window_id={wid}). "
                    "Pass strict=False to allow fallback zeros."
                )
            n_obs = job.window_model.observable_count if job.window_model is not None else 1
            flips = tuple(0 for _ in range(n_obs))
            lat_ns = self.default_latency_ns
            conv = True
            phys_edges = None
        else:
            self.hits += 1
            flips, lat_ns, conv, raw_phys, raw_lit = entry
            n_faults = job.window_model.fault_count if job.window_model is not None else None
            phys_edges = _parse_physical_edges(
                {"physical_edges": raw_phys, "lit_edges": raw_lit}, n_faults
            )
        ticks = ns_to_ticks(max(0.0, lat_ns))
        return DecodeResult(
            logical_flips=flips,
            physical_edges=phys_edges,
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
