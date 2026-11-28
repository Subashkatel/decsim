"""Standard Stim/Sinter `.stim` + `.dem` + `.b8` trace bundle export and import."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import stim

from decsim.workloads.dem import FaultCatalog, compute_stim_chunk_shots
from decsim.workloads.workloads import PatchStream, Workload


@dataclasses.dataclass(frozen=True)
class TraceBundle:
    """Loaded portable QEC trace bundle compatible with Stim, Sinter, and decoder-bench."""

    workload: Workload
    samples: dict[str, tuple[np.ndarray, np.ndarray]]
    manifest: dict[str, Any]
    root_dir: Path


def export_trace_bundle(
    workload: Workload,
    out_dir: str | Path,
    *,
    shots: int = 1000,
    seed: int = 0,
    fmt: str = "b8",
) -> Path:
    """Export a locked workload + sampled shots to standard `.stim`/`.dem`/`.b8` files.

    Produces a self-contained directory containing per-patch circuits, DEMs,
    bit-packed detector syndromes (`dets.b8`), ground-truth observables (`obs.b8`),
    and a JSON manifest so external C++/CUDA/FPGA/Sinter decoders can run offline
    and feed measured `(shot_id, window_id, logical_flips, latency_ns)` back into
    `HardwareTraceDecoder` / `decsim trace replay`.
    """
    if fmt not in ("b8", "01"):
        raise ValueError(f"fmt must be 'b8' or '01', got {fmt!r}")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    patch_entries: list[dict[str, Any]] = []
    for idx, patch in enumerate(workload.patches):
        if patch.circuit is None or not isinstance(patch.catalog, FaultCatalog):
            raise ValueError(
                f"export_trace requires a Stim circuit & FaultCatalog on patch {patch.patch_id!r}"
            )
        p_dir = root / patch.patch_id
        p_dir.mkdir(parents=True, exist_ok=True)
        circ_path = p_dir / "circuit.stim"
        dem_path = p_dir / "model.dem"
        dets_path = p_dir / f"dets.{fmt}"
        obs_path = p_dir / f"obs.{fmt}"

        circ_path.write_text(str(patch.circuit), encoding="utf-8")
        dem_path.write_text(str(patch.catalog.dem), encoding="utf-8")

        patch_seed = int(np.random.SeedSequence([seed, idx]).generate_state(1)[0])
        sampler = patch.circuit.compile_detector_sampler(seed=patch_seed)
        chunk_shots = compute_stim_chunk_shots(
            [p.circuit.num_detectors if p.circuit is not None else 0 for p in workload.patches],
            [p.circuit.num_observables if p.circuit is not None else 0 for p in workload.patches],
            shots,
        )
        n_det = patch.circuit.num_detectors
        n_obs = patch.circuit.num_observables
        if shots <= chunk_shots:
            dets_packed, obs_packed = sampler.sample(
                shots=shots, separate_observables=True, bit_packed=True
            )
            dets = np.unpackbits(dets_packed, axis=1, bitorder="little")[:, :n_det]
            obs = np.unpackbits(obs_packed, axis=1, bitorder="little")[:, :n_obs]
        else:
            det_parts: list[np.ndarray] = []
            obs_parts: list[np.ndarray] = []
            remaining = shots
            while remaining > 0:
                take = min(chunk_shots, remaining)
                dp, op = sampler.sample(shots=take, separate_observables=True, bit_packed=True)
                det_parts.append(np.unpackbits(dp, axis=1, bitorder="little")[:, :n_det])
                obs_parts.append(np.unpackbits(op, axis=1, bitorder="little")[:, :n_obs])
                remaining -= take
            dets = np.concatenate(det_parts, axis=0)
            obs = np.concatenate(obs_parts, axis=0)
        stim.write_shot_data_file(
            data=dets.astype(np.bool_),
            path=str(dets_path),
            format=fmt,
            num_detectors=n_det,
        )
        stim.write_shot_data_file(
            data=obs.astype(np.bool_),
            path=str(obs_path),
            format=fmt,
            num_observables=n_obs,
        )
        patch_entries.append(
            {
                "patch_id": patch.patch_id,
                "distance": patch.distance,
                "rounds": patch.total_rounds,
                "num_detectors": patch.circuit.num_detectors,
                "num_observables": patch.circuit.num_observables,
                "zone_name": patch.zone_name,
                "role": patch.role,
                "is_critical": patch.is_critical,
                "is_multi_patch": patch.is_multi_patch,
                "t_barrier_rounds": list(patch.t_barrier_rounds),
                "entangled_with": list(patch.entangled_with),
                "circuit_file": f"{patch.patch_id}/circuit.stim",
                "dem_file": f"{patch.patch_id}/model.dem",
                "dets_file": f"{patch.patch_id}/dets.{fmt}",
                "obs_file": f"{patch.patch_id}/obs.{fmt}",
            }
        )

    manifest = {
        "schema": "decsim-trace-bundle/v1",
        "workload_name": workload.name,
        "noise_model": workload.noise_model,
        "p": workload.p,
        "shots": shots,
        "seed": seed,
        "format": fmt,
        "patches": patch_entries,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def load_trace_bundle(trace_dir: str | Path) -> TraceBundle:
    """Load an exported `TraceBundle` directory back into a `Workload` + precomputed samples."""
    root = Path(trace_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    fmt = str(manifest.get("format", "b8"))

    patches: list[PatchStream] = []
    samples: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for entry in manifest["patches"]:
        circ = stim.Circuit.from_file(str(root / entry["circuit_file"]))
        cat = FaultCatalog(circ)
        pid = str(entry["patch_id"])
        patches.append(
            PatchStream(
                patch_id=pid,
                circuit=circ,
                catalog=cat,
                distance=int(entry["distance"]),
                total_rounds=int(entry.get("rounds", cat.num_rounds)),
                zone_name=str(entry.get("zone_name", "compute")),
                role=str(entry.get("role", "data")),
                is_critical=bool(entry.get("is_critical", False)),
                is_multi_patch=bool(entry.get("is_multi_patch", False)),
                t_barrier_rounds=tuple(int(r) for r in entry.get("t_barrier_rounds", ())),
                entangled_with=tuple(str(x) for x in entry.get("entangled_with", ())),
            )
        )
        dets = stim.read_shot_data_file(
            path=str(root / entry["dets_file"]),
            format=fmt,
            num_detectors=int(entry["num_detectors"]),
            bit_packed=False,
        ).astype(np.uint8)
        obs = stim.read_shot_data_file(
            path=str(root / entry["obs_file"]),
            format=fmt,
            num_observables=int(entry["num_observables"]),
            bit_packed=False,
        ).astype(np.uint8)
        samples[pid] = (dets, obs)

    wl = Workload(
        name=str(manifest["workload_name"]),
        patches=tuple(patches),
        noise_model=str(manifest["noise_model"]),
        p=float(manifest["p"]),
    )
    return TraceBundle(workload=wl, samples=samples, manifest=manifest, root_dir=root)
