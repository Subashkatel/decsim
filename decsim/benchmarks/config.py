"""Declarative TOML / JSON / YAML architecture configuration loader and preset builders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import tomllib

from decsim.buffers import PIE, CoDel, PortedSyndromeBuffer, RegionBuffer, SyndromeBuffer, TailDrop
from decsim.confidence import (
    ArgumentReweight,
    ClusterGap,
    ClusterQNorm,
    ComplementaryGap,
    ExtraClusterGap,
)
from decsim.decoders import (
    BeliefMatchingDecoder,
    BPOSDDecoder,
    CorrelatedPyMatchingDecoder,
    LazyDecoder,
    PyMatchingDecoder,
    UnionFindDecoder,
    UnweightedPyMatchingDecoder,
)
from decsim.engine import Clock
from decsim.escalation import (
    AimdThreshold,
    DoubleWindow,
    FixedThreshold,
    OnlineThreshold,
    RedoWindow,
)
from decsim.hierarchy import DecodeHierarchy, Tier, TierEdge
from decsim.interfaces import ThermalDomain, TierContract
from decsim.links import BacklineRoCE, Channel, CryoSerDes, NVQLink, QubicGtyFiber, THQLink
from decsim.qpu import QPU
from decsim.schedulers import (
    FifoScheduler,
    MostCritical,
    NonPreemptiveEDF,
    PreemptiveScheduler,
    RoundRobin,
    TriageDualMode,
)
from decsim.system import System
from decsim.timing import (
    ChmSramSpillModel,
    CollisionClusteringModel,
    DetectionEventTime,
    FixedLatency,
    HeliosFpgaCycleModel,
    MeasuredHostTiming,
    PairCompareCount,
)
from decsim.windows import AdaptiveWindow, ParallelWindow, SlidingWindow

BUILTIN_PRESETS = (
    "single_tier",
    "correlated_1tier",
    "helios_1tier",
    "riverlane_cc_fpga",
    "riverlane_cc_asic",
    "two_tier",
    "three_tier",
    "multi_patch",
)


def build_preset(
    preset: str,
    *,
    qpu: QPU | None = None,
    deadline_us: float | None = None,
    commit_rounds: int = 3,
    buffer_rounds: int = 3,
) -> System:
    """Build a named turnkey `System` preset for CLI benchmarking."""
    if preset == "single_tier":
        return System.single_tier(
            qpu=qpu,
            deadline_us=deadline_us,
            commit_rounds=commit_rounds,
            buffer_rounds=buffer_rounds,
        )
    if preset == "correlated_1tier":
        return System.single_tier(
            decoder=CorrelatedPyMatchingDecoder(),
            timing=FixedLatency(latency_us=1.2),
            qpu=qpu,
            deadline_us=deadline_us,
            commit_rounds=commit_rounds,
            buffer_rounds=buffer_rounds,
        )
    if preset == "helios_1tier":
        return System.single_tier(
            decoder=UnionFindDecoder(uniform_weights=True),
            timing=HeliosFpgaCycleModel(),
            qpu=qpu,
            deadline_us=deadline_us,
            commit_rounds=commit_rounds,
            buffer_rounds=buffer_rounds,
        )
    if preset == "riverlane_cc_fpga":
        return System.single_tier(
            decoder=UnionFindDecoder(),
            timing=CollisionClusteringModel(target="fpga"),
            qpu=qpu,
            deadline_us=deadline_us,
            commit_rounds=commit_rounds,
            buffer_rounds=buffer_rounds,
        )
    if preset == "riverlane_cc_asic":
        return System.single_tier(
            decoder=UnionFindDecoder(),
            timing=CollisionClusteringModel(target="asic"),
            qpu=qpu,
            deadline_us=deadline_us,
            commit_rounds=commit_rounds,
            buffer_rounds=buffer_rounds,
        )
    if preset == "two_tier":
        return System.two_tier(
            qpu=qpu,
            deadline_us=deadline_us,
            commit_rounds=commit_rounds,
            buffer_rounds=buffer_rounds,
        )
    if preset == "three_tier":
        return System.three_tier(
            qpu=qpu,
            deadline_us=deadline_us,
            commit_rounds=commit_rounds,
            buffer_rounds=buffer_rounds,
        )
    if preset == "multi_patch":
        return System.multi_patch(
            qpu=qpu,
            deadline_us=deadline_us,
            commit_rounds=commit_rounds,
            buffer_rounds=buffer_rounds,
        )
    raise ValueError(f"Unknown preset {preset!r}; choose from {BUILTIN_PRESETS}")


def _make_decoder(spec: Any) -> Any:
    if isinstance(spec, str):
        kind, params = spec, {}
    else:
        kind = str(spec["type"])
        params = {k: v for k, v in spec.items() if k != "type"}
    table: dict[str, Any] = {
        "pymatching": PyMatchingDecoder,
        "correlated_pymatching": CorrelatedPyMatchingDecoder,
        "unweighted_pymatching": UnweightedPyMatchingDecoder,
        "union_find": UnionFindDecoder,
        "lazy": LazyDecoder,
        "bp_osd": BPOSDDecoder,
        "belief_matching": BeliefMatchingDecoder,
    }
    if kind not in table:
        raise ValueError(f"Unknown decoder type {kind!r}; expected one of {sorted(table)}")
    return table[kind](**params)


def _make_timing(spec: Any) -> Any:
    if spec is None:
        return None
    if isinstance(spec, str):
        kind, params = spec, {}
    else:
        kind = str(spec["type"])
        params = {k: v for k, v in spec.items() if k != "type"}
    if kind == "fixed":
        return FixedLatency(**params)
    if kind == "helios":
        if "clock_mhz" in params:
            params["clock"] = Clock(mhz=float(params.pop("clock_mhz")))
        return HeliosFpgaCycleModel(**params)
    if kind == "collision_clustering":
        return CollisionClusteringModel(**params)
    if kind == "pair_compare":
        if not params or params == {"preset": "riverlane_2ghz_asic"}:
            return PairCompareCount.riverlane_2ghz_asic()
        if "clock_mhz" in params:
            params["clock"] = Clock(mhz=float(params.pop("clock_mhz")))
        return PairCompareCount(**params)
    if kind == "detection_event":
        if "epyc_distance" in params:
            return DetectionEventTime.epyc_9654_correlated(int(params["epyc_distance"]))
        return DetectionEventTime(**params)
    if kind == "chm_spill":
        return ChmSramSpillModel(**params)
    if kind == "measured_host":
        return MeasuredHostTiming(**params)
    raise ValueError(f"Unknown timing type {kind!r}")


def _make_confidence(spec: Any, decoder: Any) -> Any:
    if spec is None:
        return None
    if isinstance(spec, str):
        kind, params = spec, {}
    else:
        kind = str(spec["type"])
        params = {k: v for k, v in spec.items() if k != "type"}
    if kind == "cluster_gap":
        return ClusterGap(**params)
    if kind == "complementary_gap":
        return ComplementaryGap(decoder=decoder, **params)
    if kind == "extra_cluster_gap":
        return ExtraClusterGap(**params)
    if kind == "cluster_qnorm":
        return ClusterQNorm(**params)
    if kind == "argument_reweight":
        return ArgumentReweight(decoder=decoder, **params)
    raise ValueError(f"Unknown confidence type {kind!r}")


def _make_scheduler(spec: Any) -> Any:
    if spec is None:
        return None
    if isinstance(spec, str):
        kind, params = spec, {}
    else:
        kind = str(spec["type"])
        params = {k: v for k, v in spec.items() if k != "type"}
    table: dict[str, Any] = {
        "fifo": FifoScheduler,
        "edf": NonPreemptiveEDF,
        "rr": RoundRobin,
        "mfd": MostCritical,
        "triage": TriageDualMode,
        "preemptive": PreemptiveScheduler,
    }
    if kind not in table:
        raise ValueError(f"Unknown scheduler type {kind!r}; expected one of {sorted(table)}")
    return table[kind](**params)


def _make_link(spec: Any) -> Any:
    if spec is None:
        return None
    if isinstance(spec, str):
        kind, params = spec, {}
    else:
        kind = str(spec["type"])
        params = {k: v for k, v in spec.items() if k != "type"}
    table: dict[str, Any] = {
        "channel": Channel,
        "thq_link": THQLink,
        "nvq_link": NVQLink,
        "backline_roce": BacklineRoCE,
        "qubic_gty": QubicGtyFiber,
        "cryo_serdes": CryoSerDes,
    }
    if kind not in table:
        raise ValueError(f"Unknown link type {kind!r}; expected one of {sorted(table)}")
    return table[kind](**params)


def _make_buffer(spec: Any) -> Any:
    if spec is None:
        return None
    kind = str(spec.get("type", "syndrome_buffer"))
    params = {k: v for k, v in spec.items() if k not in ("type", "aqm")}
    aqm_spec = spec.get("aqm")
    if aqm_spec is not None:
        aqm_kind = aqm_spec if isinstance(aqm_spec, str) else str(aqm_spec["type"])
        aqm_params = (
            {} if isinstance(aqm_spec, str) else {k: v for k, v in aqm_spec.items() if k != "type"}
        )
        aqm_map = {"tail_drop": TailDrop, "pie": PIE, "codel": CoDel}
        if aqm_kind not in aqm_map:
            raise ValueError(f"Unknown AQM type {aqm_kind!r}")
        params["aqm"] = aqm_map[aqm_kind](**aqm_params)
    if kind == "syndrome_buffer":
        return SyndromeBuffer(**params)
    if kind == "ported_sram":
        if "clock_mhz" in params:
            params["clock"] = Clock(mhz=float(params.pop("clock_mhz")))
        return PortedSyndromeBuffer(**params)
    if kind == "region_buffer":
        return RegionBuffer(**params)
    raise ValueError(f"Unknown buffer type {kind!r}")


def _make_policy(spec: Any) -> Any:
    if spec is None:
        return None
    kind = str(spec.get("type", "fixed_threshold"))
    params = {k: v for k, v in spec.items() if k != "type"}
    if kind == "fixed_threshold":
        return FixedThreshold(**params)
    if kind == "online_threshold":
        return OnlineThreshold(**params)
    if kind == "aimd_threshold":
        return AimdThreshold(**params)
    raise ValueError(f"Unknown escalation policy {kind!r}")


def _make_scope(spec: Any) -> Any:
    if spec is None:
        return None
    if isinstance(spec, str):
        kind, params = spec, {}
    else:
        kind = str(spec["type"])
        params = {k: v for k, v in spec.items() if k != "type"}
    if kind == "redo":
        return RedoWindow(**params)
    if kind == "double_window":
        return DoubleWindow(**params)
    raise ValueError(f"Unknown escalation scope {kind!r}")


def _make_window_manager(spec: Any) -> Any:
    if spec is None:
        return None
    kind = str(spec.get("type", "sliding"))
    params = {k: v for k, v in spec.items() if k != "type"}
    if kind == "sliding":
        return SlidingWindow(**params)
    if kind == "parallel":
        return ParallelWindow(**params)
    if kind == "adaptive":
        return AdaptiveWindow(**params)
    raise ValueError(f"Unknown window manager type {kind!r}")


def load_system_config(
    source: str | Path | dict[str, Any],
    *,
    qpu: QPU | None = None,
    deadline_us: float | None = None,
) -> tuple[str, System]:
    """Load a declarative TOML, JSON, or YAML architecture config into `(name, System)`."""
    if isinstance(source, dict):
        cfg = source
    else:
        path = Path(source)
        suffix = path.suffix.lower()
        text = path.read_text(encoding="utf-8")
        if suffix == ".toml":
            cfg = tomllib.loads(text)
        elif suffix == ".json":
            cfg = json.loads(text)
        elif suffix in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as exc:
                raise ImportError(
                    "PyYAML is required for .yaml configs (`pip install decsim[yaml]`); "
                    "TOML and JSON work out of the box."
                ) from exc
            cfg = yaml.safe_load(text)
        else:
            raise ValueError(f"Unsupported config extension {suffix!r}; use .toml, .json, or .yaml")

    name = str(cfg.get("name", "custom_arch"))
    eff_dl = cfg.get("deadline_us", deadline_us)
    if "preset" in cfg and "tiers" not in cfg:
        sys = build_preset(
            str(cfg["preset"]),
            qpu=qpu,
            deadline_us=float(eff_dl) if eff_dl is not None else None,
            commit_rounds=int(cfg.get("commit_rounds", 3)),
            buffer_rounds=int(cfg.get("buffer_rounds", 3)),
        )
        return name, sys

    tiers: list[Tier] = []
    for t_cfg in cfg["tiers"]:
        dec = _make_decoder(t_cfg["decoder"])
        td_cfg = t_cfg.get("thermal_domain")
        td = ThermalDomain(**td_cfg) if isinstance(td_cfg, dict) else ThermalDomain()
        tiers.append(
            Tier(
                name=str(t_cfg["name"]),
                decoder=dec,
                num_units=int(t_cfg.get("num_units", 1)),
                timing=_make_timing(t_cfg.get("timing")),
                confidence=_make_confidence(t_cfg.get("confidence"), dec),
                scheduler=_make_scheduler(t_cfg.get("scheduler")),
                buffer=_make_buffer(t_cfg.get("buffer")),
                thermal_domain=td,
            )
        )

    edges: list[TierEdge] = []
    for e_cfg in cfg.get("edges", ()):
        contract_str = str(e_cfg.get("contract", "all_or_fallback"))
        edges.append(
            TierEdge(
                src=str(e_cfg["src"]),
                dst=str(e_cfg["dst"]),
                contract=TierContract(contract_str),
                policy=_make_policy(e_cfg.get("policy")),
                scope=_make_scope(e_cfg.get("scope")),
                link=_make_link(e_cfg.get("link")),
                race_group=e_cfg.get("race_group"),
            )
        )

    hierarchy = DecodeHierarchy(tiers=tiers, edges=edges, entry_tier=cfg.get("entry_tier"))
    sys = System(
        hierarchy=hierarchy,
        qpu=qpu,
        window_manager=_make_window_manager(cfg.get("window")),
        syndrome_buffer=_make_buffer(cfg.get("buffer")),
        uplink=_make_link(cfg.get("uplink")),
        feedback_link=_make_link(cfg.get("feedback_link")),
        deadline_us=float(eff_dl) if eff_dl is not None else None,
        barrier_mode=str(cfg.get("barrier_mode", "stall")),
    )
    return name, sys
