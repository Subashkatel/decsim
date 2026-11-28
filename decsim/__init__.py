"""decsim v3 — Industry-standard QEC systems & microarchitecture simulator.

Uses PEP 562 lazy attribute loading so `import decsim` stays fast and never
eagerly imports optional heavy libraries (`pymatching`, `ldpc`, `scipy`,
`matplotlib`).
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "3.0.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Core engine & contracts
    "Clock": ("decsim.engine", "Clock"),
    "Engine": ("decsim.engine", "Engine"),
    "EvidenceTag": ("decsim.interfaces", "EvidenceTag"),
    "IntegrationScope": ("decsim.interfaces", "IntegrationScope"),
    "TierContract": ("decsim.interfaces", "TierContract"),
    "ThermalDomain": ("decsim.interfaces", "ThermalDomain"),
    "HardwareFootprint": ("decsim.interfaces", "HardwareFootprint"),
    "DecodeJob": ("decsim.interfaces", "DecodeJob"),
    "DecodeResult": ("decsim.interfaces", "DecodeResult"),
    "StageCycles": ("decsim.interfaces", "StageCycles"),
    "SoftConfidence": ("decsim.interfaces", "SoftConfidence"),
    "SyndromePacket": ("decsim.interfaces", "SyndromePacket"),
    "TransferItem": ("decsim.interfaces", "TransferItem"),
    "BufferUnit": ("decsim.interfaces", "BufferUnit"),
    "QueueJob": ("decsim.interfaces", "QueueJob"),
    "WindowSpec": ("decsim.windows.schemes", "WindowSpec"),
    # Typed Plug-In Protocol Contracts
    "Decoder": ("decsim.interfaces", "Decoder"),
    "TimingModel": ("decsim.interfaces", "TimingModel"),
    "PreDecoder": ("decsim.interfaces", "PreDecoder"),
    "SyndromeBufferProtocol": ("decsim.interfaces", "SyndromeBufferProtocol"),
    "AQMPolicy": ("decsim.interfaces", "AQMPolicy"),
    "WindowManagerProtocol": ("decsim.interfaces", "WindowManagerProtocol"),
    "ConfidenceSignal": ("decsim.interfaces", "ConfidenceSignal"),
    "EscalationPolicy": ("decsim.interfaces", "EscalationPolicy"),
    "EscalationScopeProtocol": ("decsim.interfaces", "EscalationScopeProtocol"),
    "RoundRetentionProtocol": ("decsim.interfaces", "RoundRetentionProtocol"),
    "Scheduler": ("decsim.interfaces", "Scheduler"),
    "LinkModel": ("decsim.interfaces", "LinkModel"),
    "Observer": ("decsim.interfaces", "Observer"),
    "PauliFrameProtocol": ("decsim.interfaces", "PauliFrameProtocol"),
    "ControllerProtocol": ("decsim.interfaces", "ControllerProtocol"),
    "DigitizerProtocol": ("decsim.interfaces", "DigitizerProtocol"),
    "EventFormerProtocol": ("decsim.interfaces", "EventFormerProtocol"),
    "RoundPackerProtocol": ("decsim.interfaces", "RoundPackerProtocol"),
    "PulseGeneratorProtocol": ("decsim.interfaces", "PulseGeneratorProtocol"),
    "MagicStateFactoryProtocol": ("decsim.interfaces", "MagicStateFactoryProtocol"),
    "QPUProtocol": ("decsim.interfaces", "QPUProtocol"),
    "lifecycle": ("decsim.lifecycle", ""),
    # Hierarchy & System
    "Tier": ("decsim.hierarchy", "Tier"),
    "TierEdge": ("decsim.hierarchy", "TierEdge"),
    "DecodeHierarchy": ("decsim.hierarchy", "DecodeHierarchy"),
    "DecoderPool": ("decsim.hierarchy", "DecoderPool"),
    "CommitStage": ("decsim.hierarchy", "CommitStage"),
    "System": ("decsim.system", "System"),
    "Task": ("decsim.system", "Task"),
    "collect": ("decsim.system", "collect"),
    # Reporting
    "ShotReport": ("decsim.observe.metrics", "ShotReport"),
    "EvidenceAudit": ("decsim.observe.metrics", "EvidenceAudit"),
    "audit_evidence": ("decsim.observe.metrics", "audit_evidence"),
    "compare_to_baseline": ("decsim.observe.metrics", "compare_to_baseline"),
    "format_csv": ("decsim.observe.metrics", "format_csv"),
    "format_latex_table": ("decsim.observe.metrics", "format_latex_table"),
    "format_summary_table": ("decsim.observe.metrics", "format_summary_table"),
    "pareto_frontier": ("decsim.observe.metrics", "pareto_frontier"),
    "PerfettoTraceObserver": ("decsim.observe.perfetto", "PerfettoTraceObserver"),
    "to_dot": ("decsim.observe.topology", "to_dot"),
    "to_mermaid": ("decsim.observe.topology", "to_mermaid"),
    # Subpackages (loaded on demand)
    "analytics": ("decsim.analytics", ""),
    "benchmarks": ("decsim.benchmarks", ""),
    "benches": ("decsim.benches", ""),
    "buffers": ("decsim.buffers", ""),
    "confidence": ("decsim.confidence", ""),
    "controller": ("decsim.controller", ""),
    "decoders": ("decsim.decoders", ""),
    "dem": ("decsim.dem", ""),
    "escalation": ("decsim.escalation", ""),
    "interop": ("decsim.interop", ""),
    "links": ("decsim.links", ""),
    "microarch": ("decsim.microarch", ""),
    "observe": ("decsim.observe", ""),
    "pauli_frame": ("decsim.pauli_frame", ""),
    "qpu": ("decsim.qpu", ""),
    "schedulers": ("decsim.schedulers", ""),
    "timing": ("decsim.timing", ""),
    "viz": ("decsim.viz", ""),
    "windows": ("decsim.windows", ""),
    "workloads": ("decsim.workloads", ""),
}

__all__ = ["__version__", *sorted(_LAZY_EXPORTS.keys())]


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module 'decsim' has no attribute {name!r}")
    mod_name, attr_name = _LAZY_EXPORTS[name]
    mod = importlib.import_module(mod_name)
    return mod if not attr_name else getattr(mod, attr_name)
