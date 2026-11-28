"""Syndrome buffers, AQM policies, cryo/room-temp links, fabrics, and link presets."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from decsim.transport.aqm import PIE, CoDel, NoAQM, TailDrop
    from decsim.transport.buffers import (
        BufferStats,
        PortedSyndromeBuffer,
        RegionBuffer,
        SyndromeBuffer,
    )
    from decsim.transport.channels import (
        Channel,
        CreditChannel,
        LinkStats,
        MultiHopLink,
        PacketReplication,
        ReliableChannel,
    )
    from decsim.transport.fabrics import DeconetTreeGridFabric, Mesh2DFabric
    from decsim.transport.presets import (
        BacklineRoCE,
        CryoSerDes,
        NVLink,
        NVQLink,
        PCIeLink,
        QubicGtyFiber,
        THQLink,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BacklineRoCE": ("decsim.transport.presets", "BacklineRoCE"),
    "BufferStats": ("decsim.transport.buffers", "BufferStats"),
    "Channel": ("decsim.transport.channels", "Channel"),
    "CoDel": ("decsim.transport.aqm", "CoDel"),
    "CreditChannel": ("decsim.transport.channels", "CreditChannel"),
    "CryoSerDes": ("decsim.transport.presets", "CryoSerDes"),
    "DeconetTreeGridFabric": ("decsim.transport.fabrics", "DeconetTreeGridFabric"),
    "LinkStats": ("decsim.transport.channels", "LinkStats"),
    "Mesh2DFabric": ("decsim.transport.fabrics", "Mesh2DFabric"),
    "MultiHopLink": ("decsim.transport.channels", "MultiHopLink"),
    "NVLink": ("decsim.transport.presets", "NVLink"),
    "NVQLink": ("decsim.transport.presets", "NVQLink"),
    "NoAQM": ("decsim.transport.aqm", "NoAQM"),
    "PCIeLink": ("decsim.transport.presets", "PCIeLink"),
    "PIE": ("decsim.transport.aqm", "PIE"),
    "PacketReplication": ("decsim.transport.channels", "PacketReplication"),
    "PortedSyndromeBuffer": ("decsim.transport.buffers", "PortedSyndromeBuffer"),
    "QubicGtyFiber": ("decsim.transport.presets", "QubicGtyFiber"),
    "RegionBuffer": ("decsim.transport.buffers", "RegionBuffer"),
    "ReliableChannel": ("decsim.transport.channels", "ReliableChannel"),
    "SyndromeBuffer": ("decsim.transport.buffers", "SyndromeBuffer"),
    "THQLink": ("decsim.transport.presets", "THQLink"),
    "TailDrop": ("decsim.transport.aqm", "TailDrop"),
}

__all__ = [
    "BacklineRoCE",
    "BufferStats",
    "Channel",
    "CoDel",
    "CreditChannel",
    "CryoSerDes",
    "DeconetTreeGridFabric",
    "LinkStats",
    "Mesh2DFabric",
    "MultiHopLink",
    "NVLink",
    "NVQLink",
    "NoAQM",
    "PCIeLink",
    "PIE",
    "PacketReplication",
    "PortedSyndromeBuffer",
    "QubicGtyFiber",
    "RegionBuffer",
    "ReliableChannel",
    "SyndromeBuffer",
    "THQLink",
    "TailDrop",
]


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = _LAZY_EXPORTS[name]
    mod = importlib.import_module(mod_name)
    obj = mod if not attr_name else getattr(mod, attr_name)
    globals()[name] = obj
    return obj


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
