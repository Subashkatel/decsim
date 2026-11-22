"""Interconnect channels, fabrics, and hardware-calibrated presets."""

from decsim.links.channels import (
    Channel,
    CreditChannel,
    LinkStats,
    MultiHopLink,
    PacketReplication,
    ReliableChannel,
)
from decsim.links.fabrics import DeconetTreeGridFabric, Mesh2DFabric
from decsim.links.presets import (
    BacklineRoCE,
    CryoSerDes,
    NVLink,
    NVQLink,
    PCIeLink,
    QubicGtyFiber,
    THQLink,
)

__all__ = [
    "BacklineRoCE",
    "Channel",
    "CreditChannel",
    "CryoSerDes",
    "DeconetTreeGridFabric",
    "LinkStats",
    "Mesh2DFabric",
    "MultiHopLink",
    "NVLink",
    "NVQLink",
    "PCIeLink",
    "PacketReplication",
    "QubicGtyFiber",
    "ReliableChannel",
    "THQLink",
]
