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
    NVQLink,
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
    "NVQLink",
    "PacketReplication",
    "QubicGtyFiber",
    "ReliableChannel",
    "THQLink",
]
