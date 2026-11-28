"""Multi-patch scalable syndrome fabrics: 2D Mesh vs DECONET Tree-Grid.

Implements:
- Mesh2DFabric: XY-routed 2D mesh whose worst-case hop count scales as O(sqrt(L)).
- DeconetTreeGridFabric: DECONET (`arXiv:2504.11805`) hierarchical tree-grid
  fabric whose cross-array hop count scales as O(log(L)), preventing the
  2D-mesh latency collapse at large multi-patch counts.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable

from decsim.core.engine import TICKS_PER_SEC, Engine, ns_to_ticks
from decsim.core.interfaces import TransferItem
from decsim.transport.channels import LinkStats


def _deterministic_flow_coord(flow_id: str | int, width: int, height: int) -> tuple[int, int]:
    """Deterministically map `flow_id` onto a 2D `(x, y)` coordinate across processes."""
    n = width * height
    idx = (flow_id if isinstance(flow_id, int) else zlib.crc32(flow_id.encode("utf-8"))) % n
    return (idx % width, idx // width)


class Mesh2DFabric:
    """XY-routed 2D mesh fabric with per-hop latency and serialization."""

    def __init__(
        self,
        *,
        width: int,
        height: int,
        hop_latency_ticks: int | None = None,
        link_bandwidth_bps: float = 25e9,
        engine: Engine | None = None,
        name: str = "mesh_2d",
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be > 0")
        self.width = width
        self.height = height
        self.hop_latency_ticks = (
            hop_latency_ticks if hop_latency_ticks is not None else ns_to_ticks(12.0)
        )
        self.link_bandwidth_bps = link_bandwidth_bps
        self.engine = engine
        self.name = name
        self._node_free: dict[tuple[int, int], int] = {}
        self.stats = LinkStats()

    def attach_engine(self, engine: Engine) -> None:
        """Bind this fabric to a discrete-event Engine and reset per-shot node clocks."""
        self.engine = engine
        self._node_free.clear()

    def reset_for_shot(self) -> None:
        """Clear per-shot node-busy timestamps between shots."""
        self._node_free.clear()

    def reset_stats(self) -> None:
        """Reset cumulative fabric stats and per-shot node clocks."""
        self.reset_for_shot()
        self.stats = LinkStats()

    def hop_count(self, src: tuple[int, int], dst: tuple[int, int]) -> int:
        """Manhattan hop distance between `src` and `dst` on the 2D mesh."""
        return abs(src[0] - dst[0]) + abs(src[1] - dst[1])

    def transfer_latency_ticks(
        self, src: tuple[int, int], dst: tuple[int, int], total_bits: int
    ) -> int:
        """Total hop + serialization latency from `src` to `dst`."""
        hops = max(1, self.hop_count(src, dst))
        ser = max(1, int(round((total_bits / self.link_bandwidth_bps) * TICKS_PER_SEC)))
        return hops * self.hop_latency_ticks + ser

    def send_routed(
        self,
        item: TransferItem,
        src: tuple[int, int],
        dst: tuple[int, int],
        now: int,
        on_delivered: Callable[[TransferItem, int, bool], None],
    ) -> None:
        """Route `item` from `src` to `dst` across the 2D mesh."""
        lat = self.transfer_latency_ticks(src, dst, item.total_bits)
        free = self._node_free.get(dst, 0)
        ser = max(1, int(round((item.total_bits / self.link_bandwidth_bps) * TICKS_PER_SEC)))
        start = max(now, free)
        arrive = start + lat
        self._node_free[dst] = start + ser

        self.stats.packets_sent += 1
        self.stats.packets_delivered += 1
        self.stats.total_bits += item.total_bits
        total_lat = arrive - now
        self.stats.total_latency_ticks += total_lat
        if total_lat > self.stats.max_latency_ticks:
            self.stats.max_latency_ticks = total_lat

        if self.engine is not None:
            self.engine.schedule_at(
                arrive,
                lambda: on_delivered(item, arrive, False),
                label=f"{self.name}:rx:{item.item_id}",
            )
        else:
            on_delivered(item, arrive, False)

    def send(
        self,
        item: TransferItem,
        now: int,
        on_delivered: Callable[[TransferItem, int, bool], None],
    ) -> None:
        """LinkModel adapter routing from `flow_id` (index or coord) to origin (0, 0)."""
        src = self._coord_for_flow(item.flow_id)
        self.send_routed(item, src, (0, 0), now, on_delivered)

    def _coord_for_flow(self, flow_id: str | int) -> tuple[int, int]:
        return _deterministic_flow_coord(flow_id, self.width, self.height)


class DeconetTreeGridFabric:
    """DECONET (`arXiv:2504.11805`) hierarchical O(log L) tree-grid fabric.

    Partitions the logical patch array into `leaf_tile x leaf_tile` local grids
    connected by a binary/radix fat-tree backbone (95 ns Eos core @ 16 Gbps/lane
    vs 320 ns Aurora). Intra-tile messages traverse the local grid; inter-tile
    messages ascend/descend O(log_radix(tiles)) tree levels instead of O(sqrt(L))
    mesh hops.
    """

    def __init__(
        self,
        *,
        width: int,
        height: int,
        leaf_tile: int = 2,
        tree_radix: int = 2,
        grid_hop_ticks: int | None = None,
        tree_hop_ticks: int | None = None,
        link_bandwidth_bps: float = 25e9,
        engine: Engine | None = None,
        name: str = "deconet_tree_grid",
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be > 0")
        if leaf_tile <= 0 or tree_radix < 2:
            raise ValueError("leaf_tile must be > 0 and tree_radix >= 2")
        self.width = width
        self.height = height
        self.leaf_tile = leaf_tile
        self.tree_radix = tree_radix
        self.grid_hop_ticks = grid_hop_ticks if grid_hop_ticks is not None else ns_to_ticks(12.0)
        self.tree_hop_ticks = tree_hop_ticks if tree_hop_ticks is not None else ns_to_ticks(16.0)
        self.link_bandwidth_bps = link_bandwidth_bps
        self.engine = engine
        self.name = name
        self._node_free: dict[tuple[int, int], int] = {}
        self.stats = LinkStats()

    def attach_engine(self, engine: Engine) -> None:
        """Bind this fabric to a discrete-event Engine and reset per-shot node clocks."""
        self.engine = engine
        self._node_free.clear()

    def reset_for_shot(self) -> None:
        """Clear per-shot node-busy timestamps between shots."""
        self._node_free.clear()

    def reset_stats(self) -> None:
        """Reset cumulative fabric stats and per-shot node clocks."""
        self.reset_for_shot()
        self.stats = LinkStats()

    def hop_count(self, src: tuple[int, int], dst: tuple[int, int]) -> tuple[int, int]:
        """Return `(grid_hops, tree_hops)` between `src` and `dst`."""
        s_tile = (src[0] // self.leaf_tile, src[1] // self.leaf_tile)
        d_tile = (dst[0] // self.leaf_tile, dst[1] // self.leaf_tile)
        if s_tile == d_tile:
            return (abs(src[0] - dst[0]) + abs(src[1] - dst[1]), 0)
        tile_dist = abs(s_tile[0] - d_tile[0]) + abs(s_tile[1] - d_tile[1])
        levels = max(1, int(math.ceil(math.log(tile_dist + 1, self.tree_radix))))
        # Local grid ingress/egress + up/down tree traversal
        return (2, 2 * levels)

    def transfer_latency_ticks(
        self, src: tuple[int, int], dst: tuple[int, int], total_bits: int
    ) -> int:
        """Total tree + leaf-grid + serialization latency from `src` to `dst`."""
        grid_h, tree_h = self.hop_count(src, dst)
        ser = max(1, int(round((total_bits / self.link_bandwidth_bps) * TICKS_PER_SEC)))
        return grid_h * self.grid_hop_ticks + tree_h * self.tree_hop_ticks + ser

    def send_routed(
        self,
        item: TransferItem,
        src: tuple[int, int],
        dst: tuple[int, int],
        now: int,
        on_delivered: Callable[[TransferItem, int, bool], None],
    ) -> None:
        """Route `item` from `src` to `dst` across the DECONET tree-grid."""
        lat = self.transfer_latency_ticks(src, dst, item.total_bits)
        free = self._node_free.get(dst, 0)
        ser = max(1, int(round((item.total_bits / self.link_bandwidth_bps) * TICKS_PER_SEC)))
        start = max(now, free)
        arrive = start + lat
        self._node_free[dst] = start + ser

        self.stats.packets_sent += 1
        self.stats.packets_delivered += 1
        self.stats.total_bits += item.total_bits
        total_lat = arrive - now
        self.stats.total_latency_ticks += total_lat
        if total_lat > self.stats.max_latency_ticks:
            self.stats.max_latency_ticks = total_lat

        if self.engine is not None:
            self.engine.schedule_at(
                arrive,
                lambda: on_delivered(item, arrive, False),
                label=f"{self.name}:rx:{item.item_id}",
            )
        else:
            on_delivered(item, arrive, False)

    def send(
        self,
        item: TransferItem,
        now: int,
        on_delivered: Callable[[TransferItem, int, bool], None],
    ) -> None:
        """LinkModel adapter routing from `flow_id` to root (0, 0)."""
        src = _deterministic_flow_coord(item.flow_id, self.width, self.height)
        self.send_routed(item, src, (0, 0), now, on_delivered)
