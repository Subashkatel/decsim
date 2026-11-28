"""Honest external-paper replication 4: Promatch (arXiv:2404.03136, ASPLOS-2024).

Implements Promatch's genuine 4-step graph pre-decoder (Algorithm 1 & Fig. 11):
- Activated only on high-HW syndromes (HW > 10), reducing to HW <= 10.
- Builds subgraph (V, E) over fired detectors with length-1 DEM edges between fired nodes.
- Step 1: match all isolated pairs (deg_i == 1 and deg_j == 1) simultaneously.
- Step 2.1: non-singleton-creating edge in E with min(deg) == 1, min weight.
- Step 2.2: non-singleton-creating edge in E with min(deg) > 1, min weight.
- Step 3: shortest-path pairing from a singleton to another fired node without creating
  a new singleton (via Dijkstra on DEM graph).
- Step 4.1 / 4.2: fallback edge in E (min(deg)==1 preferred), min weight.
- Timing: 250 MHz FPGA (4 ns/cycle, 1 subgraph edge per cycle) + 456 ns Astrea MWPM +
  40 ns parallel comparison budget inside 1 us hard timeout.
- Parallel race (`Promatch || AG`) using Phase 5b `TierEdge(race_policy='min_weight',
  compare_ticks=ns_to_ticks(40))` against a greedy approximate decoder (`AstreaGProxy`).

Honest note: Promatch Tables 2-3 evaluate p=1e-4 via k<=24 importance sampling (LER ~1e-15).
Here we run standard direct Monte Carlo on Stim rotated surface code Z-memory at
p in {1e-3, 2e-3} (d=7, R=7 and d=9, R=9) so we obtain real finite-sample LERs,
step-usage frequencies, and high-HW latencies directly through `decsim`!
"""

from __future__ import annotations

import heapq
import json
from typing import Any

import numpy as np

import decsim as ds
from decsim.decoders.backends import PyMatchingDecoder
from decsim.dem.circuits import surface_code_memory
from decsim.engine import Clock, ns_to_ticks
from decsim.interfaces import DecodeJob, DecodeResult, SoftConfidence, StageCycles
from decsim.qpu.qpu import SuperconductingQpu
from decsim.timing.models import FixedLatency
from decsim.windows.schemes import SlidingWindow
from decsim.workloads.workloads import from_stim


def _build_adj_from_model(window_model: Any) -> dict[int, list[tuple[int, int, float]]]:
    """Build adjacency list det -> [(neighbor_det, edge_idx, weight)] from WindowErrorModel."""
    adj: dict[int, list[tuple[int, int, float]]] = {}
    ep_a = window_model.endpoint_a
    ep_b = window_model.endpoint_b
    weights = window_model.weights
    for edge_idx in range(window_model.fault_count):
        u = int(ep_a[edge_idx])
        v = int(ep_b[edge_idx])
        w = float(weights[edge_idx])
        if u >= 0 and v >= 0:
            adj.setdefault(u, []).append((v, edge_idx, w))
            adj.setdefault(v, []).append((u, edge_idx, w))
    return adj


def _shortest_path_edges(
    adj: dict[int, list[tuple[int, int, float]]],
    src: int,
    targets: set[int],
) -> tuple[int, float, list[int]] | None:
    """Dijkstra from `src` to nearest node in `targets`, returning (dst, weight, edge_indices)."""
    dist: dict[int, float] = {src: 0.0}
    parent: dict[int, tuple[int, int]] = {}
    pq: list[tuple[float, int]] = [(0.0, src)]
    while pq:
        d_u, u = heapq.heappop(pq)
        if d_u > dist.get(u, float("inf")) + 1e-12:
            continue
        if u != src and u in targets:
            edges: list[int] = []
            cur = u
            while cur != src:
                prev, e_idx = parent[cur]
                edges.append(e_idx)
                cur = prev
            return u, d_u, edges
        for v, e_idx, w in adj.get(u, ()):
            nd = d_u + w
            if nd < dist.get(v, float("inf")) - 1e-12:
                dist[v] = nd
                parent[v] = (u, e_idx)
                heapq.heappush(pq, (nd, v))
    return None


class PromatchPreDecoder:
    """Promatch 4-step adaptive pre-decoder (arXiv:2404.03136 Alg. 1)."""

    name = "promatch_predecoder"

    def __init__(self, *, hw_threshold: int = 10) -> None:
        self.hw_threshold = hw_threshold
        self._adj_cache: dict[str, dict[int, list[tuple[int, int, float]]]] = {}
        self.step_counts = {"step1": 0, "step2": 0, "step3": 0, "step4": 0}
        self.high_hw_calls = 0
        self.total_calls = 0
        self.predecode_cycles_high_hw: list[int] = []

    def reset_stats(self) -> None:
        self.step_counts = {"step1": 0, "step2": 0, "step3": 0, "step4": 0}
        self.high_hw_calls = 0
        self.total_calls = 0
        self.predecode_cycles_high_hw.clear()

    def _get_adj(self, window_model: Any) -> dict[int, list[tuple[int, int, float]]]:
        digest = window_model.content_digest()
        adj = self._adj_cache.get(digest)
        if adj is None:
            adj = _build_adj_from_model(window_model)
            self._adj_cache[digest] = adj
        return adj

    def predecode(self, job: DecodeJob) -> DecodeResult:
        self.total_calls += 1
        wm = job.window_model
        syndrome = np.asarray(job.syndrome, dtype=np.uint8)
        fired = set(int(i) for i in np.flatnonzero(syndrome))
        obs_count = int(wm.observable_count)

        # Promatch activates ONLY for HW > 10 (Sec. 3, 4, 6.3)
        if len(fired) <= self.hw_threshold:
            return DecodeResult(
                logical_flips=(0,) * obs_count,
                physical_edges=np.zeros(wm.fault_count, dtype=np.uint8),
                residual_syndrome=syndrome,
                escalated=True,
                metadata={"promatch_cycles": 0, "high_hw": False},
            )

        self.high_hw_calls += 1
        adj = self._get_adj(wm)
        selected_edges = np.zeros(wm.fault_count, dtype=np.uint8)
        total_cycles = 0

        def _build_sub_edges(active: set[int]) -> list[tuple[int, int, int, float]]:
            # Deduplicated undirected length-1 edges between active fired detectors
            seen: set[tuple[int, int]] = set()
            sub: list[tuple[int, int, int, float]] = []
            for u in active:
                for v, e_idx, w in adj.get(u, ()):
                    if v in active and u < v:
                        key = (u, v)
                        if key not in seen:
                            seen.add(key)
                            sub.append((u, v, e_idx, w))
            return sub

        while len(fired) > self.hw_threshold:
            sub_edges = _build_sub_edges(fired)
            # Promatch FPGA charges 1 cycle per subgraph edge scanned (Sec. 6.4)
            total_cycles += max(1, len(sub_edges))
            deg: dict[int, int] = {u: 0 for u in fired}
            nbrs: dict[int, list[int]] = {u: [] for u in fired}
            for u, v, _, _ in sub_edges:
                deg[u] += 1
                deg[v] += 1
                nbrs[u].append(v)
                nbrs[v].append(u)

            # Step 1: match ALL isolated pairs (deg_u == 1 and deg_v == 1) simultaneously
            isolated = [
                (u, v, e_idx) for u, v, e_idx, _ in sub_edges if deg[u] == 1 and deg[v] == 1
            ]
            if isolated:
                for u, v, e_idx in isolated:
                    if len(fired) <= self.hw_threshold:
                        break
                    if u in fired and v in fired:
                        selected_edges[e_idx] ^= 1
                        fired.remove(u)
                        fired.remove(v)
                        self.step_counts["step1"] += 1
                continue

            # Compute #dependent_i = number of neighbors of i with deg == 1
            dep_count = {u: sum(1 for nb in nbrs[u] if deg[nb] == 1) for u in fired}

            def _creates_singleton(
                u: int,
                v: int,
                *,
                _dep: dict[int, int] = dep_count,
                _deg: dict[int, int] = deg,
            ) -> bool:
                c_u = (_dep[v] - 1) if _deg[u] == 1 else _dep[v]
                c_v = (_dep[u] - 1) if _deg[v] == 1 else _dep[u]
                return (c_u + c_v) > 0

            # Classify edges into Steps 2.1, 2.2, 4.1, 4.2
            s21: list[tuple[float, int, int, int]] = []
            s22: list[tuple[float, int, int, int]] = []
            s41: list[tuple[float, int, int, int]] = []
            s42: list[tuple[float, int, int, int]] = []
            for u, v, e_idx, w in sub_edges:
                risky = _creates_singleton(u, v)
                has_deg1 = min(deg[u], deg[v]) == 1
                if not risky and has_deg1:
                    s21.append((w, u, v, e_idx))
                elif not risky:
                    s22.append((w, u, v, e_idx))
                elif has_deg1:
                    s41.append((w, u, v, e_idx))
                else:
                    s42.append((w, u, v, e_idx))

            if s21:
                _, u, v, e_idx = min(s21)
                selected_edges[e_idx] ^= 1
                fired.remove(u)
                fired.remove(v)
                self.step_counts["step2"] += 1
                continue
            if s22:
                _, u, v, e_idx = min(s22)
                selected_edges[e_idx] ^= 1
                fired.remove(u)
                fired.remove(v)
                self.step_counts["step2"] += 1
                continue

            # Step 3: singletons matched via shortest-path without creating a new singleton
            singletons = [u for u in fired if deg[u] == 0]
            if singletons:
                best_s3: tuple[float, int, int, list[int]] | None = None
                for s_node in singletons:
                    valid_targets = {t for t in fired if t != s_node and dep_count[t] == 0}
                    if not valid_targets:
                        continue
                    sp = _shortest_path_edges(adj, s_node, valid_targets)
                    if sp is not None:
                        dst, w_sp, path_edges = sp
                        if best_s3 is None or w_sp < best_s3[0]:
                            best_s3 = (w_sp, s_node, dst, path_edges)
                if best_s3 is not None:
                    _, u, v, path_edges = best_s3
                    for e_idx in path_edges:
                        selected_edges[e_idx] ^= 1
                    fired.remove(u)
                    fired.remove(v)
                    self.step_counts["step3"] += 1
                    total_cycles += max(len(singletons), len(sub_edges))
                    continue

            # Step 4.1 / 4.2 fallback
            if s41:
                _, u, v, e_idx = min(s41)
                selected_edges[e_idx] ^= 1
                fired.remove(u)
                fired.remove(v)
                self.step_counts["step4"] += 1
                continue
            if s42:
                _, u, v, e_idx = min(s42)
                selected_edges[e_idx] ^= 1
                fired.remove(u)
                fired.remove(v)
                self.step_counts["step4"] += 1
                continue

            # Remaining fired nodes are all disconnected singletons with no non-risky partner:
            # pair two closest singletons via Dijkstra so HW strictly decreases
            if len(fired) >= 2:
                s_first = min(fired)
                sp = _shortest_path_edges(adj, s_first, fired - {s_first})
                if sp is not None:
                    dst, _, path_edges = sp
                    for e_idx in path_edges:
                        selected_edges[e_idx] ^= 1
                    fired.remove(s_first)
                    fired.remove(dst)
                    self.step_counts["step3"] += 1
                    continue
            break

        self.predecode_cycles_high_hw.append(total_cycles)
        residual = np.zeros_like(syndrome)
        for u in fired:
            residual[u] = 1
        flips = tuple(int(x) & 1 for x in (wm.owned_observable_matrix @ selected_edges))
        # Always hand residual (HW <= 10) to Astrea (PyMatchingDecoder) unless HW == 0!
        is_hit = len(fired) == 0
        weight = float(np.dot(selected_edges.astype(np.float64), wm.weights))
        return DecodeResult(
            logical_flips=flips,
            physical_edges=selected_edges,
            residual_syndrome=residual,
            escalated=not is_hit,
            confidence=SoftConfidence(score=1.0, method="promatch", decoded_weight=weight),
            metadata={"promatch_cycles": total_cycles, "high_hw": True},
        )


class PromatchFpgaTiming:
    """250 MHz Kintex UltraScale+ timing (4 ns/cycle, Table 7)."""

    def __init__(self) -> None:
        self.clock = Clock(mhz=250.0, name="promatch_250mhz")

    def estimate(self, _job: DecodeJob, result: DecodeResult) -> StageCycles:
        cycles = int(result.metadata.get("promatch_cycles", 0)) if result.metadata else 0
        return StageCycles(compute=cycles, clock=self.clock)


class AstreaGProxyDecoder:
    """Greedy local-matching proxy for Astrea-G (pruned greedy search on DEM graph).

    Used to test Phase 5b's parallel `min_weight` race (`Promatch || AG`) honestly:
    both Promatch+Astrea and AstreaGProxy produce valid physical edge solutions with
    true DEM weights, and `DecodeHierarchy` picks the minimum-weight solution!
    """

    name = "astrea_g_proxy"

    def __init__(self) -> None:
        self._adj_cache: dict[str, dict[int, list[tuple[int, int, float]]]] = {}
        self._exact = PyMatchingDecoder()

    def _get_adj(self, wm: Any) -> dict[int, list[tuple[int, int, float]]]:
        digest = wm.content_digest()
        adj = self._adj_cache.get(digest)
        if adj is None:
            adj = _build_adj_from_model(wm)
            self._adj_cache[digest] = adj
        return adj

    def decode(self, job: DecodeJob) -> DecodeResult:
        wm = job.window_model
        syndrome = np.asarray(job.syndrome, dtype=np.uint8)
        fired = set(int(i) for i in np.flatnonzero(syndrome))
        # Low-HW (<= 10): exact Astrea matches MWPM
        if len(fired) <= 10:
            res = self._exact.decode(job)
            w = (
                float(np.dot(res.physical_edges.astype(np.float64), wm.weights))
                if res.physical_edges is not None
                else 0.0
            )
            return DecodeResult(
                logical_flips=res.logical_flips,
                physical_edges=res.physical_edges,
                confidence=SoftConfidence(score=1.0, method="weight", decoded_weight=w),
            )
        # High-HW: greedy minimum-edge-weight matching (distinct failure modes from Promatch!)
        adj = self._get_adj(wm)
        selected = np.zeros(wm.fault_count, dtype=np.uint8)
        # First greedily pair lightest length-1 edges (without Promatch's singleton-avoidance!)
        cand_edges: list[tuple[float, int, int, int]] = []
        for u in fired:
            for v, e_idx, w in adj.get(u, ()):
                if v in fired and u < v:
                    cand_edges.append((w, u, v, e_idx))
        cand_edges.sort()
        for _, u, v, e_idx in cand_edges:
            if len(fired) <= 8:
                break
            if u in fired and v in fired:
                selected[e_idx] ^= 1
                fired.remove(u)
                fired.remove(v)
        # Finish residual <= 8 via exact MWPM (matching Astrea-G's bounded exact tail)
        residual = np.zeros_like(syndrome)
        for u in fired:
            residual[u] = 1
        res_job = DecodeJob(
            stream_id=job.stream_id,
            window_id=job.window_id,
            syndrome=residual,
            num_rounds=job.num_rounds,
            window_model=wm,
        )
        rem_res = self._exact.decode(res_job)
        if rem_res.physical_edges is not None:
            selected ^= rem_res.physical_edges
        flips = tuple(int(x) & 1 for x in (wm.owned_observable_matrix @ selected))
        total_w = float(np.dot(selected.astype(np.float64), wm.weights))
        return DecodeResult(
            logical_flips=flips,
            physical_edges=selected,
            confidence=SoftConfidence(score=1.0, method="weight", decoded_weight=total_w),
        )


class _AlwaysTrigger:
    def should_escalate(self, _job: DecodeJob, _result: DecodeResult, _now: int) -> bool:
        return True


class _PassThroughEntry:
    name = "dispatch"

    def decode(self, job: DecodeJob) -> DecodeResult:
        obs = int(getattr(job.window_model, "observable_count", 1))
        return DecodeResult(logical_flips=(0,) * obs)


def run_point(*, distance: int, p: float, shots: int, seed: int) -> dict[str, Any]:
    # Stim surface_code_memory(distance=d, rounds=d-1) gives R=d detector rounds
    circ = surface_code_memory(distance=distance, rounds=distance - 1, physical_error_rate=p)
    wl = from_stim(circ, name=f"promatch_d{distance}_p{p}", distance=distance, p=p)
    det_rounds = wl.patches[0].total_rounds
    wm = SlidingWindow(commit_rounds=det_rounds, buffer_rounds=0)

    # 1. Baseline MWPM (exact PyMatching)
    sys_mwpm = ds.System(
        qpu=SuperconductingQpu(round_us=1.0),
        window_manager=wm,
        hierarchy=ds.DecodeHierarchy(
            tiers=[
                ds.Tier(
                    name="MWPM",
                    decoder=PyMatchingDecoder(),
                    timing=FixedLatency(latency_ns=456.0),
                )
            ]
        ),
    )
    rep_mwpm = sys_mwpm.run(wl, shots=shots, seed=seed)

    # 2. Promatch + Astrea (using Phase 1 SM PreDecoder + predecoder_timing + 960 ns timeout)
    pm_pre = PromatchPreDecoder(hw_threshold=10)
    sys_pm = ds.System(
        qpu=SuperconductingQpu(round_us=1.0),
        window_manager=wm,
        hierarchy=ds.DecodeHierarchy(
            tiers=[
                ds.Tier(
                    name="Promatch_Astrea",
                    decoder=PyMatchingDecoder(),
                    timing=FixedLatency(latency_ns=456.0),  # Astrea avg 456 ns (Sec. 2.3, 6.4)
                    predecoder=pm_pre,
                    predecoder_timing=PromatchFpgaTiming(),
                    timeout_ticks=ns_to_ticks(960.0),  # 960 ns budget inside 1 us (Sec. 6.4)
                )
            ]
        ),
    )
    rep_pm = sys_pm.run(wl, shots=shots, seed=seed)

    # 3. Astrea-G Proxy alone
    sys_ag = ds.System(
        qpu=SuperconductingQpu(round_us=1.0),
        window_manager=wm,
        hierarchy=ds.DecodeHierarchy(
            tiers=[
                ds.Tier(
                    name="AG_Proxy",
                    decoder=AstreaGProxyDecoder(),
                    timing=FixedLatency(latency_ns=456.0),
                )
            ]
        ),
    )
    rep_ag = sys_ag.run(wl, shots=shots, seed=seed)

    # 4. Promatch || AG parallel min-weight race (race_policy="min_weight", compare=40 ns)
    pm_pre_race = PromatchPreDecoder(hw_threshold=10)
    sys_race = ds.System(
        qpu=SuperconductingQpu(round_us=1.0),
        window_manager=wm,
        hierarchy=ds.DecodeHierarchy(
            tiers=[
                ds.Tier(
                    name="Entry",
                    decoder=_PassThroughEntry(),
                    timing=FixedLatency(latency_ns=0.0),
                ),
                ds.Tier(
                    name="Promatch_Branch",
                    decoder=PyMatchingDecoder(),
                    timing=FixedLatency(latency_ns=456.0),
                    predecoder=pm_pre_race,
                    predecoder_timing=PromatchFpgaTiming(),
                    timeout_ticks=ns_to_ticks(960.0),
                ),
                ds.Tier(
                    name="AG_Branch",
                    decoder=AstreaGProxyDecoder(),
                    timing=FixedLatency(latency_ns=456.0),
                ),
            ],
            edges=[
                ds.TierEdge(
                    src="Entry",
                    dst="Promatch_Branch",
                    policy=_AlwaysTrigger(),
                    race_group="promatch_ag",
                    race_policy="min_weight",
                    compare_ticks=ns_to_ticks(40.0),  # 10 cycles @ 250 MHz (Sec. 6.4)
                ),
                ds.TierEdge(
                    src="Entry",
                    dst="AG_Branch",
                    policy=_AlwaysTrigger(),
                    race_group="promatch_ag",
                    race_policy="min_weight",
                    compare_ticks=ns_to_ticks(40.0),
                ),
            ],
            entry_tier="Entry",
        ),
    )
    rep_race = sys_race.run(wl, shots=shots, seed=seed)

    total_steps = max(1, sum(pm_pre.step_counts.values()))
    pre_ns = [c * 4.0 for c in pm_pre.predecode_cycles_high_hw]
    avg_pre_ns = float(np.mean(pre_ns)) if pre_ns else 0.0
    max_pre_ns = float(np.max(pre_ns)) if pre_ns else 0.0

    return {
        "d": distance,
        "p": p,
        "shots": shots,
        "high_hw_fraction": round(pm_pre.high_hw_calls / max(1, pm_pre.total_calls), 4),
        "step_fractions": {k: round(v / total_steps, 5) for k, v in pm_pre.step_counts.items()},
        "sim_high_hw_predecode_avg_ns": round(avg_pre_ns, 2),
        "sim_high_hw_predecode_max_ns": round(max_pre_ns, 2),
        "sim_promatch_astrea_mean_ns": round(rep_pm.breakdown.decode_us * 1e3, 2),
        "sim_promatch_race_mean_ns": round(rep_race.breakdown.decode_us * 1e3, 2),
        "sim_promatch_timeouts": rep_pm.tier_reports["Promatch_Astrea"].timeouts,
        "ler_mwpm": round(rep_mwpm.logical_error_rate, 5),
        "ler_promatch_astrea": round(rep_pm.logical_error_rate, 5),
        "ler_ag_proxy": round(rep_ag.logical_error_rate, 5),
        "ler_promatch_parallel_ag": round(rep_race.logical_error_rate, 5),
        "race_improves_or_matches_both": (
            rep_race.logical_error_rate <= rep_pm.logical_error_rate + 1e-9
            and rep_race.logical_error_rate <= rep_ag.logical_error_rate + 1e-9
        ),
    }


def run_replication() -> dict[str, Any]:
    return {
        "published_targets": {
            "d11_predecode_avg_ns": 68.2,
            "d13_predecode_avg_ns": 70.0,
            "d11_combined_avg_ns": 524.2,
            "d13_combined_avg_ns": 526.0,
            "step1_fraction_low_p": ">0.99",
            "key_claim": (
                "Promatch || AG parallel min-weight race recovers MWPM-level LER "
                "better than either branch alone while staying < 1 us"
            ),
        },
        "simulated_points": [
            run_point(distance=7, p=0.002, shots=1000, seed=101),
            run_point(distance=9, p=0.001, shots=1000, seed=102),
            run_point(distance=11, p=0.0005, shots=1000, seed=103),
        ],
    }


if __name__ == "__main__":
    print(json.dumps(run_replication(), indent=2))
