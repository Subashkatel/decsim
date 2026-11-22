"""Tests for Buffers (gem5/OpenRAM/DART-Q), AQM (PIE/CoDel), Ciw referent, and Links/Fabrics."""

from __future__ import annotations

import pytest

from decsim.analytics import dartq_sram_fit_boundary
from decsim.benches import BufferBench, LinkBench, PeriodicDriver, PoissonDriver
from decsim.buffers import (
    PIE,
    CoDel,
    PortedSyndromeBuffer,
    RegionBuffer,
    SyndromeBuffer,
    TailDrop,
)
from decsim.engine import Clock, Engine, us_to_ticks
from decsim.interfaces import BufferUnit, TransferItem
from decsim.links import (
    BacklineRoCE,
    Channel,
    CreditChannel,
    CryoSerDes,
    DeconetTreeGridFabric,
    Mesh2DFabric,
    MultiHopLink,
    NVQLink,
    PacketReplication,
    QubicGtyFiber,
    ReliableChannel,
    THQLink,
)


def test_syndrome_buffer_gem5_reservations_overflow_and_histogram() -> None:
    spill_dst = SyndromeBuffer(capacity_units=16, on_full="drop")
    buf = SyndromeBuffer(
        capacity_units=2,
        on_full="spill",
        spill_target=spill_dst,
        spill_latency_ticks=50_000,
    )
    rid = buf.reserve(size_bits=64, units=1)
    assert rid is not None
    assert buf.effective_units == 1
    assert buf.has_room(64, 1)
    assert not buf.has_room(64, 2)

    u1 = BufferUnit(unit_key=("a", 1), stream_id="S0", size_bits=64, arrival_ticks=0)
    u2 = BufferUnit(unit_key=("a", 2), stream_id="S0", size_bits=64, arrival_ticks=100)
    u3 = BufferUnit(unit_key=("a", 3), stream_id="S0", size_bits=64, arrival_ticks=200)
    ok1, t1 = buf.write(u1, 0, reservation_id=rid)
    ok2, t2 = buf.write(u2, 100)
    ok3, t3 = buf.write(u3, 200)
    assert ok1 and ok2 and ok3
    assert t1 == 0 and t2 == 100 and t3 == 50_200
    assert buf.stats.writes_spilled == 1
    assert spill_dst.occupancy_units == 1

    buf.release(("a", 1), now=500)
    hist = buf.occupancy_histogram(1000)
    assert abs(sum(hist.values()) - 1.0) < 1e-9
    assert buf.mean_occupancy(1000) > 0.0


def test_openram_ported_buffer_charges_port_contention() -> None:
    clk = Clock(mhz=250.0)  # 4 ns = 4000 ticks
    buf = PortedSyndromeBuffer(
        capacity_units=16,
        read_ports=1,
        write_ports=1,
        rw_ports=0,
        clock=clk,
        read_cycles=2,
        write_cycles=2,
    )
    u1 = BufferUnit(unit_key=("p", 1), stream_id="S0", size_bits=32, arrival_ticks=0)
    u2 = BufferUnit(unit_key=("p", 2), stream_id="S0", size_bits=32, arrival_ticks=0)
    _, t1 = buf.write(u1, 0)
    _, t2 = buf.write(u2, 0)
    # 1 write port @ 2 cycles (8000 ticks): second write waits 8000 ticks -> finishes at 16000
    assert t1 == 8_000
    assert t2 == 16_000
    assert buf.stats.total_port_wait_ticks == 8_000

    # Concurrent reads on 1 read port
    r_done = buf.read([("p", 1), ("p", 2)], now=20_000)
    assert r_done == 36_000
    assert buf.stats.total_port_wait_ticks == 16_000


def test_dartq_region_buffer_sram_fit_knee_and_drop_boundary() -> None:
    sram_bits = 4096
    region_bits = 1024
    b_star = dartq_sram_fit_boundary(sram_bits, region_bits)
    assert b_star == 4

    rb = RegionBuffer(
        max_regions=6,
        sram_capacity_bits=sram_bits,
        dram_bandwidth_bps=100e9,
        dram_base_latency_ticks=50_000,
        on_full="drop",
    )
    # First B* = 4 regions fit on-chip with zero spill
    for i in range(b_star):
        ok, ready = rb.write(BufferUnit(("r", i), "S0", region_bits, 0), now=0)
        assert ok and ready == 0
    assert rb.spilled_region_count == 0
    assert rb.stats.total_spill_ticks == 0

    # Regions 4 and 5 exceed B* -> spill to DRAM with positive spill latency
    for i in range(b_star, 6):
        ok, ready = rb.write(BufferUnit(("r", i), "S0", region_bits, 0), now=0)
        assert ok and ready > 0
    assert rb.spilled_region_count == 2
    assert rb.stats.writes_spilled == 2

    # Region 6 exceeds B_max = 6 -> hard drop(B_max)
    ok_drop, _ = rb.write(BufferUnit(("r", 6), "S0", region_bits, 0), now=0)
    assert not ok_drop
    assert rb.stats.writes_dropped == 1


def test_aqm_pie_codel_and_taildrop() -> None:
    # TailDrop ECN marking above 50%
    td = TailDrop(mark_fraction=0.5, ecn_mode=True)
    sig0 = td.on_enqueue(BufferUnit(("k", 0), "S0", 8, 0), now=0, occupancy=2, capacity=10)
    sig1 = td.on_enqueue(BufferUnit(("k", 1), "S0", 8, 0), now=0, occupancy=5, capacity=10)
    sig2 = td.on_enqueue(BufferUnit(("k", 2), "S0", 8, 0), now=0, occupancy=10, capacity=10)
    assert sig0 is None
    assert sig1 is not None and sig1.kind == "ecn_mark"
    assert sig2 is not None and sig2.kind == "drop"

    # PIE (RFC 8033): sustained high delay ramps drop_prob > 0; idle decays it
    pie = PIE(
        qdelay_ref_ticks=us_to_ticks(10.0),
        t_update_ticks=us_to_ticks(10.0),
        max_burst_ticks=us_to_ticks(20.0),
        seed=0,
    )
    t = 0
    for _ in range(15):
        t += us_to_ticks(10.0)
        pie.update_probability(t, float(us_to_ticks(40.0)))
    high_p = pie.drop_prob
    assert high_p > 0.0
    for _ in range(30):
        t += us_to_ticks(10.0)
        pie.update_probability(t, 0.0)
    assert pie.drop_prob < high_p

    # CoDel (RFC 8289): sustained sojourn >= target for > interval enters dropping
    codel = CoDel(target_ticks=us_to_ticks(5.0), interval_ticks=us_to_ticks(50.0), ecn_mode=True)
    item = BufferUnit(("c", 0), "S0", 8, 0)
    assert codel.on_dequeue(item, now=us_to_ticks(20.0), enqueue_tick=0, occupancy=5) is None
    sig = codel.on_dequeue(item, now=us_to_ticks(80.0), enqueue_tick=us_to_ticks(50.0), occupancy=5)
    assert sig is not None and sig.kind == "ecn_mark"
    assert codel.dropping and codel.count == 1


def test_ciw_external_referent_finite_buffer_blocking() -> None:
    ciw = pytest.importorskip("ciw")
    # Compare finite-capacity M/M/1/K drop fraction against Ciw Type I blocking
    lam = 1.2  # arrivals / us
    mu = 1.0  # service / us (overloaded rho = 1.2 -> analytic blocking > 0.15)
    cap = 4

    ciw.seed(42)
    net = ciw.create_network(
        arrival_distributions=[ciw.dists.Exponential(rate=lam)],
        service_distributions=[ciw.dists.Exponential(rate=mu)],
        number_of_servers=[1],
        queue_capacities=[cap - 1],  # capacity K = 1 in service + (K-1) in queue
    )
    sim = ciw.Simulation(net)
    sim.simulate_until_max_time(1200.0)
    ciw_recs = sim.get_all_records()
    n_rej = sum(1 for r in ciw_recs if r.record_type == "rejection")
    ciw_drop_rate = n_rej / max(1, len(ciw_recs))

    rng = __import__("numpy").random.default_rng(42)
    buf = SyndromeBuffer(capacity_units=cap, on_full="drop")
    driver = PoissonDriver(count=1500, rate_per_us=lam, seed=42)
    res = BufferBench(
        buffer=buf,
        driver=driver,
        service_ticks_fn=lambda _ev: us_to_ticks(float(rng.exponential(1.0 / mu))),
    ).run()
    sim_drop_rate = res.dropped / res.arrivals
    assert abs(sim_drop_rate - ciw_drop_rate) < 0.08


def test_links_credits_soft_roce_replication_presets_and_fabrics() -> None:
    # CreditChannel backpressure
    eng = Engine()
    cc = CreditChannel(Channel(engine=eng, bandwidth_bps=10e9, latency_ticks=10_000), credits=1)
    delivered = []
    cc.send(TransferItem(1, "S0", 0, 100), 0, lambda it, t, d: delivered.append((it.item_id, t, d)))
    cc.send(TransferItem(2, "S0", 0, 100), 0, lambda it, t, d: delivered.append((it.item_id, t, d)))
    assert cc.stats.credit_stalls == 1
    eng.run()
    assert len(delivered) == 1
    cc.release_credit(now=eng.now)
    eng.run()
    assert len(delivered) == 2

    # Soft-RoCE ReliableChannel retransmits under BER and delivers cleanly
    roce = ReliableChannel(bit_error_rate=5e-4, retry_count=7, seed=3)
    res_roce = LinkBench(link=roce, driver=PeriodicDriver(count=100, size_bits=1024)).run()
    assert res_roce.retransmissions > 0
    assert res_roce.delivered == 100 and res_roce.dropped == 0

    # Extreme BER exhausts retry_count=1 -> fatal drops
    roce_fail = ReliableChannel(bit_error_rate=0.05, retry_count=1, seed=3)
    res_fail = LinkBench(link=roce_fail, driver=PeriodicDriver(count=30, size_bits=256)).run()
    assert res_fail.dropped > 0

    # PacketReplication (NVQLink k=3) strictly lowers drop rate vs single lane
    single = Channel(bit_error_rate=1e-3, seed=5)
    rep_lanes = [Channel(bit_error_rate=1e-3, seed=5 + i) for i in range(3)]
    r_single = LinkBench(link=single, driver=PeriodicDriver(count=200, size_bits=512)).run()
    r_rep = LinkBench(
        link=PacketReplication(rep_lanes), driver=PeriodicDriver(count=200, size_bits=512)
    ).run()
    assert r_single.dropped > r_rep.dropped

    # MultiHopLink + Presets
    mh = MultiHopLink([THQLink(seed=1), QubicGtyFiber(seed=2), CryoSerDes(seed=3)])
    r_mh = LinkBench(link=mh, driver=PeriodicDriver(count=20, size_bits=256)).run()
    assert r_mh.delivered == 20 and r_mh.mean_latency_us > 0.3
    assert NVQLink(copies=2).name == "nvqlink"
    assert BacklineRoCE().retry_count == 7

    # DECONET O(log L) Tree-Grid vs 2D Mesh O(sqrt L) at large 16x16 array
    mesh = Mesh2DFabric(width=16, height=16)
    deconet = DeconetTreeGridFabric(width=16, height=16, leaf_tile=2, tree_radix=2)
    mesh_lat = mesh.transfer_latency_ticks((0, 0), (15, 15), 256)
    deconet_lat = deconet.transfer_latency_ticks((0, 0), (15, 15), 256)
    assert deconet_lat < mesh_lat
