"""mem_sys unit test: data/order, response time (LAT/SLAT), DRAM throughput, no starvation, single-channel pass-through."""
import os
import random
from collections import deque

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

NCH = int(os.environ.get("MS_NCH", "5"))
LAT = int(os.environ.get("MS_LAT", "4"))
THR = int(os.environ.get("MS_THR", "1"))
SLAT = int(os.environ.get("MS_SLAT", "1"))
SEED = int(os.environ.get("MS_SEED", "1"))
CYC = int(os.environ.get("MS_CYC", "4000"))
BW = 32
DEP = 256


@cocotb.test()
async def ms(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rnd = random.Random(SEED)
    for s in (dut.dw_we, dut.dw_addr, dut.dw_data, dut.sw_we, dut.sw_addr, dut.sw_data, dut.rq_v, dut.rq_src, dut.rq_addr):
        s.value = 0
    dut.rst.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0

    mem = [[rnd.getrandbits(BW) for _ in range(DEP)] for _ in range(2)]
    for a in range(DEP):
        dut.dw_we.value = 1; dut.dw_addr.value = a; dut.dw_data.value = mem[0][a]
        dut.sw_we.value = 1; dut.sw_addr.value = a; dut.sw_data.value = mem[1][a]
        await FallingEdge(dut.clk)
    dut.dw_we.value = 0; dut.sw_we.value = 0

    exp = [deque() for _ in range(NCH)]
    src = [rnd.randrange(2) for _ in range(NCH)]
    act = [rnd.choice([0.3, 0.7, 1.0]) for _ in range(NCH)]
    addr = [rnd.randrange(DEP) for _ in range(NCH)]
    wait = [0] * NCH
    nrsp = [0] * NCH
    maxwait = 0
    last_dacc = -10 ** 9
    single_ok = 0
    for cyc in range(CYC):
        solo = (CYC // 2) <= cyc < (CYC // 2) + 300
        rv = int(dut.rs_v.value)
        rdb = str(dut.rs_d.value) if rv else ""
        for i in range(NCH):
            if (rv >> i) & 1:
                assert exp[i], f"cycle {cyc} ch{i}: unexpected extra response"
                due, data = exp[i].popleft()
                seg = rdb[len(rdb) - (i + 1) * BW:len(rdb) - i * BW]
                assert set(seg) <= {"0", "1"}, f"cycle {cyc} ch{i}: data contains X/Z: {seg}"
                got = int(seg, 2)
                assert cyc == due, f"cycle {cyc} ch{i}: wrong response time, should be cycle {due}"
                assert got == data, f"cycle {cyc} ch{i}: data {got:#x} should be {data:#x}"
                nrsp[i] += 1
        v = s = 0
        aw = 0
        for i in range(NCH):
            if not exp[i] and rnd.random() < 0.02:
                src[i] ^= 1
            if (i == 0 or not solo) and rnd.random() < act[i]:
                v |= 1 << i
            s |= src[i] << i
            if rnd.random() < 0.3:
                addr[i] = rnd.randrange(DEP)
            aw |= addr[i] << (32 * i)
        dut.rq_v.value = v; dut.rq_src.value = s; dut.rq_addr.value = aw
        await Timer(1, "ns")
        rdy = int(dut.rq_ready.value)
        nd = ns = 0
        for i in range(NCH):
            req = (v >> i) & 1
            if (rdy >> i) & 1:
                assert req, f"cycle {cyc} ch{i}: ready without a request"
                exp[i].append((cyc + (SLAT if src[i] else LAT), mem[src[i]][addr[i]]))
                if src[i]:
                    ns += 1
                else:
                    nd += 1
                    assert cyc - last_dacc >= THR, f"cycle {cyc}: DRAM accept interval {cyc - last_dacc} < THR={THR}"
                    last_dacc = cyc
                wait[i] = 0
                addr[i] = (addr[i] + 1) % DEP
            elif req:
                wait[i] += 1
                maxwait = max(maxwait, wait[i])
                assert wait[i] <= NCH * THR, f"cycle {cyc} ch{i}: waited {wait[i]} cycles in a row, possible starvation"
            else:
                wait[i] = 0
        assert nd <= 1 and ns <= 1, f"cycle {cyc}: the same store accepted several requests in one cycle"
        if solo and (v & 1):
            mem_rdy = 1 if src[0] else int(cyc - last_dacc >= THR or (rdy & 1))
            assert (rdy & 1) == mem_rdy, f"cycle {cyc}: with a single channel rq_ready[0]={rdy & 1}, store ready={mem_rdy}"
            single_ok += 1
        await FallingEdge(dut.clk)
    dut.rq_v.value = 0
    for _ in range(max(LAT, SLAT) + 2):
        rv = int(dut.rs_v.value)
        for i in range(NCH):
            if (rv >> i) & 1:
                exp[i].popleft(); nrsp[i] += 1
        await FallingEdge(dut.clk)
    for i in range(NCH):
        assert not exp[i], f"ch{i}: {len(exp[i])} requests still without response"
    dut._log.info(f"MEMSYS NCH={NCH} LAT={LAT} THR={THR} SLAT={SLAT}: responses per channel {nrsp}, data/timing all correct, "
                  f"longest consecutive wait {maxwait} cycles (limit {NCH * THR}), single-channel pass-through checked over {single_ok} cycles")
