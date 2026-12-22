"""vec_unit test: a random sequence of sub-operations (RMSNORM / QUANT / ROPE / ACT_MUL / ADD / SAT8), random lengths, segments, in place or not,
each operation's output used as input of later ones (a mirror of vmem kept in Python), compared bit by bit with al_ref's integer formulas;
also prints actual cycles / ideal cycles per operation type (ideal = passes read x beats).
Environment variables: VU_L (must match the compile parameter), VU_SEED, VU_NOPS"""
import math
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

from al_ref import rn_ref, rq_ref, rope_row, clamp
from gen_rope import rope_cs

L = int(os.environ.get("VU_L", "4"))
SEED = int(os.environ.get("VU_SEED", "1"))
NOPS = int(os.environ.get("VU_NOPS", "40"))
VD = 4096
NAMES = ["RMSNORM", "QUANT", "ROPE", "ACT_MUL", "ADD", "SAT8"]


def rsr(p, s):
    return (((2 * p) >> s) + 1) >> 1


def pk(vals):
    r = 0
    for i, v in enumerate(vals):
        r |= (int(v) & 0xFFFF) << (16 * i)
    return r


def unpk(v):
    out = []
    for i in range(L):
        b = (v >> (16 * i)) & 0xFFFF
        out.append(b - 65536 if b >= 32768 else b)
    return out


def rand_row(rng, n):
    k = rng.randrange(6)
    if k == 0:
        return [rng.choice([-32768, 32767]) for _ in range(n)]
    if k == 1:
        return [0] * n
    bits = rng.randint(1, 15)
    return [rng.randint(-(1 << bits) + 1, (1 << bits) - 1) for _ in range(n)]


@cocotb.test()
async def vu(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rng = random.Random(SEED)
    for sig in (dut.start, dut.cfg_op, dut.cfg_src, dut.cfg_src2, dut.cfg_dst, dut.cfg_len, dut.cfg_seg, dut.cfg_pg, dut.cfg_pb,
                dut.cfg_kc, dut.cfg_epsk, dut.cfg_sa, dut.cfg_sg, dut.cfg_sbase, dut.cfg_t, dut.cfg_gsh,
                dut.vm_we, dut.vm_waddr, dut.vm_wdata, dut.vx_raddr, dut.pm_we, dut.pm_waddr, dut.pm_wdata,
                dut.cs_we, dut.cs_waddr, dut.cs_wdata, dut.sn_we, dut.sn_waddr, dut.sn_wdata,
                dut.lut_we, dut.lut_waddr, dut.lut_wdata, dut.sc_raddr):
        sig.value = 0
    dut.rst.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0

    # ---- initial contents: first 1024 beats of vmem random, parameter table (gains / biases), activation table random (tests the lookup index)
    mem = {}
    for a in range(1024):
        v = rand_row(rng, L)
        mem[a] = v
        dut.vm_we.value = 1; dut.vm_waddr.value = a; dut.vm_wdata.value = pk(v)
        await FallingEdge(dut.clk)
    dut.vm_we.value = 0
    PG, PB = 0, 512
    pm = {}
    for a in range(512):
        g = [rng.randint(-8192, 24000) for _ in range(L)]
        bb = [rng.randint(-500, 500) if rng.random() < 0.5 else 0 for _ in range(L)]
        pm[PG + a], pm[PB + a] = g, bb
        for adr, v in ((PG + a, g), (PB + a, bb)):
            dut.pm_we.value = 1; dut.pm_waddr.value = adr; dut.pm_wdata.value = pk(v)
            await FallingEdge(dut.clk)
    dut.pm_we.value = 0
    lut = [rng.randint(-128, 127) for _ in range(256)]
    for i in range(256):
        dut.lut_we.value = 1; dut.lut_waddr.value = i; dut.lut_wdata.value = lut[i] & 0xFF
        await FallingEdge(dut.clk)
    dut.lut_we.value = 0

    def rd(a, n):
        return [x for k in range(n) for x in mem.get(a + k, [0] * L)]

    def wr(a, vals):
        for k in range(len(vals) // L):
            mem[a + k] = list(vals[k * L:(k + 1) * L])

    stats = {n: [0, 0, 0] for n in NAMES}       # count, actual cycles, ideal cycles
    bad_total = 0
    sidx = 0
    for oi in range(NOPS):
        op = rng.choice([0, 0, 1, 1, 2, 2, 3, 4, 5])
        nseg = rng.choice([1, 1, 2, 3, 4]) if op in (0, 1, 2) else 1
        seg = rng.choice([2, 4, 6, 8, 16]) if op == 2 else rng.randint(1, 16)
        ln = seg * nseg
        src = rng.randrange(0, 1024 - ln)
        dst = src if rng.random() < 0.3 else rng.randrange(1024, VD - ln)      # 30% in place
        while True:                                 # the second source must not partially overlap the destination (in-place writes would change values not yet read)
            src2 = rng.randrange(0, 1024 - ln)
            if src2 == dst or src2 + ln <= dst or src2 >= dst + ln:
                break
        x = rd(src, ln)
        cfg = dict(cfg_op=op, cfg_src=src, cfg_src2=src2, cfg_dst=dst, cfg_len=ln, cfg_seg=seg, cfg_pg=PG, cfg_pb=PB,
                   cfg_kc=0, cfg_epsk=0, cfg_sa=13, cfg_sg=14, cfg_sbase=sidx, cfg_t=0, cfg_gsh=0)
        want, wscale = [], []
        D = seg * L
        if op == 0:
            kc = int(round(math.sqrt(D) * 256))
            epsk = rng.choice([0, 1, 1000, 123456])
            sa, sg = (13, 14) if rng.random() < 0.7 else (rng.randint(8, 18), rng.randint(10, 18))
            cfg.update(cfg_kc=kc, cfg_epsk=epsk, cfg_sa=sa, cfg_sg=sg)
            g = [v for k in range(seg) for v in pm[PG + k]]
            bb = [v for k in range(seg) for v in pm[PB + k]]
            for s in range(nseg):
                want += rn_ref(x[s * D:(s + 1) * D], g, bb, kc, epsk, sa, sg)
        elif op == 1:
            for s in range(nseg):
                sc, q = rq_ref(x[s * D:(s + 1) * D])
                want += q; wscale.append(sc)
            sidx += nseg
        elif op == 2:
            t = rng.randrange(0, 300)
            cfg.update(cfg_t=t)
            hs = seg // 2
            for b in range(hs):                     # RoPE table for this D and position t
                cs = [rope_cs(t, b * L + j, D) for j in range(L)]
                dut.cs_we.value = 1; dut.cs_waddr.value = t * hs + b; dut.cs_wdata.value = pk([c for c, _ in cs])
                dut.sn_we.value = 1; dut.sn_waddr.value = t * hs + b; dut.sn_wdata.value = pk([s_ for _, s_ in cs])
                await FallingEdge(dut.clk)
                dut.cs_we.value = 0; dut.sn_we.value = 0
            for s in range(nseg):
                want += rope_row(x[s * D:(s + 1) * D], t)
        else:
            y = rd(src2, ln)
            if op == 3:
                gsh = rng.randint(0, 12)
                cfg.update(cfg_gsh=gsh)
                want = [clamp(rsr(lut[clamp(a, -128, 127) + 128] * b_, gsh), -32768, 32767) for a, b_ in zip(x, y)]
            elif op == 4:
                want = [clamp(a + b_, -32768, 32767) for a, b_ in zip(x, y)]
            else:
                want = [clamp(a, -128, 127) for a in x]
        for k, v in cfg.items():
            getattr(dut, k).value = v
        dut.start.value = 1
        await FallingEdge(dut.clk)
        dut.start.value = 0
        cyc = 1
        while not int(dut.done.value):
            await FallingEdge(dut.clk)
            cyc += 1
            assert cyc < 50 * ln + 200, f"op{oi} {NAMES[op]}: timeout"
        # ---- read back the dst area and compare
        got = []
        for k in range(ln):
            dut.vx_raddr.value = dst + k
            await FallingEdge(dut.clk)
            got += unpk(int(dut.vx_rdata.value))
        bad = sum(1 for a, b_ in zip(got, want) if a != b_)
        sbad = 0
        for s, sc in enumerate(wscale):
            dut.sc_raddr.value = cfg["cfg_sbase"] + s
            await Timer(1, "ns")
            if int(dut.sc_rdata.value) != sc:
                sbad += 1
        if bad or sbad:
            i0 = next((i for i, (a, b_) in enumerate(zip(got, want)) if a != b_), 0)
            dut._log.error(f"op{oi} {NAMES[op]} len={ln} seg={seg} wrong {bad}, scale wrong {sbad}; first #{i0}: got {got[i0]} want {want[i0]}")
        bad_total += bad + sbad
        wr(dst, want)
        ideal = 2 * ln if op in (0, 1) else (ln // 2 if op == 2 else ln)    # two passes / RoPE one beat per two cycles / element-wise one pass
        st = stats[NAMES[op]]
        st[0] += 1; st[1] += cyc; st[2] += ideal
    rep = ", ".join(f"{n} {v[0]} times {v[1]}/{v[2]} cycles" for n, v in stats.items() if v[0])
    assert bad_total == 0, f"{bad_total} not identical"
    dut._log.info(f"VU L={L} SEED={SEED}: {NOPS} operations all bit-identical; actual/ideal cycles: {rep}")
