"""decode_attn test: attention of 1 query token over L cached tokens, HG heads sharing K/V.
The reference directly uses g_ref / sm_ref / first from al_ref.py (same numerics as attn_top's full-layer reference), compared bit by bit.
Random: head-dim beats, token counts (incl. 1 and 200), various scales, shifts; random stalls on the K/V streams; one simulation runs DA_NCFG groups.
Environment variables: DA_DL DA_HG (must match the compile parameters), DA_SEED, DA_NCFG, DA_IDLE"""
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

from al_ref import g_ref, sm_ref, first, clamp, bl

DL = int(os.environ.get("DA_DL", "8"))
HG = int(os.environ.get("DA_HG", "2"))
SEED = int(os.environ.get("DA_SEED", "1"))
NCFG = int(os.environ.get("DA_NCFG", "10"))
IDLE = float(os.environ.get("DA_IDLE", "0.3"))
P14 = int(os.environ.get("DA_P14", "0"))   # N1b-2: 14-bit probabilities
QM = 16383 if P14 else 127
DMAX, LMAX = 256, 1024


def pk(vals, w):
    r = 0
    for i, v in enumerate(vals):
        r |= (int(v) & ((1 << w) - 1)) << (w * i)
    return r


def s16(v, j):
    b = (v >> (16 * j)) & 0xFFFF
    return b - 65536 if b >= 32768 else b


def make_cfg(rng, idx):
    NBD = rng.choice([1, 2, 3, 4])
    D = NBD * DL
    if idx == 0:
        L = 1
    else:
        L = rng.choice([rng.randint(2, 12), rng.randint(13, 60), rng.randint(13, 60), 200])
    q = [[rng.randint(-127, 127) for _ in range(D)] for _ in range(HG)]
    sq = [rng.randint(1, 32767) for _ in range(HG)]
    K = [[rng.randint(-127, 127) for _ in range(D)] for _ in range(L)]
    sk = [rng.choice([1, 32767]) if rng.random() < 0.1 else rng.randint(1, 32767) for _ in range(L)]
    V = [[rng.randint(-128, 127) for _ in range(D)] for _ in range(L)]
    m2 = [rng.randint(64, 300) if rng.random() < 0.9 else rng.randint(1, 65535) for _ in range(D)]
    acc1 = [[sum(q[h][d] * K[t][d] for d in range(D)) for t in range(L)] for h in range(HG)]
    mx1 = max(abs(a) for r in acc1 for a in r)
    s1a = clamp(bl(mx1 * max(sk)) - 14 + rng.randint(-1, 1), 0, 31)
    mxm = max(abs(first(acc1[h][t], sk[t], s1a)) * sq[h] for h in range(HG) for t in range(L))
    s2q = clamp(bl(mxm) - 11 + rng.randint(-1, 1), 0, 31)
    out, acc2s = [], []
    for h in range(HG):
        x = [g_ref(acc1[h][t], sk[t], sq[h], s1a, s2q) for t in range(L)]
        p, zm, ze = sm_ref(x, QM)
        acc2 = [sum(p[t] * V[t][d] for t in range(L)) for d in range(D)]
        acc2s.append((acc2, zm, ze))
    mx2 = max(abs(a) for a2, _, _ in acc2s for a in a2)
    s1b = clamp(bl(mx2 * max(m2)) - 15 + rng.randint(-1, 1), 0, 31)
    for acc2, zm, ze in acc2s:
        out.append([g_ref(acc2[d], m2[d], zm, s1b, min(31, ze)) for d in range(D)])
    return dict(NBD=NBD, D=D, L=L, q=q, sq=sq, K=K, sk=sk, V=V, m2=m2, s1a=s1a, s2q=s2q, s1b=s1b, out=out)


async def drive(dut, rng, vname, rname, beats):
    """beats: one {signal name: value} per beat. Driven on the falling edge, ready read 1 ns later to decide whether this beat handshakes."""
    i = 0
    while i < len(beats):
        await FallingEdge(dut.clk)
        if rng.random() < IDLE:
            getattr(dut, vname).value = 0
            continue
        getattr(dut, vname).value = 1
        for k, v in beats[i].items():
            getattr(dut, k).value = v
        await Timer(1, "ns")
        if int(getattr(dut, rname).value):
            i += 1
    await FallingEdge(dut.clk)
    getattr(dut, vname).value = 0


@cocotb.test()
async def da(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rng = random.Random(SEED)
    for sig in (dut.start, dut.q_we, dut.q_head, dut.q_addr, dut.q_data, dut.sq_we, dut.sq_head, dut.sq_data,
                dut.m2_we, dut.m2_addr, dut.m2_data, dut.k_valid, dut.k_data, dut.k_scale, dut.v_valid, dut.v_data,
                dut.cfg_nbd, dut.cfg_l, dut.cfg_s1a, dut.cfg_s2q, dut.cfg_s1b):
        sig.value = 0
    dut.rst.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0
    await FallingEdge(dut.clk)

    tot_bad = tot_out = tot_sat = 0
    for ci in range(NCFG):
        c = make_cfg(rng, ci)
        NBD, D, L = c["NBD"], c["D"], c["L"]
        for h in range(HG):
            for d in range(D):
                dut.q_we.value = 1; dut.q_head.value = h; dut.q_addr.value = d; dut.q_data.value = c["q"][h][d] & 0xFF
                await FallingEdge(dut.clk)
            dut.q_we.value = 0
            dut.sq_we.value = 1; dut.sq_head.value = h; dut.sq_data.value = c["sq"][h]
            await FallingEdge(dut.clk)
            dut.sq_we.value = 0
        for d in range(D):
            dut.m2_we.value = 1; dut.m2_addr.value = d; dut.m2_data.value = c["m2"][d]
            await FallingEdge(dut.clk)
        dut.m2_we.value = 0
        dut.cfg_nbd.value = NBD; dut.cfg_l.value = L
        if P14:
            dut.cfg_p14.value = 1
        dut.cfg_s1a.value = c["s1a"]; dut.cfg_s2q.value = c["s2q"]; dut.cfg_s1b.value = c["s1b"]
        kb = [dict(k_data=pk(c["K"][t][b * DL:(b + 1) * DL], 8), k_scale=c["sk"][t]) for t in range(L) for b in range(NBD)]
        vbt = [dict(v_data=pk(c["V"][t][b * DL:(b + 1) * DL], 8)) for t in range(L) for b in range(NBD)]
        await FallingEdge(dut.clk)
        dut.start.value = 1
        await FallingEdge(dut.clk)
        dut.start.value = 0
        cocotb.start_soon(drive(dut, rng, "k_valid", "k_ready", kb))
        cocotb.start_soon(drive(dut, rng, "v_valid", "v_ready", vbt))
        got = []
        cyc = 0
        limit = 20 * (2 * L * NBD + 60 * HG + 100)
        while True:
            await FallingEdge(dut.clk)
            cyc += 1
            if int(dut.o_valid.value):
                got.append((int(dut.o_head.value), int(dut.o_beat.value), [s16(int(dut.o_data.value), j) for j in range(DL)]))
            if int(dut.done.value):
                break
            assert cyc < limit, f"cfg{ci}: timeout (L={L} NBD={NBD}), {len(got)} beats received"
        want = [(h, b, c["out"][h][b * DL:(b + 1) * DL]) for h in range(HG) for b in range(NBD)]
        bad = 0
        if len(got) != len(want):
            dut._log.error(f"cfg{ci}: output beats {len(got)} != {len(want)}")
            bad = max(1, len(want))
        else:
            for g, w in zip(got, want):
                if g != w:
                    bad += 1
                    if bad <= 3:
                        dut._log.error(f"cfg{ci} head {w[0]} beat {w[1]}: got {g} want {w}")
        nsat = sum(1 for r in c["out"] for v in r if v in (32767, -32768))
        dut._log.info(f"cfg{ci}: L={L} D={D} HG={HG} s1a={c['s1a']} s2q={c['s2q']} s1b={c['s1b']} cycles {cyc} "
                      f"(K+V beats {2 * L * NBD}) outputs {HG * D}, saturated {nsat}, wrong beats {bad}")
        tot_bad += bad; tot_out += HG * D; tot_sat += nsat
        for _ in range(3):
            await FallingEdge(dut.clk)
    assert tot_bad == 0, f"{tot_bad} beats not identical"
    dut._log.info(f"DA DL={DL} HG={HG} SEED={SEED} p14={P14}: {NCFG} configs all bit-identical (outputs {tot_out}, saturated {tot_sat})")
