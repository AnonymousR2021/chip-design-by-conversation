"""N1a: rmsnorm per-channel shift (cfg_chsh=1, u random 0..7; from N1a-2 on only for RMS mode) + LayerNorm / RMS mode test, rewritten from test_ln.py.
Original notes: LayerNorm-mode test of rmsnorm: LN rows and RMS rows alternate randomly (cfg_ln switched within one simulation),
rp / h / y compared bit by bit with the integer reference. LN rows deliberately include "large mean + small variation" (the case LayerNorm really has to handle), constant rows, single-element rows etc.
Environment variables: RN_L (elements per cycle), RN_ROWS, RN_SEED"""
import math
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

from gen_rsqrt_lut import rsqrt_lut

L = int(os.environ.get("RN_L", "4"))
NROWS = int(os.environ.get("RN_ROWS", "80"))
SEED = int(os.environ.get("RN_SEED", "3"))
LUT = rsqrt_lut()


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def rsr(p, s):
    return (((2 * p) >> s) + 1) >> 1


def pk16(vals):
    x = 0
    for i, v in enumerate(vals):
        x |= (int(v) & 0xFFFF) << (16 * i)
    return x


def pk3(vals):
    x = 0
    for i, v in enumerate(vals):
        x |= (int(v) & 7) << (3 * i)
    return x


def unpack16(v):
    r = []
    for i in range(L):
        b = (v >> (16 * i)) & 0xFFFF
        r.append(b - 65536 if b >= 32768 else b)
    return r


def ref_row(x, g, b, kc, epsk, sa, sg, ln, kinv, ks, u):
    """N1a-2: per-channel shift only for RMS mode (u treated as 0 for LN); second pass n = rsr(x * rp, max(sa + h - u, 0)) (= rsr(x' * rp, sa + h) when sa + h >= u)."""
    if ln:
        u = [0] * len(x)
        S = sum(x)
        mu = clamp(rsr(S * kinv, ks), -32768, 32767)
        xc = [v - mu for v in x]
    else:
        mu = 0
        xc = list(x)
    t = sum((v * v) << (2 * uu) for v, uu in zip(xc, u)) + epsk
    if t == 0:
        t = 1
    e = t.bit_length() - 1
    e0, h = e & 1, e >> 1
    j = ((t >> (e - 9)) if e >= 9 else (t << (9 - e))) & 511
    rp = kc * LUT[e0 * 512 + j]
    y = []
    for k in range(len(x)):
        n = clamp(rsr(xc[k] * rp, max(sa + h - u[k], 0)), -(1 << 23), (1 << 23) - 1)
        y.append(clamp(rsr(n * g[k], sg) + b[k], -32768, 32767))
    return t, rp, h, y, mu


def make_x(rnd, K, ln):
    kind = rnd.randrange(8)
    if kind == 0:
        return [rnd.choice([0, 1234, -32768, 32767])] * K           # constant row (should be close to 0 after LN)
    if kind == 1:
        base = rnd.randint(-30000, 30000)
        return [clamp(base + rnd.randint(-20, 20), -32768, 32767) for _ in range(K)]   # large mean + small variation
    if kind == 2:
        x = [0] * K
        x[rnd.randrange(K)] = rnd.choice([-1, 1, 5, -32768, 32767])
        return x
    if kind == 3:
        return [rnd.choice([-32768, 32767]) for _ in range(K)]
    bits = rnd.randint(1, 15)
    off = rnd.randint(-5000, 5000) if ln else 0
    return [clamp(off + rnd.randint(-(1 << bits) + 1, (1 << bits) - 1), -32768, 32767) for _ in range(K)]


@cocotb.test()
async def ln(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rnd = random.Random(SEED)
    dut.rst.value = 1
    for s in (dut.p1_valid, dut.p1_last, dut.x1, dut.p2_valid, dut.x2, dut.g2, dut.b2,
              dut.cfg_kc, dut.cfg_epsk, dut.cfg_sa, dut.cfg_sg, dut.cfg_ln, dut.cfg_kinv, dut.cfg_ks, dut.u1, dut.u2):
        s.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.cfg_chsh.value = 1
    dut.rst.value = 0

    got = []

    async def monitor():
        while True:
            await FallingEdge(dut.clk)
            if int(dut.y_valid.value):
                got.append(unpack16(int(dut.y.value)))
    cocotb.start_soon(monitor())

    nel = {0: 0, 1: 0}
    nrow = {0: 0, 1: 0}
    nsat = 0
    for row in range(NROWS):
        lnm = 1 if rnd.random() < 0.6 else 0
        nb = rnd.randint(1, 6)
        K = L * nb
        x = make_x(rnd, K, lnm)
        g = [rnd.randint(-8192, 16384) for _ in range(K)]
        b = [rnd.randint(-500, 500) if rnd.random() < 0.5 else 0 for _ in range(K)]
        kc = int(round(math.sqrt(K) * 256))
        epsk = rnd.choice([0, 1, 1000, 12345678])
        ks = 30 if rnd.random() < 0.8 else rnd.randint(0, 40)
        kinv = min((1 << 32) - 1, int(round((1 << ks) / K))) if rnd.random() < 0.9 else rnd.randint(0, (1 << 32) - 1)
        sa, sg = 13, 14
        if rnd.random() < 0.2:
            sa, sg = rnd.randint(0, 31), rnd.randint(0, 31)
        umode = rnd.randrange(4)
        if umode == 0:
            u = [0] * K
        elif umode == 1:
            u = [7] * K
        else:
            u = [rnd.randint(0, 7) for _ in range(K)]
        t, rp_e, h_e, y_e, mu = ref_row(x, g, b, kc, epsk, sa, sg, lnm, kinv, ks, u)

        dut.cfg_kc.value = kc; dut.cfg_epsk.value = epsk; dut.cfg_sa.value = sa; dut.cfg_sg.value = sg
        dut.cfg_ln.value = lnm; dut.cfg_kinv.value = kinv; dut.cfg_ks.value = ks
        for bt in range(nb):
            dut.p1_valid.value = 1
            dut.p1_last.value = 1 if bt == nb - 1 else 0
            dut.x1.value = pk16(x[bt * L:(bt + 1) * L])
            dut.u1.value = pk3(u[bt * L:(bt + 1) * L])
            await FallingEdge(dut.clk)
        dut.p1_valid.value = 0
        dut.p1_last.value = 0
        ok = False
        for _ in range(100):
            if int(dut.ready.value):
                ok = True
                break
            await FallingEdge(dut.clk)
        assert ok, f"row{row}: ready never went high"
        rp, h = int(dut.rp.value), int(dut.h.value)
        assert rp == rp_e and h == h_e, f"row{row}(ln={lnm}, mu={mu}): rp/h got {rp}/{h} want {rp_e}/{h_e}"

        got.clear()
        for _ in range(2):                       # PIPE=1: the second pass starts at least 2 cycles after ready (rp one copy per lane, stored only at f5)
            await FallingEdge(dut.clk)
        for bt in range(nb):
            dut.p2_valid.value = 1
            dut.x2.value = pk16(x[bt * L:(bt + 1) * L])
            dut.g2.value = pk16(g[bt * L:(bt + 1) * L])
            dut.b2.value = pk16(b[bt * L:(bt + 1) * L])
            dut.u2.value = pk3(u[bt * L:(bt + 1) * L])
            await FallingEdge(dut.clk)
        dut.p2_valid.value = 0
        for _ in range(8):
            await FallingEdge(dut.clk)
        flat = [v for beat in got for v in beat]
        assert flat == y_e, f"row{row}(ln={lnm}, mu={mu}, sa={sa}, sg={sg}): y not identical\n got {flat}\nwant {y_e}"
        nel[lnm] += K; nrow[lnm] += 1
        nsat += sum(1 for v in y_e if v in (32767, -32768))
    dut._log.info(f"RNCH L={L}: LN {nrow[1]} rows / {nel[1]} elements, RMS {nrow[0]} rows / {nel[0]} elements, all bit-identical ({nsat} saturated), rp / h identical")
