"""rmsnorm test: random rows (incl. all-zero rows, all-max rows, a single non-zero element, various magnitudes), random gain g / bias b / eps / shift configs,
rp / h / y compared bit by bit with the integer reference; also checks the relative error of rsqrt (< 1e-3).
Environment variables: RN_L (elements per cycle, default 4), RN_ROWS (rows, default 60)"""
import math
import os
import random
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

from gen_rsqrt_lut import rsqrt_lut

L = int(os.environ.get("RN_L", "4"))
NROWS = int(os.environ.get("RN_ROWS", "60"))
LUT = rsqrt_lut()


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def rshift_round(p, s):
    return (((2 * p) >> s) + 1) >> 1


def pk16(vals):
    x = 0
    for i, v in enumerate(vals):
        x |= (int(v) & 0xFFFF) << (16 * i)
    return x


def unpack16(v):
    r = []
    for i in range(L):
        b = (v >> (16 * i)) & 0xFFFF
        r.append(b - 65536 if b >= 32768 else b)
    return r


def ref_row(x, g, b, kc, epsk, sa, sg):
    ss = sum(v * v for v in x)
    t = ss + epsk
    if t == 0:
        t = 1
    e = t.bit_length() - 1
    e0 = e & 1
    h = e >> 1
    j = ((t >> (e - 9)) if e >= 9 else (t << (9 - e))) & 511
    lv = LUT[e0 * 512 + j]
    rp = kc * lv
    y = []
    for k in range(len(x)):
        n = clamp(rshift_round(x[k] * rp, sa + h), -(1 << 23), (1 << 23) - 1)
        y.append(clamp(rshift_round(n * g[k], sg) + b[k], -32768, 32767))
    return t, rp, h, y


@cocotb.test()
async def rn(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rnd = random.Random(9)
    dut.rst.value = 1
    for s in (dut.p1_valid, dut.p1_last, dut.x1, dut.p2_valid, dut.x2, dut.g2, dut.b2):
        s.value = 0
    dut.cfg_kc.value = 0; dut.cfg_epsk.value = 0; dut.cfg_sa.value = 0; dut.cfg_sg.value = 0
    dut.cfg_ln.value = 0; dut.cfg_kinv.value = 0; dut.cfg_ks.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0

    got = []

    async def monitor():
        while True:
            await FallingEdge(dut.clk)
            if int(dut.y_valid.value):
                got.append(unpack16(int(dut.y.value)))
    cocotb.start_soon(monitor())

    nel = 0
    nsat = 0
    maxerr = 0.0
    for row in range(NROWS):
        nb = rnd.randint(1, 6)
        K = L * nb
        kind = row % 6
        if kind == 0:
            x = [0] * K
        elif kind == 1:
            x = [32767] * K
        elif kind == 2:
            x = [0] * K
            x[rnd.randrange(K)] = rnd.choice([-1, 1, 5, -32768, 32767])
        else:
            bits = rnd.randint(1, 15)
            x = [rnd.randint(-(1 << bits) + 1, (1 << bits) - 1) for _ in range(K)]
        g = [rnd.randint(-8192, 16384) for _ in range(K)]
        b = [rnd.randint(-500, 500) if rnd.random() < 0.5 else 0 for _ in range(K)]
        kc = int(round(math.sqrt(K) * 256))
        epsk = rnd.choice([0, 1, 1000, 12345678])
        sa, sg = 13, 14
        if rnd.random() < 0.2:                    # a few random shifts, covering saturation
            sa, sg = rnd.randint(0, 31), rnd.randint(0, 31)
        t, rp_e, h_e, y_e = ref_row(x, g, b, kc, epsk, sa, sg)

        dut.cfg_kc.value = kc; dut.cfg_epsk.value = epsk
        dut.cfg_sa.value = sa; dut.cfg_sg.value = sg
        # first pass
        for bt in range(nb):
            dut.p1_valid.value = 1
            dut.p1_last.value = 1 if bt == nb - 1 else 0
            dut.x1.value = pk16(x[bt * L:(bt + 1) * L])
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
        rp = int(dut.rp.value)
        h = int(dut.h.value)
        assert rp == rp_e, f"row{row}: rp got {rp} want {rp_e}"
        assert h == h_e, f"row{row}: h got {h} want {h_e}"
        ideal = kc / math.sqrt(t)
        got_r = rp / 2 ** (15 + h)
        err = abs(got_r - ideal) / ideal
        maxerr = max(maxerr, err)
        assert err < 1e-3, f"row{row}: rsqrt relative error {err:.2e}"

        # second pass
        got.clear()
        for bt in range(nb):
            dut.p2_valid.value = 1
            dut.x2.value = pk16(x[bt * L:(bt + 1) * L])
            dut.g2.value = pk16(g[bt * L:(bt + 1) * L])
            dut.b2.value = pk16(b[bt * L:(bt + 1) * L])
            await FallingEdge(dut.clk)
        dut.p2_valid.value = 0
        for _ in range(8):
            await FallingEdge(dut.clk)
        flat = [v for beat in got for v in beat]
        assert flat == y_e, f"row{row}(sa={sa},sg={sg}): y not identical\n got {flat}\nwant {y_e}"
        nel += K
        nsat += sum(1 for v in y_e if v in (32767, -32768))
    dut._log.info(f"RMSNORM L={L}: {NROWS} rows, {nel} elements bit-identical ({nsat} saturated), rp / h identical, max rsqrt relative error {maxerr:.2e}")
