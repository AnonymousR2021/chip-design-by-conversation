"""outfuse3 activation-table write port test: first write the SiLU table and run a batch of random rows, then write the GELU table back and run another batch, compared bit by bit with the Python reference.
Reference (same as test_outfuse2): m = sat24(rsr(acc*mult, s1)); q = sat(rsr(m*rscale, s2)); g = LUT[q+128] (out8 and gelu_en); y = sat(g + resid).
shift1 / out8 / gelu_en / res_en are constant within a batch (in hardware they do not travel with the pipeline); the pipeline is drained between batches.
Environment variables: OF_C (must match the compile parameter), OF_SEED, OF_ROWS"""
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

from gen_lut import gelu_lut
from gen_silu_lut import silu_lut

C = int(os.environ.get("OF_C", "4"))
SEED = int(os.environ.get("OF_SEED", "1"))
ROWS = int(os.environ.get("OF_ROWS", "40"))


def rsr(p, s):
    return (((2 * p) >> s) + 1) >> 1


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def ref(acc, cm, rs, resid, s1, s2, out8, act, res, LUT):
    m = clamp(rsr(acc * cm, s1), -(1 << 23), (1 << 23) - 1)
    y = rsr(m * rs, s2)
    lo, hi = (-128, 127) if out8 else (-32768, 32767)
    q = clamp(y, lo, hi)
    g = LUT[q + 128] if (act and out8) else q
    return clamp(g + (resid if res else 0), lo, hi)


def pk(vals, w):
    r = 0
    for i, v in enumerate(vals):
        r |= (int(v) & ((1 << w) - 1)) << (w * i)
    return r


def s16(v, j):
    b = (v >> (16 * j)) & 0xFFFF
    return b - 65536 if b >= 32768 else b


async def load_lut(dut, table):
    for i, v in enumerate(table):
        dut.lut_we.value = 1; dut.lut_waddr.value = i; dut.lut_wdata.value = v & 0xFF
        await FallingEdge(dut.clk)
    dut.lut_we.value = 0


async def run_batch(dut, rng, LUT, out8, act, res, s1):
    """Sends ROWS rows (random idle cycles), collects outputs, compares with the reference. Returns (wrong rows, rows, number of distinct q values hit in the table)."""
    rows = []
    for _ in range(ROWS):
        acc = [rng.randint(-(1 << 31), (1 << 31) - 1) if rng.random() < 0.05 else rng.randint(-(1 << 22), 1 << 22) for _ in range(C)]
        cm = [rng.randint(0, 65535) if rng.random() < 0.1 else rng.randint(1, 4000) for _ in range(C)]
        rs = rng.randint(1, 65535)
        mv = [clamp(rsr(a * c, s1), -(1 << 23), (1 << 23) - 1) for a, c in zip(acc, cm)]
        big = max(abs(m * rs) for m in mv)
        s2 = clamp(big.bit_length() - (8 if out8 else 15) + rng.randint(-1, 2), 0, 31)
        resid = [rng.randint(-200, 200) if out8 else rng.randint(-32768, 32767) for _ in range(C)]
        want = [ref(acc[j], cm[j], rs, resid[j], s1, s2, out8, act, res, LUT) for j in range(C)]
        rows.append((acc, cm, rs, s2, resid, want))
    dut.shift1.value = s1; dut.out8.value = out8; dut.gelu_en.value = act; dut.res_en.value = res
    got = []

    async def mon():
        while len(got) < ROWS:
            await FallingEdge(dut.clk)
            if int(dut.valid_out.value):
                got.append([s16(int(dut.y.value), j) for j in range(C)])
    m = cocotb.start_soon(mon())
    for acc, cm, rs, s2, resid, _ in rows:
        while rng.random() < 0.3:
            dut.valid_in.value = 0
            await FallingEdge(dut.clk)
        dut.valid_in.value = 1
        dut.acc.value = pk(acc, 32); dut.mult.value = pk(cm, 16); dut.rscale.value = rs
        dut.shift2.value = s2; dut.resid.value = pk(resid, 16)
        await FallingEdge(dut.clk)
    dut.valid_in.value = 0
    for _ in range(20):
        await FallingEdge(dut.clk)
    assert len(got) == ROWS, f"only {len(got)} / {ROWS} rows received"
    bad = 0
    for i, (g, r) in enumerate(zip(got, rows)):
        if g != r[5]:
            bad += 1
            if bad <= 3:
                dut._log.error(f"row {i}: got {g} want {r[5]}")
    return bad


@cocotb.test()
async def of3lut(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rng = random.Random(SEED)
    for sig in (dut.valid_in, dut.acc, dut.mult, dut.rscale, dut.shift1, dut.shift2, dut.out8, dut.gelu_en,
                dut.res_en, dut.resid, dut.lut_we, dut.lut_waddr, dut.lut_wdata):
        sig.value = 0
    dut.rst.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0
    await FallingEdge(dut.clk)

    SL, GL = silu_lut(), gelu_lut()
    assert SL != GL
    tot = 0
    # batch: (table name, table, out8, act, res)
    plan = [("SiLU", SL, 1, 1, 0), ("SiLU", SL, 1, 1, 1), ("SiLU", SL, 0, 1, 1), ("SiLU", SL, 1, 0, 0),
            ("GELU", GL, 1, 1, 0), ("GELU", GL, 1, 1, 1), ("SiLU", SL, 1, 1, 1)]
    cur = None
    for name, tab, out8, act, res in plan:
        if cur != name:
            await load_lut(dut, tab)
            cur = name
        s1 = rng.randint(0, 12)
        bad = await run_batch(dut, rng, tab, out8, act, res, s1)
        dut._log.info(f"[{name}] out8={out8} act={act} res={res} shift1={s1}: {ROWS} rows, wrong {bad}")
        tot += bad
    assert tot == 0, f"{tot} rows not identical"
    dut._log.info(f"OF3LUT C={C} SEED={SEED}: SiLU / GELU tables switched at run time, all bit-identical")
