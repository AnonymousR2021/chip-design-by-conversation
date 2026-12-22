"""QK-norm test of kv_prep: one simulation runs 3 times (qkn=0, 1, 1), checking Q bytes/scales/shift2, K scales/K^T layout, V layout."""
import math
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

from al_ref import rn_ref, rope_row, rq_ref
from gen_rope import rope_cs

R = int(os.environ.get("QK_R", "4"))
C = int(os.environ.get("QK_C", "4"))
S = int(os.environ.get("QK_S", "2"))
DB = int(os.environ.get("QK_DB", "4"))
SEED = int(os.environ.get("QK_SEED", "1"))
SK = S // 2
DP = DB * C                                        # head dim after zero padding (whole beats)
D = int(os.environ.get("QK_D", str(DP)))         # P2: real head dim; when < DP the extra lanes are zero-padded (only allowed with DB = 1)
assert D == DP or DB == 1
DBH = DB // 2
RB = 1 if DB == 1 else DBH                         # words per token in the RoPE table
WBASE2 = 1 << 20


def pk16(vals):
    x = 0
    for i, v in enumerate(vals):
        x |= (int(v) & 0xFFFF) << (16 * i)
    return x


def pad(v):
    return list(v) + [0] * (DP - len(v))


def rand_row(rnd):
    return pad(rand_row0(rnd))


def rand_row0(rnd):
    k = rnd.randrange(6)
    if k == 0:
        return [0] * D
    if k == 1:
        return [rnd.choice([-32768, 32767]) for _ in range(D)]
    if k == 2:
        x = [0] * D
        x[rnd.randrange(D)] = rnd.choice([1, -3, 32767, -32768])
        return x
    bits = rnd.randint(1, 15)
    return [rnd.randint(-(1 << bits) + 1, (1 << bits) - 1) for _ in range(D)]


async def load(dut, sel, addr, vals):
    dut.pm_we.value = 1
    dut.pm_sel.value = sel
    dut.pm_waddr.value = addr
    dut.pm_wdata.value = pk16(vals)
    await FallingEdge(dut.clk)
    dut.pm_we.value = 0


@cocotb.test()
async def qkn(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rnd = random.Random(SEED)
    dut.rst.value = 1
    for s in (dut.start, dut.pm_we, dut.pm_sel, dut.pm_waddr, dut.pm_wdata,
              dut.cfg_mtok, dut.cfg_ntok, dut.cfg_db, dut.cfg_ks1, dut.cfg_ks2, dut.cfg_nb2, dut.cfg_s2q,
              dut.cfg_wsrc, dut.cfg_wbase2, dut.cfg_qkn, dut.cfg_nkc, dut.cfg_nsa,
              dut.cfg_nepsq, dut.cfg_nsgq, dut.cfg_nepsk, dut.cfg_nsgk):
        s.value = 0
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0

    A, RS, S2, M, KW, VW = {}, {}, {}, {}, {}, {}

    async def monitor():
        while True:
            await FallingEdge(dut.clk)
            assert not int(dut.a_we.value), "P1: Q rows should use the wide-word port qa_*"
            if int(dut.qa_we.value):
                v = int(dut.qa_data.value)
                for j in range(C):
                    A[(int(dut.qa_row.value), int(dut.qa_addr.value) * C + j)] = (v >> (8 * j)) & 0xFF
            if int(dut.rs_we.value):
                RS[int(dut.rs_waddr.value)] = int(dut.rs_wdata.value)
            if int(dut.s2_we.value):
                S2[int(dut.s2_waddr.value)] = int(dut.s2_wdata.value)
            if int(dut.m_we.value):
                v = int(dut.m_wdata.value)
                M[int(dut.m_waddr.value)] = [(v >> (16 * j)) & 0xFFFF for j in range(C)]
            if int(dut.s_we.value):
                a = int(dut.s_waddr.value)
                (VW if a >= WBASE2 else KW)[a] = int(dut.s_wdata.value)
    cocotb.start_soon(monitor())

    def nib(beat, idx):
        return (beat >> (idx * 4)) & 0xF

    stats = []
    for run, qk in enumerate([0, 1, 1]):
        for d in (A, RS, S2, M, KW, VW):
            d.clear()
        mtok = rnd.randint(1, 3 * R + 1)
        ntok = C * SK * rnd.randint(1, 3) if C % SK else C * rnd.randint(1, 3)
        ks1, ks2, s2q = DP // SK, ntok // SK, rnd.randint(0, 31)
        Qx = [rand_row(rnd) for _ in range(mtok)]
        Kx = [rand_row(rnd) for _ in range(ntok)]
        V8 = [[rnd.randint(-128, 127) for _ in range(DP)] for _ in range(ntok)]
        gq = pad([rnd.randint(8000, 24000) for _ in range(D)])
        gk = pad([rnd.randint(-8192, 32767) for _ in range(D)])
        nkc = int(round(math.sqrt(D) * 256))
        nsa = 13
        nepsq, nepsk = rnd.choice([0, 1, 1000, 123456]), rnd.choice([0, 1, 1000, 123456])
        nsgq, nsgk = 14, 15
        if run == 2:
            nsa, nsgq, nsgk = rnd.randint(8, 16), rnd.randint(10, 20), rnd.randint(10, 20)

        for t in range(mtok):
            for b in range(DB):
                await load(dut, 0, t * DB + b, Qx[t][b * C:(b + 1) * C])
        for t in range(ntok):
            for b in range(DB):
                await load(dut, 1, t * DB + b, Kx[t][b * C:(b + 1) * C])
                await load(dut, 2, t * DB + b, V8[t][b * C:(b + 1) * C])
        for t in range(max(mtok, ntok)):
            for b in range(RB):
                cs = [rope_cs(t, b * C + j, D) if b * C + j < D // 2 else (0, 0) for j in range(C)]
                await load(dut, 3, t * RB + b, [c for c, _ in cs])
                await load(dut, 4, t * RB + b, [s for _, s in cs])
        for b in range(DB):
            await load(dut, 5, b, gq[b * C:(b + 1) * C])
            await load(dut, 6, b, gk[b * C:(b + 1) * C])

        dut.cfg_mtok.value = mtok; dut.cfg_ntok.value = ntok; dut.cfg_db.value = DB
        dut.cfg_rh.value = D // 2
        dut.cfg_ks1.value = ks1; dut.cfg_ks2.value = ks2; dut.cfg_nb2.value = DB; dut.cfg_s2q.value = s2q
        dut.cfg_wsrc.value = 1; dut.cfg_wbase2.value = WBASE2
        dut.cfg_qkn.value = qk; dut.cfg_nkc.value = nkc; dut.cfg_nsa.value = nsa
        dut.cfg_nepsq.value = nepsq; dut.cfg_nsgq.value = nsgq; dut.cfg_nepsk.value = nepsk; dut.cfg_nsgk.value = nsgk
        dut.start.value = 1
        await FallingEdge(dut.clk)
        dut.start.value = 0
        await FallingEdge(dut.clk)
        cyc = 0
        while not int(dut.done.value):
            await FallingEdge(dut.clk)
            cyc += 1
            assert cyc < 400000, f"run{run}: done never went high"

        def prep(x, t, g, eps, sg):
            y = rn_ref(x, g, [0] * DP, nkc, eps, nsa, sg) if qk else list(x)
            return rq_ref(pad(rope_row(y[:D], t)))

        tag = f"run{run}(qkn={qk})"
        for t in range(mtok):
            sc, q8 = prep(Qx[t], t, gq, nepsq, nsgq)
            assert RS.get(t) == sc, f"{tag} Q{t}: scale got {RS.get(t)} want {sc}"
            assert S2.get(t) == s2q, f"{tag} Q{t}: shift2 got {S2.get(t)} want {s2q}"
            for e in range(DP):
                key = (t % R, (t // R) * DP + e)
                want = q8[e] & 0xFF
                assert A.get(key) == want, f"{tag} Q{t} element {e}: got {A.get(key)} want {want}"
        K8 = []
        for t in range(ntok):
            sc, k8 = prep(Kx[t], t, gk, nepsk, nsgk)
            K8.append(k8)
            got = M.get(t // C, [None] * C)[t % C]
            assert got == sc, f"{tag} K{t}: scale got {got} want {sc}"
        for nb in range(ntok // C):
            for wk in range(ks1):
                beat = KW.get(nb * ks1 + wk)
                assert beat is not None, f"{tag} K^T address {nb * ks1 + wk} not written"
                for gp in range(SK):
                    for gj in range(C):
                        byte = (nib(beat, (gp * 2) * C + gj) << 4) | nib(beat, (gp * 2 + 1) * C + gj)
                        want = K8[nb * C + gj][wk * SK + gp] & 0xFF   # P1: linear K-dim order
                        assert byte == want, f"{tag} K^T nb={nb} wk={wk} gp={gp} j={gj}: got {byte} want {want}"
        for nb in range(DB):
            for g in range(ntok // SK):
                beat = VW.get(WBASE2 + nb * ks2 + g)
                assert beat is not None, f"{tag} V address {nb * ks2 + g} not written"
                for gp in range(SK):
                    for gj in range(C):
                        byte = (nib(beat, (gp * 2) * C + gj) << 4) | nib(beat, (gp * 2 + 1) * C + gj)
                        want = V8[g * SK + gp][nb * C + gj] & 0xFF
                        assert byte == want, f"{tag} V nb={nb} g={g} gp={gp} j={gj}: got {byte} want {want}"
        stats.append(f"run{run} qkn={qk} Q{mtok}/K{ntok} {cyc} cycles")
    dut._log.info(f"QKNORM R={R} C={C} S={S} D={D}: " + ", ".join(stats) + " all bit-identical (Q bytes/scales, K^T/scales, V)")
