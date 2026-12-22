"""nq_top test: x (INT16 residual rows) -> RMSNorm -> rowquant (INT8 + scale) -> INT8-weight GEMM (pass2) -> INT16, compared bit by bit with the integer reference.
Also checks each row's rowquant scale. Environment variables: NQ_R NQ_C NQ_S NQ_MB NQ_DM NQ_NOUT NQ_NBUF NQ_LAT NQ_THR NQ_WSRC"""
import math
import os
import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

from gen_rsqrt_lut import rsqrt_lut

R = int(os.environ.get("NQ_R", "4"))
C = int(os.environ.get("NQ_C", "4"))
S = int(os.environ.get("NQ_S", "2"))
MB = int(os.environ.get("NQ_MB", "2"))
DM = int(os.environ.get("NQ_DM", "16"))
NOUT = int(os.environ.get("NQ_NOUT", "8"))
NBUF = int(os.environ.get("NQ_NBUF", "3"))
LAT = int(os.environ.get("NQ_LAT", "4"))
THR = int(os.environ.get("NQ_THR", "1"))
WSRC = int(os.environ.get("NQ_WSRC", "1"))
I8 = int(os.environ.get("NQ_I8", "1"))     # R2: 0 = INT4 weights (K slice count S)
CHSH = int(os.environ.get("NQ_CHSH", "0")) # N1a: per-channel residual shift (x' = x << u in RMSNorm, u 0..7)
SK = S // 2 if I8 else S
LUT = rsqrt_lut()


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def rshift_round(p, s):
    return (((2 * p) >> s) + 1) >> 1


def pk(vals, w):
    x = 0
    for i, v in enumerate(vals):
        x |= (int(v) & ((1 << w) - 1)) << (w * i)
    return x


def s16s(v):
    r = []
    for j in range(C):
        b = (v >> (16 * j)) & 0xFFFF
        r.append(b - 65536 if b >= 32768 else b)
    return r


def rn_ref(x, g, b, kc, epsk, sa, sg, u=None):
    if u is not None:
        x = [v << uu for v, uu in zip(x, u)]      # N1a: per-channel shift
    t = sum(v * v for v in x) + epsk
    if t == 0:
        t = 1
    e = t.bit_length() - 1
    e0, h = e & 1, e >> 1
    j = ((t >> (e - 9)) if e >= 9 else (t << (9 - e))) & 511
    rp = kc * LUT[e0 * 512 + j]
    y = []
    for k in range(len(x)):
        n = clamp(rshift_round(x[k] * rp, sa + h), -(1 << 23), (1 << 23) - 1)
        y.append(clamp(rshift_round(n * g[k], sg) + b[k], -32768, 32767))
    return y


def rq_ref(y):
    m = max(max(abs(v) for v in y), 1)
    inv = (127 << 16) // m
    return m, [clamp((v * inv + 32768) >> 16, -127, 127) for v in y]


def g_ref(acc, cm, rs, s1, s2):
    m = clamp(rshift_round(int(acc) * int(cm), s1), -(1 << 23), (1 << 23) - 1)
    return clamp(rshift_round(m * int(rs), s2), -32768, 32767)


def bl(x):
    return int(x).bit_length()


@cocotb.test()
async def nq(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rng = np.random.default_rng(13)
    M = MB * R
    DB, KS, NBO = DM // C, DM // SK, NOUT // C
    assert KS >= R and DM % C == 0 and NOUT % C == 0 and DM % SK == 0
    kc = int(round(math.sqrt(DM) * 256))
    epsk = 1000
    sa, sg = 13, 14
    # ---- data
    X = []
    for m in range(M):
        kind = m % 4
        if kind == 0:
            x = [int(v) for v in rng.integers(-4000, 4000, DM)]
        elif kind == 1:
            x = [int(v) for v in rng.integers(-15, 16, DM)]
        elif kind == 2:
            x = [0] * DM
        else:
            x = [int(rng.choice([-32768, 32767, 100, -7])) for _ in range(DM)]
        X.append(x)
    G = [int(v) for v in 16384 + rng.integers(-4000, 4000, DM)]
    B = [int(v) if rng.random() < 0.5 else 0 for v in rng.integers(-300, 300, DM)]
    W = rng.integers(-128, 128, (DM, NOUT)) if I8 else rng.integers(-8, 8, (DM, NOUT))
    MUL = rng.integers(64, 300, (NBO, C))
    # ---- reference
    UCH = None
    if CHSH:
        UCH = [int(v) for v in np.random.default_rng(91).integers(0, 8, DM)]
        UCH[0] = 7; UCH[-1] = 0
    Y = [rn_ref(X[m], G, B, kc, epsk, sa, sg, UCH) for m in range(M)]
    SC, Q8 = [], []
    for m in range(M):
        sc, q = rq_ref(Y[m])
        SC.append(sc)
        Q8.append(q)
    ACC = np.array(Q8) @ W
    S1 = clamp(bl(int(np.abs(ACC).max()) * int(MUL.max())) - 14, 0, 31)
    S2 = 11
    OUT = [[g_ref(ACC[m, n], MUL[n // C, n % C], SC[m], S1, S2) for n in range(NOUT)] for m in range(M)]

    for sig in (dut.start, dut.x_we, dut.g_we, dut.b_we, dut.d_we, dut.s_we, dut.m_we, dut.o_raddr,
                dut.x_waddr, dut.x_wdata, dut.g_waddr, dut.g_wdata, dut.b_waddr, dut.b_wdata,
                dut.d_waddr, dut.d_wdata, dut.s_waddr, dut.s_wdata, dut.m_waddr, dut.m_wdata):
        sig.value = 0
    dut.cfg_mb.value = MB
    dut.cfg_db.value = DB
    dut.cfg_ks.value = KS
    dut.cfg_nbo.value = NBO
    dut.cfg_kc.value = kc
    dut.cfg_epsk.value = epsk
    dut.cfg_sa.value = sa
    dut.cfg_sg.value = sg
    dut.cfg_nq_s2.value = S2
    dut.cfg_s1.value = S1
    dut.cfg_wbase.value = 0
    dut.cfg_wsrc.value = WSRC
    if not I8:
        dut.cfg_i8.value = 0
    dut.cfg_out8.value = 0
    dut.cfg_mbase.value = 0
    dut.rst.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0
    await FallingEdge(dut.clk)

    # ---- load x / g / b
    for m in range(M):
        for bt in range(DB):
            dut.x_we.value = 1
            dut.x_waddr.value = m * DB + bt
            dut.x_wdata.value = pk(X[m][bt * C:(bt + 1) * C], 16)
            await FallingEdge(dut.clk)
    dut.x_we.value = 0
    for bt in range(DB):
        dut.g_we.value = 1; dut.g_waddr.value = bt; dut.g_wdata.value = pk(G[bt * C:(bt + 1) * C], 16)
        dut.b_we.value = 1; dut.b_waddr.value = bt; dut.b_wdata.value = pk(B[bt * C:(bt + 1) * C], 16)
        await FallingEdge(dut.clk)
    dut.g_we.value = 0
    dut.b_we.value = 0
    if CHSH:   # N1a: per-channel shift table (g write port address bit 15 = 1) + switch (bits 15, 14 = 1)
        for bt in range(DB):
            dut.g_we.value = 1; dut.g_waddr.value = 0x8000 | bt; dut.g_wdata.value = pk(UCH[bt * C:(bt + 1) * C], 16)
            await FallingEdge(dut.clk)
        dut.g_we.value = 1; dut.g_waddr.value = 0xC000; dut.g_wdata.value = 1
        await FallingEdge(dut.clk)
        dut.g_we.value = 0
    # ---- load weights W[k][n], k = kk*SK+p
    wwe, wwa, wwd = (dut.s_we, dut.s_waddr, dut.s_wdata) if WSRC else (dut.d_we, dut.d_waddr, dut.d_wdata)
    for nb in range(NBO):
        for kk in range(KS):
            nibs = []
            if I8:
                for p in range(SK):
                    for hl in range(2):
                        for j in range(C):
                            w = int(W[kk * SK + p, nb * C + j])
                            nibs.append((w >> 4) if hl == 0 else (w & 15))
            else:   # R2: INT4: nibble j of array s = W[kk*S+s][nb*C+j]
                for p in range(S):
                    for j in range(C):
                        nibs.append(int(W[kk * S + p, nb * C + j]))
            wwe.value = 1; wwa.value = nb * KS + kk; wwd.value = pk(nibs, 4)
            await FallingEdge(dut.clk)
    wwe.value = 0
    for nb in range(NBO):
        dut.m_we.value = 1; dut.m_waddr.value = nb; dut.m_wdata.value = pk(MUL[nb], 16)
        await FallingEdge(dut.clk)
    dut.m_we.value = 0
    await FallingEdge(dut.clk)

    seen = []

    async def mon():
        while True:
            await FallingEdge(dut.clk)
            if int(dut.c_rs_we.value):          # P3: with inter-row pipelining rscale is written by the back end in Q_WS, scale taken from rs_sc
                seen.append(int(dut.rs_sc.value))
    cocotb.start_soon(mon())

    dut.start.value = 1
    await FallingEdge(dut.clk)
    dut.start.value = 0
    cyc = 1
    while True:
        await FallingEdge(dut.clk)
        cyc += 1
        if int(dut.done.value):
            break
        assert cyc < 300000, f"timeout: state={int(dut.state.value)}, rows finished {len(seen)}"

    assert len(seen) == M, f"{len(seen)} scale rows recorded, should be {M}"
    for m in range(M):
        assert seen[m] == SC[m], f"row {m}: rowquant scale got {seen[m]} want {SC[m]}"
    bad = 0
    nsat = 0
    for nb in range(NBO):
        for mb in range(MB):
            for r in range(R):
                dut.o_raddr.value = (nb * MB + mb) * R + r
                await FallingEdge(dut.clk)  # osync: omem synchronous read, data available only after one rising edge following the address
                await FallingEdge(dut.clk)
                await Timer(1, "ns")
                got = s16s(int(dut.o_rdata.value))
                want = [OUT[mb * R + r][nb * C + j] for j in range(C)]
                nsat += sum(1 for x in want if x in (32767, -32768))
                if got != want:
                    bad += 1
                    if bad <= 5:
                        dut._log.error(f"block (nb={nb},mb={mb}) row {r}: got {got} want {want}")
    assert bad == 0, f"{bad} output rows not identical"
    dut._log.info(f"NQ R={R} C={C} S={S} i8={I8} chsh={CHSH} M={M} Dm={DM} Nout={NOUT} wsrc={WSRC} NBUF={NBUF} LAT={LAT} THR={THR}: "
                  f"bit-identical (scales {M} rows, outputs {M*NOUT}, saturated {nsat}), total cycles {cyc}")
