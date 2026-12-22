"""attn_block test: projection results (Q/K INT16, V INT8) -> RoPE -> per-token quantization -> write Q/K/V layouts -> QK^T -> masked softmax -> PxV,
compared bit by bit with the integer reference of the whole chain. Environment variables: BK_R BK_C BK_S BK_MB BK_D BK_N BK_NV BK_NBUF BK_LAT BK_THR BK_WSRC"""
import os
import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

from gen_exp_lut import exp_lut
from gen_rope import rope_cs

R = int(os.environ.get("BK_R", "4"))
C = int(os.environ.get("BK_C", "4"))
S = int(os.environ.get("BK_S", "2"))
MB = int(os.environ.get("BK_MB", "2"))
D = int(os.environ.get("BK_D", "16"))
N = int(os.environ.get("BK_N", "16"))
NV = int(os.environ.get("BK_NV", str(N)))
NBUF = int(os.environ.get("BK_NBUF", "3"))
LAT = int(os.environ.get("BK_LAT", "4"))
THR = int(os.environ.get("BK_THR", "1"))
WSRC = int(os.environ.get("BK_WSRC", "1"))
# R1: general mask: causal bit / always-visible prefix / query start position / masked interval [MLO, MHI); same as before when none is set
CAUSAL = int(os.environ.get("BK_CAUSAL", "0"))
NPRE = int(os.environ.get("BK_NPRE", "0"))
QOFF = int(os.environ.get("BK_QOFF", "0"))
MLO = int(os.environ.get("BK_MLO", "0"))
MHI = int(os.environ.get("BK_MHI", "0"))
AFZ = int(os.environ.get("BK_AFZ", "0"))   # R3b-2: fused softmax first pass
P14 = int(os.environ.get("BK_P14", "0"))   # N1b: 14-bit softmax probabilities (two 7-bit planes, needs S >= 4)
SK = S // 2
LUT = exp_lut()
T1, T2 = LUT[:48], LUT[48:]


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


def sm_ref(x):
    m = max(x)
    ev = []
    for v in x:
        d = m - v
        hi, lo = d >> 6, d & 63
        ev.append(0 if hi >= 48 else min(65535, (T1[hi] * T2[lo] + 32768) >> 16))
    qm = 16383 if P14 else 127
    q = [(e * qm + 32768) >> 16 for e in ev]
    Z = sum(ev)
    e = Z.bit_length() - 1
    zn = Z << (31 - e)
    return q, min((1 << 47) // zn, 65535), e


def g_ref(acc, cm, rs, s1, s2):
    m = clamp(rshift_round(int(acc) * int(cm), s1), -(1 << 23), (1 << 23) - 1)
    return clamp(rshift_round(m * int(rs), s2), -32768, 32767)


def rope_row(x, t):
    h = len(x) // 2
    y = list(x)
    for i in range(h):
        c, s = rope_cs(t, i, len(x))
        a, b = x[i], x[i + h]
        y[i] = clamp((a * c - b * s + 16384) >> 15, -32768, 32767)
        y[i + h] = clamp((b * c + a * s + 16384) >> 15, -32768, 32767)
    return y


def rq_ref(y):
    m = max(max(abs(v) for v in y), 1)
    inv = (127 << 16) // m
    return m, [clamp((v * inv + 32768) >> 16, -127, 127) for v in y]


def bl(x):
    return int(x).bit_length()


@cocotb.test()
async def blk(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rng = np.random.default_rng(17)
    M = MB * R
    DB, DBH = D // C, D // C // 2
    KS1, KS2, NB1, NB2 = D // SK, N // SK, N // C, D // C
    assert DB % 2 == 0 and KS1 >= R and KS2 >= R and C % SK == 0 and N % C == 0 and N % SK == 0
    # ---- projection results (Q/K: INT16, V: INT8)
    def proj(rows):
        out = []
        for t in range(rows):
            k = t % 4
            if k == 0:
                out.append([int(v) for v in rng.integers(-3000, 3000, D)])
            elif k == 1:
                out.append([int(v) for v in rng.integers(-40, 41, D)])
            elif k == 2:
                out.append([int(v) for v in rng.integers(-20000, 20000, D)])
            else:
                out.append([int(rng.choice([-32768, 32767, 500, -9])) for _ in range(D)])
        return out
    XQ, XK = proj(M), proj(N)
    XV = [[int(v) for v in rng.integers(-110, 111, D)] for _ in range(N)]
    # ---- pre-processing reference
    Q8, SQ, K8, SKs = [], [], [], []
    for t in range(M):
        sc, q = rq_ref(rope_row(XQ[t], t))
        SQ.append(sc); Q8.append(q)
    for t in range(N):
        sc, q = rq_ref(rope_row(XK[t], t))
        SKs.append(sc); K8.append(q)
    Q8a, K8a, V8a = np.array(Q8), np.array(K8), np.array(XV)
    # ---- stage 1
    ACC1 = Q8a @ K8a.T
    MUL1 = np.array(SKs).reshape(NB1, C)
    S1a = clamp(bl(int(np.abs(ACC1).max()) * int(MUL1.max())) - 14, 0, 31)
    mf = [[clamp(rshift_round(int(ACC1[m, n]) * int(SKs[n]), S1a), -(1 << 23), (1 << 23) - 1) for n in range(N)] for m in range(M)]
    S2Q = clamp(bl(max(abs(v) * SQ[m] for m in range(M) for v in mf[m])) - 11, 0, 31)
    def vis(m, n):
        return n < NV and not (MLO <= n < MHI) and not (CAUSAL and n >= NPRE and n > m + QOFF)
    X = [[g_ref(ACC1[m, n], SKs[n], SQ[m], S1a, S2Q) if vis(m, n) else -32768 for n in range(N)] for m in range(M)]
    P = np.zeros((M, N), dtype=int)
    ZM, ZE = [], []
    for m in range(M):
        q, zm, ze = sm_ref(X[m])
        P[m] = q; ZM.append(zm); ZE.append(ze)
    ACC2 = P @ V8a
    MUL2 = rng.integers(64, 300, (NB2, C))
    S1b = clamp(bl(int(np.abs(ACC2).max()) * int(MUL2.max())) - 15, 0, 31)
    OUT = [[g_ref(ACC2[m, d], MUL2[d // C, d % C], ZM[m], S1b, min(31, ZE[m])) for d in range(D)] for m in range(M)]

    for sig in (dut.start, dut.pm_we, dut.pm_sel, dut.pm_waddr, dut.pm_wdata, dut.h_m_we, dut.h_m_waddr, dut.h_m_wdata, dut.o_raddr):
        sig.value = 0
    dut.cfg_mtok.value = M
    dut.cfg_ntok.value = N
    dut.cfg_db.value = DB
    dut.cfg_s2q.value = S2Q
    dut.cfg_mb.value = MB
    dut.cfg_ks1.value = KS1
    dut.cfg_nb1.value = NB1
    dut.cfg_ks2.value = KS2
    dut.cfg_nb2.value = NB2
    dut.cfg_nvalid.value = NV | (CAUSAL << 15)
    if CAUSAL or NPRE or QOFF or MLO or MHI:
        dut.cfg_npre.value = NPRE; dut.cfg_qoff.value = QOFF; dut.cfg_mlo.value = MLO; dut.cfg_mhi.value = MHI
    dut.cfg_s1a.value = S1a
    dut.cfg_s1b.value = S1b
    dut.cfg_s2b.value = 0
    dut.cfg_wbase1.value = 0
    dut.cfg_wbase2.value = NB1 * KS1
    dut.cfg_mbase2.value = NB1
    dut.cfg_wsrc.value = WSRC
    if P14:
        dut.cfg_p14.value = 1
    if AFZ:
        dut.cfg_afz.value = 1
    dut.rst.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0
    await FallingEdge(dut.clk)

    async def pm(sel, addr, vals):
        dut.pm_we.value = 1; dut.pm_sel.value = sel; dut.pm_waddr.value = addr; dut.pm_wdata.value = pk(vals, 16)
        await FallingEdge(dut.clk)

    for t in range(M):
        for b in range(DB):
            await pm(0, t * DB + b, XQ[t][b * C:(b + 1) * C])
    for t in range(N):
        for b in range(DB):
            await pm(1, t * DB + b, XK[t][b * C:(b + 1) * C])
            await pm(2, t * DB + b, XV[t][b * C:(b + 1) * C])
    for t in range(max(M, N)):
        for b in range(DBH):
            cs = [rope_cs(t, b * C + j, D)[0] for j in range(C)]
            sn = [rope_cs(t, b * C + j, D)[1] for j in range(C)]
            await pm(3, t * DBH + b, cs)
            await pm(4, t * DBH + b, sn)
    dut.pm_we.value = 0
    for e in range(NB2):
        dut.h_m_we.value = 1; dut.h_m_waddr.value = NB1 + e; dut.h_m_wdata.value = pk(MUL2[e], 16)
        await FallingEdge(dut.clk)
    dut.h_m_we.value = 0
    await FallingEdge(dut.clk)

    dut.start.value = 1
    await FallingEdge(dut.clk)
    dut.start.value = 0
    cyc = 1
    while True:
        await FallingEdge(dut.clk)
        cyc += 1
        if int(dut.done.value):
            break
        assert cyc < 600000, f"timeout: bs={int(dut.bs.value)}, kv.state={int(dut.kv.state.value)}, at.state={int(dut.at.state.value)}"

    bad = 0
    nsat = 0
    for nb in range(NB2):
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
    dut._log.info(f"BLK R={R} C={C} S={S} p14={P14} {'afz=1 ' if AFZ else ''}M={M} D={D} N={N} NV={NV} wsrc={WSRC} NBUF={NBUF} LAT={LAT} THR={THR}: "
                  f"bit-identical (outputs {M*D}, saturated {nsat}), total cycles {cyc}")
