"""mlp_top test: x -> RMSNorm -> rowquant -> gate(GELU) / up -> GeGLU -> rowquant -> down + residual, compared bit by bit with the integer reference
(also checks each row's rowquant scale: M rows of the first section + M rows after GeGLU). INT8 weights (pass2) or INT4 weights.
Environment variables: ML_R ML_C ML_S ML_MB ML_DM ML_F ML_I8 ML_NBUF ML_LAT ML_THR ML_WSRC"""
import math
import os
import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

from gen_rsqrt_lut import rsqrt_lut
from gen_lut import gelu_lut

R = int(os.environ.get("ML_R", "4"))
C = int(os.environ.get("ML_C", "4"))
S = int(os.environ.get("ML_S", "2"))
MB = int(os.environ.get("ML_MB", "2"))
DM = int(os.environ.get("ML_DM", "16"))
F = int(os.environ.get("ML_F", "16"))
I8 = int(os.environ.get("ML_I8", "1"))
NBUF = int(os.environ.get("ML_NBUF", "3"))
LAT = int(os.environ.get("ML_LAT", "4"))
THR = int(os.environ.get("ML_THR", "1"))
WSRC = int(os.environ.get("ML_WSRC", "1"))
NG = int(os.environ.get("ML_NG", "0"))        # R1: non-gated MLP (Linear -> GELU -> Linear)
BIAS = int(os.environ.get("ML_BIAS", "0"))    # R1: all three GEMMs with per-column bias
CHSH = int(os.environ.get("ML_CHSH", "0"))    # N1a: per-channel residual shift (x' = x << u in RMSNorm, u 0..7)
VM = int(os.environ.get("ML_VM", "0"))
VWP = int(os.environ.get("ML_VW", "1"))   # R3b: vector width parameter    # R3b: vector mode (bit0 = no copy)
FBN = int(os.environ.get("ML_FBN", "0"))   # R3: MLP blocked along F, FBN column blocks per block (0 = not blocked)
L16 = int(os.environ.get("ML_L16", "0"))      # N1a: 16-bit activation table output (gate INT16, geglu 16x16)
SKE = S // 2 if I8 else S
LUT = rsqrt_lut()
GL = gelu_lut()
# N1a: 16-bit activation table: input still INT8 (real value q/16), output INT16 (real value / 4096)
GL16 = [max(-32768, min(32767, int(round(0.5 * (q / 16) * (1 + math.erf(q / 16 / math.sqrt(2))) * 4096)))) for q in range(-128, 128)] \
    if L16 else None
ST_WS = 8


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


def bl(x):
    return int(x).bit_length()


def first(acc, cm, s1):
    return clamp(rshift_round(int(acc) * int(cm), s1), -(1 << 23), (1 << 23) - 1)


def pick_s1(ACC, MUL, SC, s2, target):
    rows, cols = ACC.shape
    for s1 in range(32):
        mx = 0
        for m in range(rows):
            for n in range(cols):
                v = rshift_round(first(ACC[m, n], MUL[n // C, n % C], s1) * int(SC[m]), s2)
                mx = max(mx, abs(v))
        if mx <= target:
            return s1
    return 31


@cocotb.test()
async def mlp(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rng = np.random.default_rng(23)
    M = MB * R
    DB, NBF = DM // C, F // C
    KSM, KSF = DM // SKE, F // SKE
    assert KSM >= R and KSF >= R and DM % C == 0 and F % C == 0 and DM % SKE == 0 and F % SKE == 0
    wlo, whi = (-128, 128) if I8 else (-8, 8)
    kc = int(round(math.sqrt(DM) * 256))
    epsk, sa, sg = 1000, 13, 14
    NQS2, S2H, GSH = 11, 11, (20 if L16 else 8)
    # ---- data
    X = []
    for m in range(M):
        kind = m % 4
        if kind == 0:
            x = [int(v) for v in rng.integers(-4000, 4000, DM)]
        elif kind == 1:
            x = [int(v) for v in rng.integers(-15, 16, DM)]
        elif kind == 2:
            x = [int(v) for v in rng.integers(-30000, 30000, DM)]
        else:
            x = [int(rng.choice([-32768, 32767, 100, -7])) for _ in range(DM)]
        X.append(x)
    G = [int(v) for v in 16384 + rng.integers(-4000, 4000, DM)]
    B = [int(v) if rng.random() < 0.5 else 0 for v in rng.integers(-300, 300, DM)]
    ru = np.random.default_rng(91)
    UCH = [int(v) for v in ru.integers(0, 8, DM)] if CHSH else None
    if CHSH:
        UCH[0] = 7; UCH[-1] = 0
    WG = rng.integers(wlo, whi, (DM, F))
    WU = rng.integers(wlo, whi, (DM, F))
    WD = rng.integers(wlo, whi, (F, DM))
    MULG = rng.integers(64, 300, (NBF, C))
    MULU = rng.integers(64, 300, (NBF, C))
    MULD = rng.integers(64, 300, (DB, C))
    # R1: per-column bias (gate in the INT8 domain, up / down in the INT16 domain); all 0 when off (same as before)
    rb = np.random.default_rng(77)
    BG = rb.integers(-40, 41, F) if BIAS else np.zeros(F, dtype=int)
    BU = rb.integers(-3000, 3001, F) if BIAS else np.zeros(F, dtype=int)
    BD = rb.integers(-3000, 3001, DM) if BIAS else np.zeros(DM, dtype=int)
    # ---- reference
    SC, Q8 = [], []
    for m in range(M):
        y = rn_ref(X[m], G, B, kc, epsk, sa, sg, UCH)
        sc, q = rq_ref(y)
        SC.append(sc); Q8.append(q)
    Q8a = np.array(Q8)
    ACCG, ACCU = Q8a @ WG, Q8a @ WU
    S1G = pick_s1(ACCG, MULG, SC, NQS2, 254)
    S1U = pick_s1(ACCU, MULU, SC, NQS2, 20000)
    GQ = np.zeros((M, F), dtype=int)
    U = np.zeros((M, F), dtype=int)
    for m in range(M):
        for n in range(F):
            q = clamp(rshift_round(first(ACCG[m, n], MULG[n // C, n % C], S1G) * SC[m], NQS2) + int(BG[n]), -128, 127)
            GQ[m, n] = (GL16 if L16 else GL)[q + 128]
            U[m, n] = clamp(rshift_round(first(ACCU[m, n], MULU[n // C, n % C], S1U) * SC[m], NQS2) + int(BU[n]), -32768, 32767)
    if NG:   # R1: non-gated: h = GELU(x W + b), the other input fixed at 2^GSH in hardware
        H = [[int(GQ[m, n]) for n in range(F)] for m in range(M)]
    else:
        H = [[clamp(rshift_round(int(GQ[m, n]) * int(U[m, n]), GSH), -32768, 32767) for n in range(F)] for m in range(M)]
    SC2, Q2 = [], []
    for m in range(M):
        sc, q = rq_ref(H[m])
        SC2.append(sc); Q2.append(q)
    ACCD = np.array(Q2) @ WD
    S1D = pick_s1(ACCD, MULD, SC2, S2H, 20000)
    OUT = [[clamp(clamp(rshift_round(first(ACCD[m, n], MULD[n // C, n % C], S1D) * SC2[m], S2H) + int(BD[n]), -32768, 32767) + X[m][n], -32768, 32767)
            for n in range(DM)] for m in range(M)]
    NCH, FBE, KSFB = 1, F, KSF
    if FBN:   # R3: blocked along F: each block quantized per row separately, down partial sums (values before the stage-11 saturation) accumulated, the last block adds the residual
        NCH, FBE = NBF // FBN, FBN * C
        KSFB = FBE // SKE
        assert NBF % FBN == 0 and KSFB >= R and FBN < NBF
        SC2c, Q2c, ACCDc = [], [], []
        for c in range(NCH):
            s_, q_ = [], []
            for m in range(M):
                sc, q = rq_ref(H[m][c * FBE:(c + 1) * FBE])
                s_.append(sc); q_.append(q)
            SC2c.append(s_); Q2c.append(q_); ACCDc.append(np.array(q_) @ WD[c * FBE:(c + 1) * FBE])
        S1D = max(pick_s1(ACCDc[c], MULD, SC2c[c], S2H, 20000) for c in range(NCH))
        def part(acc, cm, rs, b):
            p = first(acc, cm, S1D) * int(rs)
            t = clamp((2 * p) >> S2H, -131076, 131076)
            return (t + 1 + 2 * int(b)) >> 1
        OUT = []
        for m in range(M):
            row = []
            for n in range(DM):
                a = 0
                for c in range(NCH):
                    a = clamp(a + part(ACCDc[c][m, n], MULD[n // C, n % C], SC2c[c][m], BD[n] if c == 0 else 0), -(1 << 23), (1 << 23) - 1)
                row.append(clamp(a + X[m][n], -32768, 32767))
            OUT.append(row)

    def wimg(W, K, N, base):
        KS = K // SKE
        res = []
        for nb in range(N // C):
            for kk in range(KS):
                nibs = []
                if I8:
                    for p in range(SKE):
                        for hl in range(2):
                            for j in range(C):
                                w = int(W[kk * SKE + p, nb * C + j])
                                nibs.append((w >> 4) if hl == 0 else (w & 15))
                else:
                    for s in range(S):
                        for j in range(C):
                            nibs.append(int(W[kk * S + s, nb * C + j]))
                res.append((base + nb * KS + kk, pk(nibs, 4)))
        return res

    WB_G = 0
    WB_U = NBF * KSM
    WB_D = 2 * NBF * KSM

    for sig in (dut.start, dut.x_we, dut.g_we, dut.b_we, dut.d_we, dut.s_we, dut.m_we, dut.o_raddr,
                dut.x_waddr, dut.x_wdata, dut.g_waddr, dut.g_wdata, dut.b_waddr, dut.b_wdata,
                dut.d_waddr, dut.d_wdata, dut.s_waddr, dut.s_wdata, dut.m_waddr, dut.m_wdata):
        sig.value = 0
    dut.cfg_mb.value = MB
    dut.cfg_db.value = DB
    dut.cfg_nbf.value = NBF
    dut.cfg_ks_m.value = KSM
    dut.cfg_ks_f.value = KSF
    dut.cfg_kc.value = kc
    dut.cfg_epsk.value = epsk
    dut.cfg_sa.value = sa
    dut.cfg_sg.value = sg
    dut.cfg_nq_s2.value = NQS2
    dut.cfg_s2h.value = S2H
    dut.cfg_gsh.value = GSH
    dut.cfg_s1g.value = S1G
    dut.cfg_s1u.value = S1U
    dut.cfg_s1d.value = S1D
    dut.cfg_wbase_g.value = WB_G
    dut.cfg_wbase_u.value = WB_U
    dut.cfg_wbase_d.value = WB_D
    dut.cfg_i8.value = I8
    dut.cfg_wsrc.value = WSRC
    dut.cfg_ng.value = NG
    if FBN:
        dut.cfg_fbn.value = FBN; dut.cfg_ks_fb.value = KSFB
    if VM:
        dut.cfg_vm.value = VM
    dut.rst.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0
    await FallingEdge(dut.clk)

    for m in range(M):
        for bt in range(DB):
            dut.x_we.value = 1; dut.x_waddr.value = m * DB + bt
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
    if L16:    # N1a: 16-bit activation table (mult write port bit 15 = 1, bit 13 = 0) + mode (bits 15:13 = 101)
        for i, v in enumerate(GL16):
            dut.m_we.value = 1; dut.m_waddr.value = 0x8000 | i; dut.m_wdata.value = v & 0xFFFF
            await FallingEdge(dut.clk)
        dut.m_we.value = 1; dut.m_waddr.value = 0xA000; dut.m_wdata.value = 1
        await FallingEdge(dut.clk)
        dut.m_we.value = 0
    wwe, wwa, wwd = (dut.s_we, dut.s_waddr, dut.s_wdata) if WSRC else (dut.d_we, dut.d_waddr, dut.d_wdata)
    wdimg = wimg(WD, F, DM, WB_D) if not FBN else sum((wimg(WD[c * FBE:(c + 1) * FBE], FBE, DM, WB_D + c * DB * KSFB) for c in range(NCH)), [])
    for (a, v) in wimg(WG, DM, F, WB_G) + wimg(WU, DM, F, WB_U) + wdimg:
        wwe.value = 1; wwa.value = a; wwd.value = v
        await FallingEdge(dut.clk)
    wwe.value = 0
    mults = list(MULG) + list(MULU) + list(MULD) + (list(MULD) if FBN else [])   # R3: second copy of the down mult when blocked (bias 0, used from block 2 on)
    for e, mm in enumerate(mults):
        dut.m_we.value = 1; dut.m_waddr.value = e; dut.m_wdata.value = pk(mm, 16)
        await FallingEdge(dut.clk)
    if BIAS:   # R1: the bias table shares addresses with the mult table, write address bit14 = 1
        biases = [BG[nb * C:(nb + 1) * C] for nb in range(NBF)] + [BU[nb * C:(nb + 1) * C] for nb in range(NBF)] + \
                 [BD[nb * C:(nb + 1) * C] for nb in range(DB)]
        for e, bb in enumerate(biases):
            dut.m_we.value = 1; dut.m_waddr.value = 0x4000 | e; dut.m_wdata.value = pk([int(v) for v in bb], 16)
            await FallingEdge(dut.clk)
    dut.m_we.value = 0
    await FallingEdge(dut.clk)

    seen = []

    async def mon():
        while True:
            await FallingEdge(dut.clk)
            if int(dut.gm_rs_we.value):        # P3: with inter-row pipelining rscale is written by the back end; R3b: written by the divider with fused H (same port)
                seen.append(int(dut.gm_rs_wdata.value))
    cocotb.start_soon(mon())

    gate_got, up_got, aw_got = {}, {}, {}

    async def mon2():
        # T1b: qbuf is SRAM, the A write is one cycle after ST_WR (dut.aw_we is the registered write enable): the (hp, cmb, ci, kk) of the previous ST_WR cycle labels this write
        prev_key = None
        while True:
            await FallingEdge(dut.clk)
            st = int(dut.state.value)
            if int(dut.aw_we.value):   # P1: wide-word A write; R3b: aw_wide = VW words per cycle
                wide = int(dut.aw_wide.value)
                v = int(dut.aw_wdw.value) if wide else int(dut.aw_data.value)
                for k in range(VWP if wide else 1):
                    bs = [((v >> (8 * (k * C + i))) & 255) for i in range(C)]
                    bs = [b - 256 if b >= 128 else b for b in bs]
                    aw_got[(int(dut.aw_hp.value), int(dut.aw_addr.value) + k, int(dut.aw_row.value))] = bs
            if int(dut.gb_we.value):          # R3b: watch the gbuf write port (correct for both copy / no-copy)
                gate_got[int(dut.gb_wa.value)] = s16s(int(dut.gb_wd.value))
            if int(dut.h1_q.value):
                up_got[(int(dut.hb_q.value), int(dut.cmb_q.value), int(dut.ci_q.value))] = s16s(int(dut.g_odata.value))
    cocotb.start_soon(mon2())

    dn_cfg, dn_mult = [], []


    wresp, snap = [], {}


    dut.start.value = 1
    await FallingEdge(dut.clk)
    dut.start.value = 0
    cyc = 1
    PROF = os.environ.get('ML_PROF') == '1'; prof = {}
    while True:
        await FallingEdge(dut.clk)
        cyc += 1
        if PROF:
            k = (int(dut.state.value), int(dut.hp.value), int(dut.gk.value))
            prof[k] = prof.get(k, 0) + 1
        if int(dut.done.value):
            break
        assert cyc < 600000, f"timeout: state={int(dut.state.value)}, hp={int(dut.hp.value)}, gk={int(dut.gk.value)}, {len(seen)} scale rows recorded"
    if PROF:
        dut._log.info("PROF " + " ".join(f"s{k[0]}h{k[1]}g{k[2]}:{v}" for k, v in sorted(prof.items())))


    nb_g = nb_u = nb_a = 0
    for ge, got in ({} if FBN else gate_got).items():
        nb_, rem = divmod(ge, MB * R)
        mb_, r_ = divmod(rem, R)
        want = [int(GQ[mb_ * R + r_][nb_ * C + j]) for j in range(C)]
        if got != want:
            nb_g += 1
            if nb_g <= 2:
                dut._log.error(f"[intermediate] gate ge={ge} got {got} want {want}")
    for (hb_, cm_, ci_), got in ([] if (NG or FBN) else up_got.items()):
        want = [int(U[cm_ * R + ci_][hb_ * C + j]) for j in range(C)]
        if got != want:
            nb_u += 1
            if nb_u <= 2:
                dut._log.error(f"[intermediate] up hb={hb_} cmb={cm_} ci={ci_} got {got} want {want}")
    for (hp_, w_, ci_), got in ({} if FBN else aw_got).items():
        cm_, bt_ = divmod(w_, NBF if hp_ else DB)
        m_ = cm_ * R + ci_
        q = Q2[m_] if hp_ else Q8[m_]
        want = [q[bt_ * C + j] for j in range(C)]
        if got != want:
            nb_a += 1
            if nb_a <= 3:
                dut._log.error(f"[intermediate] A write hp={hp_} word={w_} row={ci_} got {got} want {want}")
    dut._log.info(f"[intermediate] recorded gate {len(gate_got)} up {len(up_got)} A writes {len(aw_got)}; wrong gate {nb_g} up {nb_u} A {nb_a}")

    dut._log.info(f"[down cfg] {dn_cfg}  expected ks={KSF} mb={MB} nb={DB} nblk={MB*DB} s1={S1D} mbase={2*NBF} wbase={WB_D} res=1 out8=0")
    dut._log.info(f"[down mult] actual {[hex(v) for v in dn_mult]}")
    dut._log.info(f"[down mult] expected {[hex(pk(MULD[n], 16)) for n in range(DB)]}")

    wexp = [v for (_, v) in wimg(WD, F, DM, WB_D)]
    nw = sum(1 for a, b in zip(wresp, wexp) if a != b)
    dut._log.info(f"[down weights] received {len(wresp)} expected {len(wexp)} mismatched {nw}")
    if nw:
        i = next(i for i, (a, b) in enumerate(zip(wresp, wexp)) if a != b)
        dut._log.error(f"[down weights] first mismatch idx={i} got {hex(wresp[i])} want {hex(wexp[i])}")
    if snap:
        e_rs = sum(1 for m in range(M) if snap["rs"][m] != SC2[m])
        e_s2 = sum(1 for m in range(M) if snap["s2"][m] != S2H)
        e_rm = 0
        for nb in range(DB):
            for mb in range(MB):
                for r in range(R):
                    if snap["rm"][(nb * MB + mb) * R + r] != pk(X[mb * R + r][nb * C:(nb + 1) * C], 16):
                        e_rm += 1
        dut._log.info(f"[down storage] rsmem wrong {e_rs}, s2mem wrong {e_s2}, rmem wrong {e_rm}")
    else:
        dut._log.error("[down storage] snapshot not captured")
    if FBN:
        want_seen = list(SC)
        for c in range(NCH):
            want_seen += SC2c[c]
        if seen != want_seen:
            dut._log.error(f"blocked scales: got {seen} want {want_seen}")
        assert seen == want_seen, f"blocked: scale sequence wrong ({len(seen)} recorded, should be {len(want_seen)})"
    else:
        assert len(seen) == 2 * M, f"{len(seen)} scales recorded, should be {2*M}"
        for m in range(M):
            assert seen[m] == SC[m], f"row {m}: first-section scale got {seen[m]} want {SC[m]}"
        for m in range(M):
            assert seen[M + m] == SC2[m], f"row {m}: scale after GeGLU got {seen[M+m]} want {SC2[m]}"
    bad = 0
    nsat = 0
    for nb in range(DB):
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
    gsat = int(np.sum(np.abs(GQ) >= 127))
    dut._log.info(f"MLP R={R} C={C} S={S} fbn={FBN} {('vm=%d ' % VM) if VM else ''}{('vw=%d ' % VWP) if VWP > 1 else ''}i8={I8} ng={NG} bias={BIAS} chsh={CHSH} l16={L16} M={M} Dm={DM} F={F} wsrc={WSRC} NBUF={NBUF} LAT={LAT} THR={THR}: "
                  f"bit-identical (scales {2*M} rows, outputs {M*DM}, output saturated {nsat}, gate saturated {gsat}), total cycles {cyc}")
