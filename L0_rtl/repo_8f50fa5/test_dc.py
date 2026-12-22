"""Decode step 3 test: dec_core runs a full Qwen3 decode layer (RMSNorm, GQA, QK-norm, RoPE, SwiGLU) for DC_NTOK consecutive tokens,
compared bit by bit with dec_ref.decode_layer. The KV cache starts with DC_T0 random history tokens; afterwards each token is appended by the chip itself (KVW command),
and the next token's attention reads it, so the KV write is checked in a closed loop too.
The shifts of each stage are chosen from the data on the first token (dec_ref's cal mode) and fixed afterwards.
Each command records actual cycles / ideal cycles (ideal = number of storage beats the command must read, DRAM one beat every THR cycles), summarized for the whole layer at the end.
Environment variables: DC_C DC_HG DC_LAT DC_THR (must match the compile parameters), DC_SEED, DC_DM DC_H DC_D DC_F DC_QKN, DC_T0, DC_NTOK, DC_NOISE, DC_WSRC"""
import math
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

from dec_ref import decode_layer
from gen_rope import rope_cs

C = int(os.environ.get("DC_C", "4"))
HG = int(os.environ.get("DC_HG", "2"))
LAT = int(os.environ.get("DC_LAT", "4"))
THR = int(os.environ.get("DC_THR", "1"))
SEED = int(os.environ.get("DC_SEED", "1"))
DM = int(os.environ.get("DC_DM", "32"))
H = int(os.environ.get("DC_H", "4"))
D = int(os.environ.get("DC_D", "8"))
F = int(os.environ.get("DC_F", "48"))
QKN = int(os.environ.get("DC_QKN", "1"))
T0 = int(os.environ.get("DC_T0", "5"))
NTOK = int(os.environ.get("DC_NTOK", "3"))
NOISE = float(os.environ.get("DC_NOISE", "0.0"))
N1 = int(os.environ.get("DC_N1", "0"))   # N1b-2: per-channel residual shift + 16-bit activation table + 14-bit probabilities (A[33] mode, A[34] u table base)
WSRC = int(os.environ.get("DC_WSRC", "-1"))         # where the weights go: -1 random, 0 DRAM, 1 SRAM
S = 2
BW = S * C * 4
SPB = 4 // S
SPT = BW // 16
HKV = H // HG
NBD = D // C
TMAX = T0 + NTOK
assert H % HG == 0 and D % (2 * C) == 0 and DM % C == 0 and F % C == 0, "dimension requirements: H % HG == 0, D % 2C == 0, DM / F multiples of C"

# parameter register numbers (same as dec_core.v)
A_SRC, A_SRC2, A_DST, A_LEN, A_SEG, A_PG, A_PB, A_KC, A_EPSK, A_SA, A_SG, A_SBASE, A_T, A_GSH, A_VOP = range(15)
A_K, A_NT, A_WBASE, A_MBASE, A_WSRC, A_INT8, A_S1, A_S2, A_SIDX = range(15, 24)
A_KBASE, A_KSBASE, A_VBASE, A_NBD, A_S1A, A_S2Q, A_S1B, A_M2 = range(24, 32)
A_MODE, A_PU = 33, 34
MODE_BASE = (N1 << 1) | (N1 << 2)
PU = 0
OP_VEC, OP_GEMV, OP_KVW, OP_DATTN = 1, 2, 3, 4
V_RMS, V_Q, V_ROPE, V_ACT, V_ADD, V_SAT8 = range(6)


def pk(vals, w):
    r = 0
    for i, v in enumerate(vals):
        r |= (int(v) & ((1 << w) - 1)) << (w * i)
    return r


def s16(v, j):
    b = (v >> (16 * j)) & 0xFFFF
    return b - 65536 if b >= 32768 else b


def wimg(W, K, N, i8):
    """GEMM weight layout (same as test_gvm.wimg, S = 2)"""
    kp = S // 2 if i8 else S
    out = []
    for nb in range(N // C):
        for kk in range(K // kp):
            nibs = []
            if i8:
                for p in range(kp):
                    for hl in range(2):
                        for j in range(C):
                            w = W[kk * kp + p][nb * C + j]
                            nibs.append((w >> 4) if hl == 0 else (w & 15))
            else:
                for s in range(S):
                    for j in range(C):
                        nibs.append(W[kk * S + s][nb * C + j])
            out.append(pk(nibs, 4))
    return out


def make_layer(rng):
    """Random one-layer parameters (dec_ref format); s1 of each stage etc. chosen by cal on the first token"""
    def mat(k, n, i8):
        lo, hi = (-128, 127) if i8 else (-8, 7)
        return [[rng.randint(lo, hi) for _ in range(n)] for _ in range(k)]

    def mul(n):
        return [rng.randint(64, 300) if rng.random() < 0.95 else rng.randint(1, 1000) for _ in range(n)]

    def gain(n):
        return [16384 + rng.randint(-4000, 4000) for _ in range(n)]

    def bias(n):
        return [rng.randint(-300, 300) if rng.random() < 0.5 else 0 for _ in range(n)]
    I8 = {k: rng.random() < 0.5 for k in ("Q", "K", "V", "O", "G", "U", "D")}
    L = dict(H=H, HKV=HKV, D=D, qkn=bool(QKN), G1=gain(DM), B1=bias(DM), kc=int(round(math.sqrt(DM) * 256)), epsk=1000, sa=13, sg=14,
             WQ=mat(DM, H * D, I8["Q"]), WK=mat(DM, HKV * D, I8["K"]), WV=mat(DM, HKV * D, I8["V"]), WO=mat(H * D, DM, I8["O"]),
             MULQ=mul(H * D), MULK=mul(HKV * D), MULV=mul(HKV * D), MULO=mul(DM),
             S1Q=0, S1K=0, S1V=0, NQS2=11, S1a=0, S2Q=0, S1b=0, M2=[mul(D) for _ in range(HKV)], S1O=0, S2O=11,
             GQN=gain(D), GKN=gain(D), kcd=int(round(math.sqrt(D) * 256)), epsq=1000, epsk2=1000, nsa=13, nsgq=14, nsgk=14,
             G2=gain(DM), B2=bias(DM), WG=mat(DM, F, I8["G"]), WU=mat(DM, F, I8["U"]), WD=mat(F, DM, I8["D"]),
             MULG=mul(F), MULU=mul(F), MULD=mul(DM), S1G=0, S1U=0, S1D=0, MNQS2=11, S2H=11, GSH=8,
             LUT=[rng.randint(-128, 127) for _ in range(256)])
    if N1:
        L["U"] = [rng.randint(0, 7) for _ in range(DM)]
        L["U"][0] = 7
        L["P14"] = True
        L["LUT"] = [max(-32768, min(32767, int(round(0.5 * (q / 16) * (1 + math.erf(q / 16 / math.sqrt(2))) * 4096)))) for q in range(-128, 128)]
        L["GSH"] = 20
    return L, I8


def rand_x(rng, kind):
    if kind == 0:
        return [rng.randint(-4000, 4000) for _ in range(DM)]
    if kind == 1:
        return [rng.randint(-15, 15) for _ in range(DM)]
    if kind == 2:
        return [rng.randint(-30000, 30000) for _ in range(DM)]
    return [rng.choice([-32768, 32767, 100, -7]) for _ in range(DM)]


@cocotb.test()
async def dc(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rng = random.Random(SEED)
    for sig in (dut.dw_we, dut.dw_addr, dut.dw_data, dut.sw_we, dut.sw_addr, dut.sw_data, dut.n_v, dut.n_src, dut.n_addr,
                dut.hv_we, dut.hv_waddr, dut.hv_wdata, dut.hv_raddr, dut.pm_we, dut.pm_waddr, dut.pm_wdata,
                dut.cs_we, dut.cs_waddr, dut.cs_wdata, dut.sn_we, dut.sn_waddr, dut.sn_wdata, dut.lut_we, dut.lut_waddr, dut.lut_wdata,
                dut.hs_raddr, dut.a_we, dut.a_idx, dut.a_data, dut.cmd_v, dut.cmd_op):
        sig.value = 0
    dut.rst.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0
    await FallingEdge(dut.clk)

    noise = {"on": False, "n": 0}
    nrng = random.Random(SEED + 7777)               # separate random numbers for noise, model data independent of timing

    async def noise_drv():
        """Channel 0: random read requests (storage switched only when no requests are outstanding)"""
        pend, src = 0, 0
        while True:
            await FallingEdge(dut.clk)
            pend -= int(dut.n_rs_v.value)
            if pend == 0 and nrng.random() < 0.05:
                src ^= 1
            v = 1 if (noise["on"] and nrng.random() < NOISE) else 0
            dut.n_v.value = v; dut.n_src.value = src; dut.n_addr.value = nrng.randrange(4096)
            await Timer(1, "ns")
            if v and int(dut.n_ready.value):
                pend += 1
                noise["n"] += 1
    cocotb.start_soon(noise_drv())

    async def wr(we, wa, wd, items):
        for a, v in items:
            we.value = 1; wa.value = a; wd.value = v
            await FallingEdge(dut.clk)
        we.value = 0

    # ---------------- model and storage layout ----------------
    L, I8 = make_layer(rng)
    dptr = {"d": 64, "s": 64}

    def alloc(mem, n):
        a = dptr[mem]
        dptr[mem] += n + 8
        return a
    W = {}
    for nm, k, n in (("Q", DM, H * D), ("K", DM, HKV * D), ("V", DM, HKV * D), ("O", H * D, DM), ("G", DM, F), ("U", DM, F), ("D", F, DM)):
        img = wimg(L["W" + nm], k, n, I8[nm])
        wsrc = rng.randrange(2) if WSRC < 0 else WSRC
        wb = alloc("s" if wsrc else "d", len(img))
        mb_items = []
        mults = L["MUL" + nm]
        for t in range(n // C):
            e = pk(mults[t * C:(t + 1) * C], 16)
            mb_items += [(e >> (i * BW)) & ((1 << BW) - 1) for i in range(SPB)]
        mb = alloc("d", len(mb_items))
        W[nm] = dict(K=k, N=n, i8=I8[nm], wsrc=wsrc, wb=wb, mb=mb, wbeats=len(img), mbeats=len(mb_items))
        if wsrc:
            await wr(dut.sw_we, dut.sw_addr, dut.sw_data, [(wb + i, b) for i, b in enumerate(img)])
        else:
            await wr(dut.dw_we, dut.dw_addr, dut.dw_data, [(wb + i, b) for i, b in enumerate(img)])
        await wr(dut.dw_we, dut.dw_addr, dut.dw_data, [(mb + i, b) for i, b in enumerate(mb_items)])
    # KV cache: one area per KV head, starting with T0 random history tokens
    cache = dict(K8=[[] for _ in range(HKV)], SK=[[] for _ in range(HKV)], V8=[[] for _ in range(HKV)])
    KV = []
    for j in range(HKV):
        kb = alloc("d", TMAX * NBD); vb = alloc("d", TMAX * NBD); ksb = alloc("d", (TMAX + SPT - 1) // SPT)
        KV.append((kb, ksb, vb))
        for tt in range(T0):
            k8 = [rng.randint(-127, 127) for _ in range(D)]
            v8 = [rng.randint(-128, 127) for _ in range(D)]
            cache["K8"][j].append(k8); cache["V8"][j].append(v8)
            cache["SK"][j].append(rng.choice([1, 32767]) if rng.random() < 0.1 else rng.randint(1, 32767))
        items = [(kb + tt * NBD + b, pk(cache["K8"][j][tt][b * C:(b + 1) * C], 8)) for tt in range(T0) for b in range(NBD)]
        items += [(vb + tt * NBD + b, pk(cache["V8"][j][tt][b * C:(b + 1) * C], 8)) for tt in range(T0) for b in range(NBD)]
        for q in range((T0 + SPT - 1) // SPT):
            items.append((ksb + q, pk([cache["SK"][j][tt] for tt in range(q * SPT, min(T0, (q + 1) * SPT))], 16)))
        await wr(dut.dw_we, dut.dw_addr, dut.dw_data, items)
    assert dptr["d"] < 65536 and dptr["s"] < 16384, "not enough storage"
    # vmem layout (beats)
    NB, NQ, NK, NF = DM // C, H * D // C, HKV * D // C, F // C
    vptr = [0]

    def valloc(n, par=None):
        # Area V1c: vmem split into two banks by address parity; the two sources of element-wise operations (residual add, SwiGLU) must be at addresses of different parity for full speed
        a = vptr[0]
        if par is not None and a % 2 != par:
            a += 1
        vptr[0] = a + n + 2
        return a
    VX, VXN, VX8, VQ, VK, VV, VQ8, VK8, VO, VO8, VOP, VX1, VXN2, VH8, VG, VU, VHH, VA8, VDN, VX2 = \
        [valloc(n, p) for n, p in zip((NB, NB, NB, NQ, NK, NK, NQ, NK, NQ, NQ, NB, NB, NB, NB, NF, NF, NF, NF, NB, NB),
                                      (0, None, None, None, None, None, None, None, None, None, 1, 0, None, None, 0, 1, None, None, 1, None))]
    VM2 = valloc(HKV * NBD)
    for j in range(HKV):
        await wr(dut.hv_we, dut.hv_waddr, dut.hv_wdata, [(VM2 + j * NBD + b, pk(L["M2"][j][b * C:(b + 1) * C], 16)) for b in range(NBD)])
    # pmem: gains / biases of the two RMSNorms, QK-norm gains, zero bias
    PG1, PB1, PG2, PB2 = 0, NB, 2 * NB, 3 * NB
    PGQ, PGK, PZ = 4 * NB, 4 * NB + NBD, 4 * NB + 2 * NBD
    pm = []
    for base, vals in ((PG1, L["G1"]), (PB1, L["B1"]), (PG2, L["G2"]), (PB2, L["B2"]), (PGQ, L["GQN"]), (PGK, L["GKN"]), (PZ, [0] * D)):
        pm += [(base + b, pk(vals[b * C:(b + 1) * C], 16)) for b in range(len(vals) // C)]
    if N1:   # u table (pm write port address bit 15 = 1)
        pm += [(0x8000 | (PU + b), pk(L["U"][b * C:(b + 1) * C], 16)) for b in range(NB)]
    await wr(dut.pm_we, dut.pm_waddr, dut.pm_wdata, pm)
    await wr(dut.lut_we, dut.lut_waddr, dut.lut_wdata, [(i, L["LUT"][i] & 0xFFFF) for i in range(256)])
    # sfile indices
    SF_X, SF_Q, SF_K = 0, 1, 1 + H
    SF_O, SF_2, SF_3 = 1 + H + HKV, 2 + H + HKV, 3 + H + HKV

    # ---------------- commands ----------------
    stats = {}

    async def cmd(op, args, name, ideal):
        args = dict(args)
        args.setdefault(A_MODE, MODE_BASE)
        for k, v in args.items():
            dut.a_we.value = 1; dut.a_idx.value = k; dut.a_data.value = int(v) & 0xFFFFFFFF
            await FallingEdge(dut.clk)
        dut.a_we.value = 0
        dut.cmd_v.value = 1; dut.cmd_op.value = op
        await FallingEdge(dut.clk)
        dut.cmd_v.value = 0
        cyc = 1
        while not int(dut.done.value):
            await FallingEdge(dut.clk)
            cyc += 1
            assert cyc < 200 * (ideal + 50) * THR, f"{name}: timeout"
        st = stats.setdefault(name.split()[0], [0, 0, 0])
        st[0] += 1; st[1] += cyc; st[2] += ideal

    def vec(vop, src, dst, ln, seg=None, src2=0, chsh=0, **kw):
        a = {A_VOP: vop, A_SRC: src, A_SRC2: src2, A_DST: dst, A_LEN: ln, A_SEG: seg or ln}
        if chsh:
            a[A_MODE] = MODE_BASE | 1; a[A_PU] = PU
        names = dict(pg=A_PG, pb=A_PB, kc=A_KC, epsk=A_EPSK, sa=A_SA, sg=A_SG, sbase=A_SBASE, t=A_T, gsh=A_GSH)
        for k, v in kw.items():
            a[names[k]] = v
        ideal = 2 * ln if vop in (V_RMS, V_Q) else (ln // 2 if vop == V_ROPE else ln)
        return cmd(OP_VEC, a, "VEC " + ["RMS", "QUANT", "ROPE", "ACT", "ADD", "SAT8"][vop], ideal)

    def gemv(nm, src, dst, sidx, s1, s2):
        w = W[nm]
        ideal = max(THR * (w["mbeats"] + (0 if w["wsrc"] else w["wbeats"])), w["wbeats"] if w["wsrc"] else 0)
        return cmd(OP_GEMV, {A_SRC: src, A_DST: dst, A_K: w["K"], A_NT: w["N"] // C, A_WBASE: w["wb"], A_MBASE: w["mb"],
                             A_WSRC: w["wsrc"], A_INT8: int(w["i8"]), A_S1: s1, A_S2: s2, A_SIDX: sidx}, "GEMV " + nm, ideal)

    async def rd_vmem(base, n):
        out = []
        for b in range(n):
            dut.hv_raddr.value = base + b
            await FallingEdge(dut.clk)
            out += [s16(int(dut.hv_rdata.value), j) for j in range(C)]
        return out

    async def rd_sf(i):
        dut.hs_raddr.value = i
        await Timer(1, "ns")
        v = int(dut.hs_rdata.value)
        await FallingEdge(dut.clk)                   # back to the falling edge; otherwise after several reads in a row it crosses a rising edge and the first cycle of the next rd_vmem reads the old address
        return v

    tot_bad = 0
    tok_cyc = []
    for ti in range(NTOK):
        t = T0 + ti
        x = rand_x(rng, ti % 4)
        x2, tr = decode_layer(L, cache, x, t, cal=(ti == 0))     # reference (cache gets this token appended); shifts chosen on the first token
        # this token's input and RoPE table
        await wr(dut.hv_we, dut.hv_waddr, dut.hv_wdata, [(VX + b, pk(x[b * C:(b + 1) * C], 16)) for b in range(NB)])
        hs = NBD // 2
        for b in range(hs):
            cs = [rope_cs(t, b * C + j, D) for j in range(C)]
            dut.cs_we.value = 1; dut.cs_waddr.value = t * hs + b; dut.cs_wdata.value = pk([c for c, _ in cs], 16)
            dut.sn_we.value = 1; dut.sn_waddr.value = t * hs + b; dut.sn_wdata.value = pk([s_ for _, s_ in cs], 16)
            await FallingEdge(dut.clk)
        dut.cs_we.value = 0; dut.sn_we.value = 0
        await FallingEdge(dut.clk)
        noise["on"] = True
        c0 = sum(v[1] for v in stats.values())
        # ---- attention sublayer
        await vec(V_RMS, VX, VXN, NB, pg=PG1, pb=PB1, kc=L["kc"], epsk=L["epsk"], sa=L["sa"], sg=L["sg"], chsh=N1)
        await vec(V_Q, VXN, VX8, NB, sbase=SF_X)
        await gemv("Q", VX8, VQ, SF_X, L["S1Q"], L["NQS2"])
        await gemv("K", VX8, VK, SF_X, L["S1K"], L["NQS2"])
        await gemv("V", VX8, VV, SF_X, L["S1V"], L["NQS2"])
        await vec(V_SAT8, VV, VV, NK)
        if QKN:
            await vec(V_RMS, VQ, VQ, NQ, NBD, pg=PGQ, pb=PZ, kc=L["kcd"], epsk=L["epsq"], sa=L["nsa"], sg=L["nsgq"])
            await vec(V_RMS, VK, VK, NK, NBD, pg=PGK, pb=PZ, kc=L["kcd"], epsk=L["epsk2"], sa=L["nsa"], sg=L["nsgk"])
        await vec(V_ROPE, VQ, VQ, NQ, NBD, t=t)
        await vec(V_ROPE, VK, VK, NK, NBD, t=t)
        await vec(V_Q, VQ, VQ8, NQ, NBD, sbase=SF_Q)
        await vec(V_Q, VK, VK8, NK, NBD, sbase=SF_K)
        for j in range(HKV):
            kb, ksb, vb = KV[j]
            await cmd(OP_KVW, {A_SRC: VK8 + j * NBD, A_SRC2: VV + j * NBD, A_T: t, A_SIDX: SF_K + j,
                               A_KBASE: kb, A_KSBASE: ksb, A_VBASE: vb, A_NBD: NBD}, "KVW", THR * (2 * NBD + 2))
        for j in range(HKV):
            kb, ksb, vb = KV[j]
            ln = t + 1
            await cmd(OP_DATTN, {A_SRC: VQ8 + j * HG * NBD, A_DST: VO + j * HG * NBD, A_LEN: ln, A_SIDX: SF_Q + j * HG, A_M2: VM2 + j * NBD,
                                 A_KBASE: kb, A_KSBASE: ksb, A_VBASE: vb, A_NBD: NBD,
                                 A_S1A: L["S1a"], A_S2Q: L["S2Q"], A_S1B: L["S1b"]}, "DATTN", THR * (2 * ln * NBD + (ln + SPT - 1) // SPT))
        await vec(V_Q, VO, VO8, NQ, sbase=SF_O)
        await gemv("O", VO8, VOP, SF_O, L["S1O"], L["S2O"])
        await vec(V_ADD, VOP, VX1, NB, src2=VX)
        # ---- MLP sublayer
        await vec(V_RMS, VX1, VXN2, NB, pg=PG2, pb=PB2, kc=L["kc"], epsk=L["epsk"], sa=L["sa"], sg=L["sg"], chsh=N1)
        await vec(V_Q, VXN2, VH8, NB, sbase=SF_2)
        await gemv("G", VH8, VG, SF_2, L["S1G"], L["MNQS2"])
        await gemv("U", VH8, VU, SF_2, L["S1U"], L["MNQS2"])
        await vec(V_ACT, VG, VHH, NF, src2=VU, gsh=L["GSH"])
        await vec(V_Q, VHH, VA8, NF, sbase=SF_3)
        await gemv("D", VA8, VDN, SF_3, L["S1D"], L["S2H"])
        await vec(V_ADD, VDN, VX2, NB, src2=VX1)
        noise["on"] = False
        tok_cyc.append(sum(v[1] for v in stats.values()) - c0)
        # ---- compare stage by stage (the first mismatching stage tells the most)
        checks = [("x8", await rd_vmem(VX8, NB), tr["x8"]),
                  ("v", await rd_vmem(VV, NK), tr["v"]),
                  ("q8", await rd_vmem(VQ8, NQ), [a for r in tr["q8"] for a in r]),
                  ("sq", [await rd_sf(SF_Q + h) for h in range(H)], tr["sq"]),
                  ("o", await rd_vmem(VO, NQ), tr["o"]),
                  ("x1", await rd_vmem(VX1, NB), tr["x1"]),
                  ("hh", await rd_vmem(VHH, NF), tr["hh"]),
                  ("x2", await rd_vmem(VX2, NB), x2)]
        bad = []
        for nm, got, want in checks:
            nb = sum(1 for a, b in zip(got, want) if a != b) + abs(len(got) - len(want))
            if nb:
                i0 = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), 0)
                bad.append(f"{nm} wrong {nb} (first #{i0}: got {got[i0]} want {want[i0]})")
        if bad:
            dut._log.error(f"token {ti} (t={t}): " + "; ".join(bad))
        else:
            dut._log.info(f"token {ti} (t={t}): x8/v/q8/sq/o/x1/hh/x2 all identical, {tok_cyc[-1]} cycles for this token")
        tot_bad += len(bad)
    # ---------------- summary ----------------
    tot = sum(v[1] for v in stats.values())
    ideal = sum(v[2] for v in stats.values())
    wbeats = sum(w["wbeats"] for w in W.values())
    rep = ", ".join(f"{k} {v[0]}x {v[1]}/{v[2]}" for k, v in stats.items())
    wd = sum(w["wbeats"] + w["mbeats"] for w in W.values() if not w["wsrc"]) + sum(w["mbeats"] for w in W.values() if w["wsrc"])
    tk = tok_cyc[-1]
    assert tot_bad == 0, f"{tot_bad} mismatches"
    dut._log.info(f"DC C={C} n1={N1} HG={HG} LAT={LAT} THR={THR} DM={DM} H={H} HKV={HKV} D={D} F={F} QKN={QKN} T0={T0}: {NTOK} tokens all bit-identical; "
                  f"cycles per token {tok_cyc}, weight beats {wbeats}/token (of which DRAM weights+mult {wd}, {wd * THR / tk:.0%} of the last token's time); actual/ideal: total {tot}/{ideal}; {rep}; channel 0 grabbed {noise['n']} times")
