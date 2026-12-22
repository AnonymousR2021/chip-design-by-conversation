"""Decode step 5 test: prefill consistent with decode. The same layer_loop, the same weights:
  1) the prefill program (hardware loop over NL layers) processes M prompt tokens with the causal attention mask (cfg_nvalid[15]), and at the same time exports each layer's K / K scale / V
     to DRAM in the decode KV-cache layout (kv_prep's KV export, addresses from dec_core parameters A24..A26, A32 = enable);
  2) the decode program uses this KV cache to generate token M (input = row M).
Reference = al_ref.build(causal, M + some rows) chained layer by layer: the prefill result must equal the first M rows of the reference, the decode result must equal row M of the reference
  (i.e. "prefill of M + decode of 1" == the last row of "prefill of M+1"). The shifts of each stage come from the reference including row M, shared by prefill and decode.
Environment variables same as test_lm: LC_R LC_C LC_MB LC_DM LC_H LC_D LC_F LC_I8 LC_NBUF LC_LAT LC_THR LC_WSRC LC_SEED LM_NL (S fixed at 2)"""
import os
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

from al_ref import build, build_mlp, GL
from gen_rope import rope_cs
from dloop_asm import assemble_dec, assemble_prefill_kvx, ptab_names, PROJ

R = int(os.environ.get("LC_R", "4"))
C = int(os.environ.get("LC_C", "4"))
S = 2
MB = int(os.environ.get("LC_MB", "2"))
DM = int(os.environ.get("LC_DM", "16"))
H = int(os.environ.get("LC_H", "2"))
D = int(os.environ.get("LC_D", "8"))
F = int(os.environ.get("LC_F", "32"))
I8 = int(os.environ.get("LC_I8", "1"))
LAT = int(os.environ.get("LC_LAT", "4"))
THR = int(os.environ.get("LC_THR", "1"))
WSRC = int(os.environ.get("LC_WSRC", "1"))
SEED = int(os.environ.get("LC_SEED", "5"))
NL = int(os.environ.get("LM_NL", "2"))
SK = S // 2
SKM = SK if I8 else S
BW = S * C * 4
SPB = 4 // S
SPT = BW // 16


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


def wimg(W, K, N, base, i8=True):
    SKe = SK if i8 else S
    KS = K // SKe
    res = []
    for nb in range(N // C):
        for kk in range(KS):
            nibs = []
            if i8:
                for p in range(SKe):
                    for hl in range(2):
                        for j in range(C):
                            w = int(W[kk * SKe + p, nb * C + j])
                            nibs.append((w >> 4) if hl == 0 else (w & 15))
            else:
                for s in range(S):
                    for j in range(C):
                        nibs.append(int(W[kk * S + s, nb * C + j]))
            res.append((base + nb * KS + kk, pk(nibs, 4)))
    return res


@cocotb.test()
async def pd(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    M = MB * R                                       # number of prefill tokens; decode token M
    MBX = MB + 1
    while (MBX * R) % C:
        MBX += 1
    layers = []
    Xin = None
    for l in range(NL):
        P = build(R, C, S, MBX, DM, H, D, SEED + 100 * l, Xin, causal=True)
        Q = build_mlp(P, F, I8, SEED + 100 * l + 4)
        layers.append((P, Q))
        Xin = Q["OUT2"]
    N = M
    DB, DBD, NB1 = DM // C, D // C, N // C
    NBF = F // C
    DI = H * DBD
    KSNQ, KS1, KS2, KSPJ = DM // SK, D // SK, N // SK, H * D // SK
    KSM, KSF = DM // SKM, F // SKM
    NQSZ = (DI + 2 * DBD) * KSNQ
    WOFF_PJ = NQSZ
    WOFF_AT = WOFF_PJ + DB * KSPJ
    WOFF_ML = WOFF_AT + NB1 * KS1 + DBD * KS2
    MOFF_PJ = DI + 2 * DBD
    MOFF_AT = MOFF_PJ + DB
    MOFF_ML = MOFF_AT + NB1 + DBD
    WS = WOFF_ML + 2 * NBF * KSM + DB * KSF
    MS = MOFF_ML + 2 * NBF + DB
    assert NL * MS < 1024
    assert min(KSNQ, KS1, KS2, KSPJ, KSM, KSF) >= R and DBD % 2 == 0 and N % C == 0 and C % SK == 0 and F % C == 0
    WBQ, WBK, WBV = 0, DI * KSNQ, (DI + DBD) * KSNQ
    WBG, WBU, WBD = 0, NBF * KSM, 2 * NBF * KSM

    def cfg_of(P, Q):
        return dict(cfg_mb=MB, cfg_db=DB, cfg_h=H, cfg_dh=DBD, cfg_ks_nq=KSNQ, cfg_kc=P["kc"], cfg_epsk=P["epsk"],
                    cfg_sa=P["sa"], cfg_sg=P["sg"], cfg_s1q=P["S1Q"], cfg_s1k=P["S1K"], cfg_s1v=P["S1V"], cfg_nqs2=P["NQS2"],
                    cfg_wbq=WBQ, cfg_wbk=WBK, cfg_wbv=WBV, cfg_nvalid=N | 0x8000, cfg_s2q=P["S2Q"], cfg_s1a=P["S1a"], cfg_s1b=P["S1b"],
                    cfg_s2b=0, cfg_ks1=KS1, cfg_nb1=NB1, cfg_ks2=KS2, cfg_ks_pj=KSPJ, cfg_s1o=P["S1O"], cfg_s2o=P["S2O"],
                    cfg_wsrc=WSRC, cfg_nbf=NBF, cfg_ks_m=KSM, cfg_ks_f=KSF, cfg_m_nqs2=Q["NQS2"], cfg_s2h=Q["S2H"],
                    cfg_gsh=Q["GSH"], cfg_s1g=Q["S1G"], cfg_s1u=Q["S1U"], cfg_s1d=Q["S1D"], cfg_wbg=WBG, cfg_wbu=WBU,
                    cfg_wbd=WBD, cfg_i8=I8, cfg_woff_pj=WOFF_PJ, cfg_woff_at=WOFF_AT, cfg_woff_ml=WOFF_ML,
                    cfg_moff_pj=MOFF_PJ, cfg_moff_at=MOFF_AT, cfg_moff_ml=MOFF_ML,
                    cfg_woff_nq=0, cfg_moff_nq=0, cfg_poff=0)
    cfgs = [cfg_of(P, Q) for P, Q in layers]
    var = [n for n in cfgs[0] if any(c[n] != cfgs[0][n] for c in cfgs)]
    OFF_NG, OFF_NB, OFF_MG, OFF_MB, OFF_M2 = 0, DB, 2 * DB, 3 * DB, 4 * DB
    OFF_REG = 4 * DB + DBD
    var_off = {n: OFF_REG + i for i, n in enumerate(var)}
    OFF_KX = OFF_REG + len(var)                      # this layer's KV export addresses (K, K scale, V)
    PS = OFF_KX + 3
    par = [(0, OFF_NG, DB, 0), (1, OFF_NB, DB, 0), (2, OFF_MG, DB, 0), (3, OFF_MB, DB, 0), (4, OFF_M2, DBD, NB1)]
    strides = {"cfg_woff_nq": WS, "cfg_woff_pj": WS, "cfg_woff_at": WS, "cfg_woff_ml": WS,
               "cfg_moff_nq": MS, "cfg_moff_pj": MS, "cfg_moff_at": MS, "cfg_moff_ml": MS, "cfg_poff": PS}
    # DRAM area for decode (after the prefill weight area): 7 mult tables per layer + KV cache
    dptr = [NL * WS + 256]

    def dalloc(n):
        a = dptr[0]
        dptr[0] += n + 8
        return a
    TMAX = M + 1
    KX = [(dalloc(TMAX * DBD), dalloc((TMAX + SPT - 1) // SPT), dalloc(TMAX * DBD)) for _ in range(NL)]

    for sig in (dut.start, dut.h_we, dut.h_sel, dut.h_addr, dut.h_data, dut.o_raddr, dut.p_we, dut.p_addr, dut.p_data, dut.dv_raddr):
        sig.value = 0
    dut.rst.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0
    await FallingEdge(dut.clk)

    async def hw(sel, addr, val):
        dut.h_we.value = 1; dut.h_sel.value = sel; dut.h_addr.value = addr; dut.h_data.value = val
        await FallingEdge(dut.clk)

    # ---------------- prefill loading (same as test_lm) ----------------
    nsel = 4 if WSRC else 3
    X = layers[0][0]["X"]
    for m in range(M):
        for bt in range(DB):
            v = pk(X[m][bt * C:(bt + 1) * C], 16)
            await hw(0, m * DB + bt, v)
            await hw(13, m * DB + bt, v)
    for l, (P, Q) in enumerate(layers):
        wo, mo, po = l * WS, l * MS, l * PS
        for (a, v) in wimg(P["WQ"], DM, H * D, wo + WBQ) + wimg(P["WK"], DM, D, wo + WBK) + wimg(P["WV"], DM, D, wo + WBV):
            await hw(nsel, a, v)
        for (a, v) in wimg(P["WO"], H * D, DM, wo + WOFF_PJ):
            await hw(nsel, a, v)
        for (a, v) in wimg(Q["WG"], DM, F, wo + WOFF_ML + WBG, I8) + wimg(Q["WU"], DM, F, wo + WOFF_ML + WBU, I8) + wimg(Q["WD"], F, DM, wo + WOFF_ML + WBD, I8):
            await hw(nsel, a, v)
        for e, mm in enumerate(list(P["MULQ"]) + list(P["MULK"]) + list(P["MULV"])):
            await hw(5, mo + e, pk(mm, 16))
        for e, mm in enumerate(P["MULO"]):
            await hw(5, mo + MOFF_PJ + e, pk(mm, 16))
        for e, mm in enumerate(list(Q["MULG"]) + list(Q["MULU"]) + list(Q["MULD"])):
            await hw(5, mo + MOFF_ML + e, pk(mm, 16))
        for bt in range(DB):
            await hw(16, po + OFF_NG + bt, pk(P["G"][bt * C:(bt + 1) * C], 16))
            await hw(16, po + OFF_NB + bt, pk(P["B"][bt * C:(bt + 1) * C], 16))
            await hw(16, po + OFF_MG + bt, pk(Q["G2"][bt * C:(bt + 1) * C], 16))
            await hw(16, po + OFF_MB + bt, pk(Q["B2"][bt * C:(bt + 1) * C], 16))
        for e, mm in enumerate(P["MUL2"]):
            await hw(16, po + OFF_M2 + e, pk(mm, 16))
        for n in var:
            await hw(16, po + var_off[n], cfgs[l][n])
        for i in range(3):
            await hw(16, po + OFF_KX + i, KX[l][i])
    DBH = DBD // 2
    for t in range(N):
        for b in range(DBH):
            await hw(7, t * DBH + b, pk([rope_cs(t, b * C + j, D)[0] for j in range(C)], 16))
            await hw(8, t * DBH + b, pk([rope_cs(t, b * C + j, D)[1] for j in range(C)], 16))

    # ---------------- decode loading: mult tables (DRAM), m2 / x (vmem), gains (pmem), activation table, RoPE table at position M, parameter table ----------------
    names = ptab_names(1)
    PSD = len(names)
    PB0 = NL * PS
    assert PB0 + NL * PSD <= 1024
    NB, NQ, NK, NF = DB, H * DBD, DBD, NBF
    vptr = [0]

    def valloc(n, par=None):
        # Area V1c: vmem split into two banks by address parity; the two sources of element-wise operations (residual add, SwiGLU) must be at addresses of different parity for full speed
        a = vptr[0]
        if par is not None and a % 2 != par:
            a += 1
        vptr[0] = a + n + 2
        return a
    vm = {}
    for nm, n in (("X", NB), ("XN", NB), ("X8", NB), ("Q", NQ), ("K", NK), ("V", NK), ("Q8", NQ), ("K8", NK), ("O", NQ), ("O8", NQ),
                  ("OP", NB), ("X1", NB), ("XN2", NB), ("H8", NB), ("G", NF), ("U", NF), ("HH", NF), ("A8", NF), ("DN", NB)):
        vm[nm] = valloc(n, {"X": 0, "OP": 1, "X1": 0, "DN": 1, "G": 0, "U": 1}.get(nm))
    VM2 = valloc(NL * DBD)
    PMS = 4 * NB
    PZ = NL * PMS
    flat = lambda A: [int(v) for v in A.reshape(-1)]
    for l, (P, Q) in enumerate(layers):
        wo = l * WS
        e = {}
        wbs = {"Q": wo + WBQ, "K": wo + WBK, "V": wo + WBV, "O": wo + WOFF_PJ,
               "G": wo + WOFF_ML + WBG, "U": wo + WOFF_ML + WBU, "D": wo + WOFF_ML + WBD}
        mults = {"Q": flat(P["MULQ"]), "K": flat(P["MULK"]), "V": flat(P["MULV"]), "O": flat(P["MULO"]),
                 "G": flat(Q["MULG"]), "U": flat(Q["MULU"]), "D": flat(Q["MULD"])}
        s1 = {"Q": P["S1Q"], "K": P["S1K"], "V": P["S1V"], "O": P["S1O"], "G": Q["S1G"], "U": Q["S1U"], "D": Q["S1D"]}
        for p in PROJ:
            mi = []
            for t in range(len(mults[p]) // C):
                ev = pk(mults[p][t * C:(t + 1) * C], 16)
                mi += [(ev >> (i * BW)) & ((1 << BW) - 1) for i in range(SPB)]
            mb = dalloc(len(mi))
            for i, b in enumerate(mi):
                await hw(3, mb + i, b)
            e.update({"WB_" + p: wbs[p], "MB_" + p: mb, "WS_" + p: WSRC, "I8_" + p: (I8 if p in "GUD" else 1), "S1_" + p: s1[p]})
        pb = l * PMS
        e.update(S1a=P["S1a"], S2Q=P["S2Q"], S1b=P["S1b"], PG1=pb, PB1=pb + NB, PG2=pb + 2 * NB, PB2=pb + 3 * NB, PGQ=0, PGK=0,
                 KB0=KX[l][0], KSB0=KX[l][1], VB0=KX[l][2], M20=VM2 + l * DBD)
        for base, vals in ((pb, P["G"]), (pb + NB, P["B"]), (pb + 2 * NB, Q["G2"]), (pb + 3 * NB, Q["B2"])):
            for b in range(NB):
                await hw(18, base + b, pk(vals[b * C:(b + 1) * C], 16))
        m2 = flat(P["MUL2"])
        for b in range(DBD):
            await hw(17, VM2 + l * DBD + b, pk(m2[b * C:(b + 1) * C], 16))
        for i, n in enumerate(names):
            await hw(16, PB0 + l * PSD + i, e[n])
    assert dptr[0] < 65536, "not enough DRAM"
    for b in range(DBD):
        await hw(18, PZ + b, 0)
    for i in range(256):
        await hw(21, i, int(GL[i]) & 0xFF)
    for b in range(DBH):
        v = [rope_cs(M, b * C + j, D) for j in range(C)]
        await hw(19, M * DBH + b, pk([c for c, _ in v], 16))
        await hw(20, M * DBH + b, pk([s_ for _, s_ in v], 16))
    xM = [int(v) for v in X[M]]
    for b in range(NB):
        await hw(17, vm["X"] + b, pk(xM[b * C:(b + 1) * C], 16))
    dut.h_we.value = 0
    await FallingEdge(dut.clk)

    # ---------------- 1) prefill (causal + KV export) ----------------
    prog = assemble_prefill_kvx(cfgs[0], var_off, par, NL, strides, (OFF_KX, OFF_KX + 1, OFF_KX + 2))
    for i_, w_ in enumerate(prog):
        dut.p_we.value = 1; dut.p_addr.value = i_; dut.p_data.value = w_
        await FallingEdge(dut.clk)
    dut.p_we.value = 0
    fb = []

    async def mon():
        while True:
            await FallingEdge(dut.clk)
            if int(dut.cp_we.value) and int(dut.kind_q.value) == 6:
                dv = dut.cp_data.value
                fb.append((int(dut.mlx_a32.value) & 0xFFFF, int(dv) if dv.is_resolvable else -1))
    cocotb.start_soon(mon())
    b0 = {}; b0_stop = [False]
    def _b0v(h):
        try:
            v = h.value; return int(v) if v.is_resolvable else 0
        except Exception:
            return 0
    try:
        b0_ww = dut.gem.wait_w
    except Exception:
        b0_ww = None
    b0_sig = [(getattr(dut, n), k) for n, k in (("nq_busy", "nq"), ("at_busy", "attn"), ("pj_busy", "pj"), ("ml_busy", "mlp"))]
    b0_gb = dut.gem_busy
    async def mon_b0():
        while not b0_stop[0]:
            await FallingEdge(dut.clk)
            if _b0v(b0_gb):
                k = "G_wait" if (b0_ww is not None and _b0v(b0_ww)) else "G_run"
            else:
                k = "other"
                for h, nm in b0_sig:
                    if _b0v(h): k = "V_" + nm; break
            b0[k] = b0.get(k, 0) + 1
    cocotb.start_soon(mon_b0())
    dut.start.value = 1
    await FallingEdge(dut.clk)
    dut.start.value = 0
    cyc_p = 1
    while not int(dut.done.value):
        await FallingEdge(dut.clk)
        cyc_p += 1
        assert cyc_p < 8000000, "prefill timeout"
    b0_stop[0] = True
    _t = sum(b0.values()) or 1
    dut._log.info(f"B0 R={R} C={C} M={M} DM={DM} H={H} D={D} F={F} NL={NL} total={_t} " + " ".join(f"{k}={v}" for k, v in sorted(b0.items())))
    per = M * DB
    bad_p = []
    if len(fb) != NL * per:
        bad_p.append(f"feedback event count {len(fb)} != {NL * per}")
    else:
        for l, (P, Q) in enumerate(layers):
            nb_ = sum(1 for (a, d) in fb[l * per:(l + 1) * per]
                      if d != pk(Q["OUT2"][a // DB][(a % DB) * C:(a % DB + 1) * C], 16))
            if nb_:
                bad_p.append(f"layer {l}: {nb_} blocks wrong")
    if bad_p:
        dut._log.error("prefill (causal): " + "; ".join(bad_p))
    else:
        dut._log.info(f"prefill (causal + KV export): {NL} layers x {M} tokens all identical, {cyc_p} cycles")

    # ---------------- 2) decode token M ----------------
    L0P, L0Q = layers[0]
    g = dict(C=C, NBD=DBD, H=H, HKV=1, HG=H, DM=DM, D=D, F=F, vm=vm, PZ=PZ, GSH=L0Q["GSH"],
             sf=(0, 1, 1 + H, 2 + H, 3 + H, 4 + H),
             proj={"Q": (DM, H * D, L0P["NQS2"]), "K": (DM, D, L0P["NQS2"]), "V": (DM, D, L0P["NQS2"]), "O": (H * D, DM, L0P["S2O"]),
                   "G": (DM, F, L0Q["NQS2"]), "U": (DM, F, L0Q["NQS2"]), "D": (F, DM, L0Q["S2H"])},
             norm=dict(kc=L0P["kc"], epsk=L0P["epsk"], sa=L0P["sa"], sg=L0P["sg"]), qkn=None)
    dprog, ncmd, _ = assemble_dec(g, NL, PSD, M, pbase=PB0)
    for i_, w_ in enumerate(dprog):
        dut.p_we.value = 1; dut.p_addr.value = i_; dut.p_data.value = w_
        await FallingEdge(dut.clk)
    dut.p_we.value = 0
    dut.start.value = 1
    await FallingEdge(dut.clk)
    dut.start.value = 0
    cyc_d = 1
    while not int(dut.done.value):
        await FallingEdge(dut.clk)
        cyc_d += 1
        assert cyc_d < 4000000, "decode timeout"

    async def rd_vmem(base, n):
        out = []
        for b in range(n):
            dut.dv_raddr.value = base + b
            await FallingEdge(dut.clk)
            out += s16s(int(dut.dv_rdata.value))
        return out
    PL, QL = layers[-1]
    checks = [("x", await rd_vmem(vm["X"], NB), [int(v) for v in QL["OUT2"][M]]),
              ("o", await rd_vmem(vm["O"], NQ), [int(v) for v in PL["Oc"][M]])]
    bad_d = []
    for nm, got, want in checks:
        nb_ = sum(1 for a, b in zip(got, want) if a != b)
        if nb_:
            i0 = next(i for i, (a, b) in enumerate(zip(got, want)) if a != b)
            bad_d.append(f"{nm} wrong {nb_} (first #{i0}: got {got[i0]} want {want[i0]})")
    if bad_d:
        dut._log.error(f"decode token {M}: " + "; ".join(bad_d))
    assert not bad_p and not bad_d, "not identical"
    dut._log.info(f"PD R={R} C={C} M={M} DM={DM} H={H} D={D} F={F} i8={I8} wsrc={WSRC} LAT={LAT} THR={THR} NL={NL}: "
                  f"prefill of {M} tokens (causal, KV export) + decode token {M} = last row of prefill of {M + 1}, bit-identical; "
                  f"prefill {cyc_p} cycles, decode {cyc_d} cycles ({ncmd} decode commands/layer)")
