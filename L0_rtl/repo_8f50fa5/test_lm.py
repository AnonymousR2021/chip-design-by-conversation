"""layer_loop test (M2): one program, a hardware loop runs NL layers, each with its own weights / mult / gamma-beta / scales; each layer's output is fed back as the next layer's input, no host involvement throughout.
Reference = integer model chained layer by layer (input of layer l = MLP output of layer l-1). The fed-back data (copy type 6) is checked per layer + the last layer's output.
Environment variables: LC_R LC_C LC_S LC_MB LC_DM LC_H LC_D LC_F LC_I8 LC_NBUF LC_LAT LC_THR LC_WSRC LC_SEED LM_NL"""
import os
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, Timer

from al_ref import build, build_mlp
from gen_rope import rope_cs

R = int(os.environ.get("LC_R", "4"))
C = int(os.environ.get("LC_C", "4"))
S = int(os.environ.get("LC_S", "2"))
MB = int(os.environ.get("LC_MB", "2"))
DM = int(os.environ.get("LC_DM", "16"))
H = int(os.environ.get("LC_H", "2"))
D = int(os.environ.get("LC_D", "8"))
F = int(os.environ.get("LC_F", "32"))
I8 = int(os.environ.get("LC_I8", "1"))
NBUF = int(os.environ.get("LC_NBUF", "3"))
LAT = int(os.environ.get("LC_LAT", "4"))
THR = int(os.environ.get("LC_THR", "1"))
WSRC = int(os.environ.get("LC_WSRC", "1"))
SEED = int(os.environ.get("LC_SEED", "5"))
NL = int(os.environ.get("LM_NL", "2"))
VM = int(os.environ.get("LM_VM", "0"))   # R3b / O1: vector mode (register 52)
SK = S // 2
SKM = SK if I8 else S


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
async def lm(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    layers = []
    Xin = None
    for l in range(NL):
        P = build(R, C, S, MB, DM, H, D, SEED + 100 * l, Xin)
        Q = build_mlp(P, F, I8, SEED + 100 * l + 4)
        layers.append((P, Q))
        Xin = Q["OUT2"]
    P0, Q0 = layers[0]
    M, N, DB, DBD, NB1 = P0["M"], P0["N"], P0["DB"], P0["DBD"], P0["NB1"]
    NBF = Q0["NBF"]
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
    WS = WOFF_ML + 2 * NBF * KSM + DB * KSF          # weight area size per layer (step)
    MS = MOFF_ML + 2 * NBF + DB                       # mult area size per layer
    assert NL * WS < 16384 and NL * MS < 1024
    assert min(KSNQ, KS1, KS2, KSPJ, KSM, KSF) >= R and DBD % 2 == 0 and N % C == 0 and C % SK == 0 and F % C == 0
    WBQ, WBK, WBV = 0, DI * KSNQ, (DI + DBD) * KSNQ
    WBG, WBU, WBD = 0, NBF * KSM, 2 * NBF * KSM

    def cfg_of(P, Q):
        return dict(cfg_mb=MB, cfg_db=DB, cfg_h=H, cfg_dh=DBD, cfg_ks_nq=KSNQ, cfg_kc=P["kc"], cfg_epsk=P["epsk"],
                    cfg_sa=P["sa"], cfg_sg=P["sg"], cfg_s1q=P["S1Q"], cfg_s1k=P["S1K"], cfg_s1v=P["S1V"], cfg_nqs2=P["NQS2"],
                    cfg_wbq=WBQ, cfg_wbk=WBK, cfg_wbv=WBV, cfg_nvalid=N, cfg_s2q=P["S2Q"], cfg_s1a=P["S1a"], cfg_s1b=P["S1b"],
                    cfg_s2b=0, cfg_ks1=KS1, cfg_nb1=NB1, cfg_ks2=KS2, cfg_ks_pj=KSPJ, cfg_s1o=P["S1O"], cfg_s2o=P["S2O"],
                    cfg_wsrc=WSRC, cfg_nbf=NBF, cfg_ks_m=KSM, cfg_ks_f=KSF, cfg_m_nqs2=Q["NQS2"], cfg_s2h=Q["S2H"],
                    cfg_gsh=Q["GSH"], cfg_s1g=Q["S1G"], cfg_s1u=Q["S1U"], cfg_s1d=Q["S1D"], cfg_wbg=WBG, cfg_wbu=WBU,
                    cfg_wbd=WBD, cfg_i8=I8, cfg_woff_pj=WOFF_PJ, cfg_woff_at=WOFF_AT, cfg_woff_ml=WOFF_ML,
                    cfg_moff_pj=MOFF_PJ, cfg_moff_at=MOFF_AT, cfg_moff_ml=MOFF_ML,
                    cfg_woff_nq=0, cfg_moff_nq=0, cfg_poff=0)
    cfgs = [cfg_of(P, Q) for P, Q in layers]
    if VM:
        for c in cfgs: c['cfg_vm'] = VM
    var = [n for n in cfgs[0] if any(c[n] != cfgs[0][n] for c in cfgs)]       # registers that change per layer -> LDREG
    # per-layer parameter block: nq.g | nq.b | mlp.g | mlp.b | V static mult | changing registers
    OFF_NG, OFF_NB, OFF_MG, OFF_MB, OFF_M2 = 0, DB, 2 * DB, 3 * DB, 4 * DB
    OFF_REG = 4 * DB + DBD
    var_off = {n: OFF_REG + i for i, n in enumerate(var)}
    PS = OFF_REG + len(var)
    assert NL * PS <= 1024
    par = [(0, OFF_NG, DB, 0), (1, OFF_NB, DB, 0), (2, OFF_MG, DB, 0), (3, OFF_MB, DB, 0), (4, OFF_M2, DBD, NB1)]
    strides = {"cfg_woff_nq": WS, "cfg_woff_pj": WS, "cfg_woff_at": WS, "cfg_woff_ml": WS,
               "cfg_moff_nq": MS, "cfg_moff_pj": MS, "cfg_moff_at": MS, "cfg_moff_ml": MS, "cfg_poff": PS}

    for sig in (dut.start, dut.h_we, dut.h_sel, dut.h_addr, dut.h_data, dut.o_raddr, dut.p_we, dut.p_addr, dut.p_data):
        sig.value = 0
    dut.rst.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0
    await FallingEdge(dut.clk)

    async def hw(sel, addr, val):
        dut.h_we.value = 1; dut.h_sel.value = sel; dut.h_addr.value = addr; dut.h_data.value = val
        await FallingEdge(dut.clk)

    nsel = 4 if WSRC else 3
    P, Q = layers[0]
    # layer 0's x (nq.x and pj residual) written by the host; afterwards each layer is fed back by hardware
    X = P["X"]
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
    DBH = DBD // 2
    for t in range(max(M, N)):
        for b in range(DBH):
            await hw(7, t * DBH + b, pk([rope_cs(t, b * C + j, D)[0] for j in range(C)], 16))
            await hw(8, t * DBH + b, pk([rope_cs(t, b * C + j, D)[1] for j in range(C)], 16))
    dut.h_we.value = 0
    await FallingEdge(dut.clk)

    from lloop_asm import assemble_loop
    prog = assemble_loop(cfgs[0], var_off, par, NL, strides)
    for i_, w_ in enumerate(prog):
        dut.p_we.value = 1; dut.p_addr.value = i_; dut.p_data.value = w_
        await FallingEdge(dut.clk)
    dut.p_we.value = 0
    dut._log.info(f"[program] {len(prog)} instructions, {NL} layers, {len(var)} registers change per layer, per-layer step weights {WS} mult {MS} params {PS}")


    fb = []
    cps = {}

    async def mon():
        while True:
            await FallingEdge(dut.clk)
            if int(dut.cp_we.value):
                k_ = int(dut.kind_q.value)
                dv = dut.cp_data.value
                if dv.is_resolvable:
                    cps.setdefault(k_, []).append((int(dut.dbg_addr.value), int(dv)))
                    if k_ == 6:
                        fb.append((int(dut.mlx_a32.value) & 0xFFFF, int(dv)))
                elif k_ == 6:
                    fb.append((int(dut.mlx_a32.value) & 0xFFFF, -1))
    cocotb.start_soon(mon())

    dut.start.value = 1
    await FallingEdge(dut.clk)
    dut.start.value = 0
    cyc = 1
    timeout = False
    while True:
        await FallingEdge(dut.clk)
        cyc += 1
        if int(dut.done.value):
            break
        if cyc > int(os.environ.get("LM_MAXCYC", "8000000")):
            timeout = True
            break
    assert not timeout, f"timeout: state={int(dut.state.value)}, own={int(dut.own.value)}, pc={int(dut.pc.value)}, depth={int(dut.lp_depth.value)}, ml={int(dut.ml.state.value)}, pj={int(dut.pj.state.value)}, at={int(dut.at.at.state.value)}"


    P0, Q0 = layers[0]
    def cmp_(kind, n_exp, want_fn):
        evs = cps.get(kind, [])[:n_exp]
        bad = 0
        first = []
        for (a_, d_) in evs:
            try:
                w_ = [int(x_) for x_ in want_fn(a_)]
            except Exception as e_:
                w_ = "ERR %s" % str(e_)[:40]
            g_ = s16s(d_)
            if w_ != g_:
                bad += 1
                if len(first) < 2:
                    first.append((a_, g_, w_))
        dut._log.info(f"[stage check] kind{kind}: {len(cps.get(kind, []))} events in total, first {n_exp} taken, wrong {bad}, first example {first}")
    def w0_(a_):
        cb_, rest_ = a_ % DBD, a_ // DBD
        t_, ch_ = rest_ % M, rest_ // M
        return P0["Qp"][t_][ch_ * D + cb_ * C: ch_ * D + cb_ * C + C]
    def w1_(a_):
        t_, cb_ = divmod(a_, DBD)
        return P0["Kp"][t_][cb_ * C:(cb_ + 1) * C]
    def w2_(a_):
        t_, cb_ = divmod(a_, DBD)
        return P0["Vp"][t_][cb_ * C:(cb_ + 1) * C]
    def w4_(a_):
        DI_ = H * DBD
        t_, r_ = divmod(a_, DI_)
        hh_, cb_ = divmod(r_, DBD)
        return P0["Oc"][t_][hh_ * D + cb_ * C: hh_ * D + cb_ * C + C]
    def w5_(a_):
        t_, cb_ = divmod(a_, DB)
        return P0["OUT"][t_][cb_ * C:(cb_ + 1) * C]
    cmp_(0, H * M * DBD, w0_)
    cmp_(1, M * DBD, w1_)
    cmp_(2, M * DBD, w2_)
    cmp_(4, M * H * DBD, w4_)
    cmp_(5, M * DB, w5_)
    # per-layer feedback check
    per = M * DB
    nbad_layer = []
    if len(fb) != NL * per:
        dut._log.error(f"[feedback] event count {len(fb)} != expected {NL * per}")
        nbad_layer.append(-1)
    else:
        for l, (P, Q) in enumerate(layers):
            O2 = Q["OUT2"]
            bad = 0
            for (a, d) in fb[l * per:(l + 1) * per]:
                t, nb = divmod(a, DB)
                if d != pk(O2[t][nb * C:(nb + 1) * C], 16):
                    bad += 1
            dut._log.info(f"[feedback] layer {l} output {per} blocks, wrong {bad}")
            if bad:
                nbad_layer.append(l)
    assert not nbad_layer, f"layer outputs not identical: {nbad_layer}"

    bad = nsat = 0
    OUT2 = layers[-1][1]["OUT2"]
    for nb in range(DB):
        for mb in range(MB):
            for r in range(R):
                dut.o_raddr.value = (nb * MB + mb) * R + r
                await FallingEdge(dut.clk)
                await FallingEdge(dut.clk)
                await Timer(1, "ns")
                got = s16s(int(dut.o_rdata.value))
                want = [OUT2[mb * R + r][nb * C + j] for j in range(C)]
                nsat += sum(1 for x in want if x in (32767, -32768))
                if got != want:
                    bad += 1
                    if bad <= 5:
                        dut._log.error(f"block (nb={nb},mb={mb}) row {r}: got {got} want {want}")
    assert bad == 0, f"{bad} output rows not identical"
    dut._log.info(f"LC R={R} C={C} S={S} M={M} {('vm=%d ' % VM) if VM else ''}Dm={DM} H={H} D={D} F={F} i8={I8} wsrc={WSRC} NBUF={NBUF} LAT={LAT} THR={THR} NL={NL}: "
                  f"{NL} layers (hardware loop, command-stream driven) bit-identical (outputs {M*DM}, saturated {nsat}), total cycles {cyc}")
