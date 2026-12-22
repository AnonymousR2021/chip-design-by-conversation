"""layer_core test: one complete layer = attention sublayer (nq x3 -> per-head attn_block -> pj_top + residual) + MLP sublayer (mlp_top + residual), compared bit by bit with the integer reference.
Intermediate checks: attn_layer's five copy segments / the inter-sublayer copy (attn output -> mlp input) / the scales of MLP's two rowquants. A failure can be located to a segment.
Environment variables: LC_R LC_C LC_S LC_MB LC_DM LC_H LC_D LC_F LC_I8 LC_NBUF LC_LAT LC_THR LC_WSRC"""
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
W4P = int(os.environ.get("LC_W4P", "0"))   # R2: 1 = INT4 QKV / O projection weights (bit1 of config cfg_i8)
NBUF = int(os.environ.get("LC_NBUF", "3"))
LAT = int(os.environ.get("LC_LAT", "4"))
THR = int(os.environ.get("LC_THR", "1"))
WSRC = int(os.environ.get("LC_WSRC", "1"))
SEED = int(os.environ.get("LC_SEED", "5"))
VM = int(os.environ.get("LC_VM", "0"))
VWP = int(os.environ.get("LC_VW", "1"))     # R3b: MLP vector mode
FBN = int(os.environ.get("LC_FBN", "0"))   # R3: MLP blocked along F (FBN column blocks per block)
P14 = int(os.environ.get("LC_P14", "0"))   # N1b: 14-bit softmax probabilities (cfg_i8 bit2, needs S >= 4)
N1A = int(os.environ.get("LC_N1A", "0"))   # N1a: per-channel residual shift (the two RMSNorms of nq / mlp) + 16-bit GELU table (geglu 16x16)
SK = S // 2
SKM = SK if I8 else S
SKP = S if W4P else SK
ST_WS_ML = 8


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
    """i8: array 2p high nibble / 2p+1 low nibble (SK = S/2 slices); otherwise INT4 (S slices)."""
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
async def ly(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    UCH = None
    if N1A:
        import random as _r
        ru = _r.Random(SEED + 77)
        UCH = [ru.randint(0, 7) for _ in range(DM)]
        UCH[0] = 7
    P = build(R, C, S, MB, DM, H, D, SEED, w4=bool(W4P), u=UCH, p14=bool(P14))
    SILU = int(os.environ.get("LC_SILU", "0"))      # 1: MLP gate uses SiLU (Qwen's SwiGLU), activation table written by the host
    if SILU:
        from gen_silu_lut import silu_lut
        ACT = silu_lut()
    else:
        ACT = None
    if N1A:   # 16-bit table: input INT8 (q/16), output real value x 4096
        import math as _m
        ACT = [max(-32768, min(32767, int(round(0.5 * (q / 16) * (1 + _m.erf(q / 16 / _m.sqrt(2))) * 4096)))) for q in range(-128, 128)]
    Q = build_mlp(P, F, I8, SEED + 4, act=ACT, gsh=(20 if N1A else 8), fbn=FBN)
    M, N, DB, DBD, NB1 = P["M"], P["N"], P["DB"], P["DBD"], P["NB1"]
    NBF = Q["NBF"]
    DI = H * DBD
    KSNQ, KS1, KS2, KSPJ = DM // SKP, D // SK, N // SK, H * D // SKP
    KSM, KSF = DM // SKM, F // SKM
    # area partitioning of the shared weight source / mult table: nq | pj | attn (written by kv_prep) | mlp
    NQSZ = (DI + 2 * DBD) * KSNQ
    WOFF_PJ = NQSZ
    WOFF_AT = WOFF_PJ + DB * KSPJ
    WOFF_ML = WOFF_AT + NB1 * KS1 + DBD * KS2
    MOFF_PJ = DI + 2 * DBD
    MOFF_AT = MOFF_PJ + DB
    MOFF_ML = MOFF_AT + NB1 + DBD
    assert WOFF_ML + 2 * NBF * KSM + DB * KSF < 4096 and MOFF_ML + 2 * NBF + 2 * DB < 256
    assert min(KSNQ, KS1, KS2, KSPJ, KSM, KSF) >= R and DBD % 2 == 0 and N % C == 0 and C % SK == 0 and F % C == 0
    WBQ, WBK, WBV = 0, DI * KSNQ, (DI + DBD) * KSNQ
    WBG, WBU, WBD = 0, NBF * KSM, 2 * NBF * KSM

    for sig in (dut.start, dut.h_we, dut.h_sel, dut.h_addr, dut.h_data, dut.o_raddr):
        sig.value = 0
    cfg = dict(cfg_mb=MB, cfg_db=DB, cfg_h=H, cfg_dh=DBD, cfg_ks_nq=KSNQ, cfg_kc=P["kc"], cfg_epsk=P["epsk"],
               cfg_sa=P["sa"], cfg_sg=P["sg"], cfg_s1q=P["S1Q"], cfg_s1k=P["S1K"], cfg_s1v=P["S1V"], cfg_nqs2=P["NQS2"],
               cfg_wbq=WBQ, cfg_wbk=WBK, cfg_wbv=WBV, cfg_nvalid=N, cfg_s2q=P["S2Q"], cfg_s1a=P["S1a"], cfg_s1b=P["S1b"],
               cfg_s2b=0, cfg_ks1=KS1, cfg_nb1=NB1, cfg_ks2=KS2, cfg_ks_pj=KSPJ, cfg_s1o=P["S1O"], cfg_s2o=P["S2O"],
               cfg_wsrc=WSRC, cfg_nbf=NBF, cfg_ks_m=KSM, cfg_ks_f=KSF, cfg_m_nqs2=Q["NQS2"], cfg_s2h=Q["S2H"],
               cfg_gsh=Q["GSH"], cfg_s1g=Q["S1G"], cfg_s1u=Q["S1U"], cfg_s1d=Q["S1D"], cfg_wbg=WBG, cfg_wbu=WBU,
               cfg_wbd=WBD, cfg_i8=I8 | (W4P << 1) | (P14 << 2), cfg_woff_pj=WOFF_PJ, cfg_woff_at=WOFF_AT, cfg_woff_ml=WOFF_ML,
               cfg_moff_pj=MOFF_PJ, cfg_moff_at=MOFF_AT, cfg_moff_ml=MOFF_ML)
    if FBN:
        cfg.update(cfg_fbn=FBN, cfg_ks_fb=Q["KSFB"])
    if VM:
        cfg.update(cfg_vm=VM)
    for k, v in cfg.items():
        getattr(dut, k).value = v
    dut.rst.value = 1
    for _ in range(3):
        await FallingEdge(dut.clk)
    dut.rst.value = 0
    await FallingEdge(dut.clk)

    async def hw(sel, addr, val):
        dut.h_we.value = 1; dut.h_sel.value = sel; dut.h_addr.value = addr; dut.h_data.value = val
        await FallingEdge(dut.clk)

    X = P["X"]
    for m in range(M):
        for bt in range(DB):
            v = pk(X[m][bt * C:(bt + 1) * C], 16)
            await hw(0, m * DB + bt, v)
            await hw(13, m * DB + bt, v)
    for bt in range(DB):
        await hw(1, bt, pk(P["G"][bt * C:(bt + 1) * C], 16))
        await hw(2, bt, pk(P["B"][bt * C:(bt + 1) * C], 16))
        await hw(14, bt, pk(Q["G2"][bt * C:(bt + 1) * C], 16))
        await hw(15, bt, pk(Q["B2"][bt * C:(bt + 1) * C], 16))
    nsel = 4 if WSRC else 3
    for (a, v) in wimg(P["WQ"], DM, H * D, WBQ, not W4P) + wimg(P["WK"], DM, D, WBK, not W4P) + wimg(P["WV"], DM, D, WBV, not W4P):
        await hw(nsel, a, v)
    for (a, v) in wimg(P["WO"], H * D, DM, WOFF_PJ, not W4P):
        await hw(nsel, a, v)
    if FBN:
        FBE = FBN * C
        wd_img = sum((wimg(Q["WD"][c * FBE:(c + 1) * FBE], FBE, DM, WOFF_ML + WBD + c * DB * Q["KSFB"], I8) for c in range(Q["NCH"])), [])
    else:
        wd_img = wimg(Q["WD"], F, DM, WOFF_ML + WBD, I8)
    for (a, v) in wimg(Q["WG"], DM, F, WOFF_ML + WBG, I8) + wimg(Q["WU"], DM, F, WOFF_ML + WBU, I8) + wd_img:
        await hw(nsel, a, v)
    for e, mm in enumerate(list(P["MULQ"]) + list(P["MULK"]) + list(P["MULV"])):
        await hw(5, e, pk(mm, 16))
    for e, mm in enumerate(P["MULO"]):
        await hw(5, MOFF_PJ + e, pk(mm, 16))
    for e, mm in enumerate(P["MUL2"]):
        await hw(5, MOFF_AT + NB1 + e, pk(mm, 16))
    for e, mm in enumerate(list(Q["MULG"]) + list(Q["MULU"]) + list(Q["MULD"]) + (list(Q["MULD"]) if FBN else [])):
        await hw(5, MOFF_ML + e, pk(mm, 16))
    if SILU and not N1A:
        for i, v in enumerate(ACT):
            await hw(5, 0x8000 + i, v & 0xFF)          # mult table write address bit15=1 -> activation table
    if N1A:
        for i, v in enumerate(ACT):
            await hw(5, 0x8000 + i, v & 0xFFFF)        # 16-bit table entries
        await hw(5, 0xA000, 1)                          # lut16 mode
        for bt in range(DB):
            await hw(1, 0x8000 | bt, pk(UCH[bt * C:(bt + 1) * C], 16))    # nq's per-channel shift table
            await hw(14, 0x8000 | bt, pk(UCH[bt * C:(bt + 1) * C], 16))   # mlp's
        await hw(1, 0xC000, 1)
        await hw(14, 0xC000, 1)
    DBH = DBD // 2
    for t in range(max(M, N)):
        for b in range(DBH):
            await hw(7, t * DBH + b, pk([rope_cs(t, b * C + j, D)[0] for j in range(C)], 16))
            await hw(8, t * DBH + b, pk([rope_cs(t, b * C + j, D)[1] for j in range(C)], 16))
    dut.h_we.value = 0
    await FallingEdge(dut.clk)

    got_cp, seen = {}, []

    async def mon():
        while True:
            await FallingEdge(dut.clk)
            if int(dut.cp_we.value):
                got_cp[(int(dut.kind_q.value), int(dut.hh_q.value), int(dut.dbg_addr.value))] = int(dut.cp_data.value)
            if int(dut.ml.c_rs_we.value):      # P3: with inter-row pipelining rscale is written by the back end, scale taken from rs_sc
                seen.append(int(dut.ml.rs_sc.value))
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
        if cyc > int(os.environ.get("LC_MAXCYC", "4000000")):
            timeout = True
            dut._log.error(f"timeout: layer state={int(dut.state.value)} own={int(dut.own.value)} mlp state={int(dut.ml.state.value)} pj state={int(dut.pj.state.value)}")
            break

    exp = {}
    Qp, Kp, Vp = P["Qp"], P["Kp"], P["Vp"]
    for t in range(M):
        for cb in range(DBD):
            for h in range(H):
                exp[(0, 0, (h * M + t) * DBD + cb)] = pk(Qp[t][h * D + cb * C:h * D + (cb + 1) * C], 16)
                exp[(3, h, t * DBD + cb)] = pk(Qp[t][h * D + cb * C:h * D + (cb + 1) * C], 16)
                exp[(4, h, t * DI + h * DBD + cb)] = pk(P["heads"][h]["OUT"][t][cb * C:(cb + 1) * C], 16)
            exp[(1, 0, t * DBD + cb)] = pk(Kp[t][cb * C:(cb + 1) * C], 16)
            exp[(2, 0, t * DBD + cb)] = pk(Vp[t][cb * C:(cb + 1) * C], 16)
    names = {0: "Q staging", 1: "K", 2: "V", 3: "head Q", 4: "head output"}
    cnt = {k: [0, 0, 0] for k in names}
    first_bad = {}
    for key, ev in exp.items():
        k = key[0]
        cnt[k][0] += 1
        if key not in got_cp:
            cnt[k][1] += 1
            first_bad.setdefault(k, ("missing", key))
        elif got_cp[key] != ev:
            cnt[k][2] += 1
            first_bad.setdefault(k, ("mismatch", key, s16s(got_cp[key]), s16s(ev)))
    dut._log.info("[intermediate] attention sublayer " + ", ".join(f"{names[k]} expected {v[0]} missing {v[1]} wrong {v[2]}" for k, v in cnt.items()))
    for k, fb in first_bad.items():
        dut._log.error(f"[intermediate] {names[k]} first problem: {fb}")
    X1 = P["OUT"]
    bx = 0
    for t in range(M):
        for nb in range(DB):
            a = t * DB + nb
            if got_cp.get((5, H - 1, a)) != pk(X1[t][nb * C:(nb + 1) * C], 16):
                bx += 1
    dut._log.info(f"[intermediate] inter-sublayer copy (attn output -> mlp input) expected {M*DB} wrong/missing {bx}")
    ok_sc = (seen == Q["SC"] + Q["SC2"])
    dut._log.info(f"[intermediate] MLP scale (two rowquants) {'identical' if ok_sc else 'not identical got %s want %s' % (seen, Q['SC'] + Q['SC2'])}")
    assert not timeout, f"timeout: state={int(dut.state.value)}, own={int(dut.own.value)}, ml.state={int(dut.ml.state.value)}"

    bad = nsat = 0
    OUT2 = Q["OUT2"]
    for nb in range(DB):
        for mb in range(MB):
            for r in range(R):
                dut.o_raddr.value = (nb * MB + mb) * R + r
                await FallingEdge(dut.clk)  # osync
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
    dut._log.info(f"LC R={R} C={C} S={S} n1a={N1A} p14={P14} fbn={FBN} {('vm=%d ' % VM) if VM else ''}{('vw=%d ' % VWP) if VWP > 1 else ''}M={M} Dm={DM} H={H} D={D} F={F} i8={I8} w4p={W4P} wsrc={WSRC} NBUF={NBUF} LAT={LAT} THR={THR}: "
                  f"whole layer (shared GEMM core) bit-identical (outputs {M*DM}, saturated {nsat}, gate saturated {Q['gsat']}), total cycles {cyc}")
