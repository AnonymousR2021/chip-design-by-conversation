"""Integer reference model of attn_layer: x -> RMSNorm -> rowquant -> Q/K/V projections -> (per head) RoPE+quant+QK^T+softmax+PxV -> concat heads -> rowquant -> o_proj + residual."""
import math
import numpy as np

from gen_exp_lut import exp_lut
from gen_rope import rope_cs
from gen_rsqrt_lut import rsqrt_lut

LUT = exp_lut()
T1, T2 = LUT[:48], LUT[48:]
RLUT = rsqrt_lut()


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def rshift_round(p, s):
    return (((2 * p) >> s) + 1) >> 1


def bl(x):
    return int(x).bit_length()


def rn_ref(x, g, b, kc, epsk, sa, sg, u=None):
    if u is not None:                       # N1a: per-channel power-of-2 residual scale, before normalization x' = x << u (u 0..7)
        x = [v << uu for v, uu in zip(x, u)]
    t = sum(v * v for v in x) + epsk
    if t == 0:
        t = 1
    e = t.bit_length() - 1
    e0, h = e & 1, e >> 1
    j = ((t >> (e - 9)) if e >= 9 else (t << (9 - e))) & 511
    rp = kc * RLUT[e0 * 512 + j]
    y = []
    for k in range(len(x)):
        n = clamp(rshift_round(x[k] * rp, sa + h), -(1 << 23), (1 << 23) - 1)
        y.append(clamp(rshift_round(n * g[k], sg) + b[k], -32768, 32767))
    return y


def rq_ref(y):
    m = max(max(abs(v) for v in y), 1)
    inv = (127 << 16) // m
    return m, [clamp((v * inv + 32768) >> 16, -127, 127) for v in y]


def sm_ref(x, qm=127):   # N1b: qm = 16383 gives 14-bit probabilities (two 7-bit planes)
    m = max(x)
    ev = []
    for v in x:
        d = m - v
        hi, lo = d >> 6, d & 63
        ev.append(0 if hi >= 48 else min(65535, (T1[hi] * T2[lo] + 32768) >> 16))
    q = [(e * qm + 32768) >> 16 for e in ev]
    Z = sum(ev)
    e = Z.bit_length() - 1
    zn = Z << (31 - e)
    return q, min((1 << 47) // zn, 65535), e


def first(acc, cm, s1):
    return clamp(rshift_round(int(acc) * int(cm), s1), -(1 << 23), (1 << 23) - 1)


def g_ref(acc, cm, rs, s1, s2):
    m = first(acc, cm, s1)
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


def pick_s1(ACC, MUL, C, SC, s2, target):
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


def build(R, C, S, MB, DM, H, D, seed=5, Xin=None, causal=False, w4=False, u=None, p14=False):   # R2: w4 = INT4 QKV / O projection weights; N1a: u = per-channel shift; N1b: p14 = 14-bit softmax
    """causal=True: causal mask (row m sees only keys 0..m), same as hardware: masked scores set to -32768, then softmax over the whole row"""
    SK = S // 2
    M = MB * R
    N = M
    DB, DBD = DM // C, D // C
    NB1 = N // C
    rng = np.random.default_rng(seed)
    P = dict(R=R, C=C, S=S, MB=MB, DM=DM, H=H, D=D, M=M, N=N, DB=DB, DBD=DBD, NB1=NB1, U=u)
    P["kc"] = int(round(math.sqrt(DM) * 256))
    P["epsk"], P["sa"], P["sg"] = 1000, 13, 14
    NQS2 = 11
    P["NQS2"] = NQS2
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
    if Xin is not None:                 # multi-layer: the previous layer's output is this layer's input (random stream unchanged)
        X = [list(map(int, r)) for r in Xin]
    G = [int(v) for v in 16384 + rng.integers(-4000, 4000, DM)]
    Bv = [int(v) if rng.random() < 0.5 else 0 for v in rng.integers(-300, 300, DM)]
    wl, wh = (-8, 8) if w4 else (-128, 128)
    WQ = rng.integers(wl, wh, (DM, H * D))
    WK = rng.integers(wl, wh, (DM, D))
    WV = rng.integers(wl, wh, (DM, D))
    WO = rng.integers(wl, wh, (H * D, DM))
    MULQ = rng.integers(64, 300, (H * DBD, C))
    MULK = rng.integers(64, 300, (DBD, C))
    MULV = rng.integers(64, 300, (DBD, C))
    MULO = rng.integers(64, 300, (DB, C))
    MUL2 = rng.integers(64, 300, (DBD, C))
    P.update(X=X, G=G, B=Bv, WQ=WQ, WK=WK, WV=WV, WO=WO, MULQ=MULQ, MULK=MULK, MULV=MULV, MULO=MULO, MUL2=MUL2)
    # ---- nq: norm + quant + three projections
    SCx, Q8x = [], []
    for m in range(M):
        y = rn_ref(X[m], G, Bv, P["kc"], P["epsk"], P["sa"], P["sg"], u)
        sc, q = rq_ref(y)
        SCx.append(sc); Q8x.append(q)
    Q8x = np.array(Q8x)
    P["SCx"] = SCx

    def proj(W, MUL, tgt, out8):
        ACC = Q8x @ W
        s1 = pick_s1(ACC, MUL, C, SCx, NQS2, tgt)
        lo, hi = (-128, 127) if out8 else (-32768, 32767)
        Y = [[clamp(rshift_round(first(ACC[m, n], MUL[n // C, n % C], s1) * SCx[m], NQS2), lo, hi)
              for n in range(W.shape[1])] for m in range(M)]
        return s1, Y
    P["S1Q"], Qp = proj(WQ, MULQ, 20000, False)
    P["S1K"], Kp = proj(WK, MULK, 20000, False)
    P["S1V"], Vp = proj(WV, MULV, 120, True)
    P.update(Qp=Qp, Kp=Kp, Vp=Vp)
    # ---- per-head attention (shared K, V; parameters are the union over all heads)
    K8, SKs = [], []
    for t in range(N):
        sc, q = rq_ref(rope_row(Kp[t], t))
        SKs.append(sc); K8.append(q)
    K8a, V8a = np.array(K8), np.array(Vp)
    MUL1 = np.array(SKs).reshape(NB1, C)
    heads = []
    for h in range(H):
        Q8, SQ = [], []
        for t in range(M):
            sc, q = rq_ref(rope_row(Qp[t][h * D:(h + 1) * D], t))
            SQ.append(sc); Q8.append(q)
        ACC1 = np.array(Q8) @ K8a.T
        heads.append(dict(Q8=Q8, SQ=SQ, ACC1=ACC1))
    mx1 = max(int(np.abs(hd["ACC1"]).max()) for hd in heads)
    S1a = clamp(bl(mx1 * int(MUL1.max())) - 14, 0, 31)
    mxm = 0
    for hd in heads:
        for m in range(M):
            for n in range(N):
                v = clamp(rshift_round(int(hd["ACC1"][m, n]) * int(SKs[n]), S1a), -(1 << 23), (1 << 23) - 1)
                mxm = max(mxm, abs(v) * hd["SQ"][m])
    S2Q = clamp(bl(mxm) - 11, 0, 31)
    mx2 = 0
    for hd in heads:
        Xs = [[(-32768 if (causal and n > m) else g_ref(hd["ACC1"][m, n], SKs[n], hd["SQ"][m], S1a, S2Q)) for n in range(N)] for m in range(M)]
        Pm = np.zeros((M, N), dtype=int)
        ZM, ZE = [], []
        for m in range(M):
            q, zm, ze = sm_ref(Xs[m], 16383 if p14 else 127)
            Pm[m] = q; ZM.append(zm); ZE.append(ze)
        hd.update(ZM=ZM, ZE=ZE, ACC2=Pm @ V8a)
        mx2 = max(mx2, int(np.abs(hd["ACC2"]).max()))
    S1b = clamp(bl(mx2 * int(MUL2.max())) - 15, 0, 31)
    for hd in heads:
        hd["OUT"] = [[g_ref(hd["ACC2"][m, d], MUL2[d // C, d % C], hd["ZM"][m], S1b, min(31, hd["ZE"][m])) for d in range(D)]
                     for m in range(M)]
    P.update(S1a=S1a, S1b=S1b, S2Q=S2Q, heads=heads)
    # ---- concat heads + o_proj + residual
    Oc = [sum((heads[h]["OUT"][m] for h in range(H)), []) for m in range(M)]
    SCo, Q8o = [], []
    for m in range(M):
        sc, q = rq_ref(Oc[m])
        SCo.append(sc); Q8o.append(q)
    ACCO = np.array(Q8o) @ WO
    S2O = 11
    S1O = pick_s1(ACCO, MULO, C, SCo, S2O, 20000)
    OUT = [[clamp(clamp(rshift_round(first(ACCO[m, n], MULO[n // C, n % C], S1O) * SCo[m], S2O), -32768, 32767) + X[m][n], -32768, 32767)
            for n in range(DM)] for m in range(M)]
    P.update(Oc=Oc, SCo=SCo, S1O=S1O, S2O=S2O, OUT=OUT)
    return P


if __name__ == "__main__":
    for cfg in [(4, 4, 2, 2, 16, 2, 8), (4, 4, 4, 2, 32, 2, 16)]:
        P = build(*cfg)
        sat = sum(1 for r in P["OUT"] for v in r if v in (32767, -32768))
        print(cfg, "S1Q/K/V", P["S1Q"], P["S1K"], P["S1V"], "S1a/S2Q/S1b", P["S1a"], P["S2Q"], P["S1b"], "S1O", P["S1O"],
              "sat", sat, "Vmax", max(abs(v) for r in P["Vp"] for v in r), "Omax", max(abs(v) for r in P["Oc"] for v in r))


# ======================= MLP sublayer (same reference as test_mlp) =======================
from gen_lut import gelu_lut

GL = gelu_lut()


def build_mlp(P, F, I8, seed=9, act=None, gsh=8, fbn=0):   # R3: fbn = MLP blocked along F (fbn column blocks per block, quantized per row per block, down partial sums accumulated)   # act: 256-entry activation table (index q+128), default GELU; N1a: entries may be 16-bit (with a large gsh)
    C, S, M, DM, DB = P["C"], P["S"], P["M"], P["DM"], P["DB"]
    NBF = F // C
    rng = np.random.default_rng(seed)
    X1 = P["OUT"]                       # output of the attention sublayer = input of the MLP sublayer (and residual)
    wlo, whi = (-128, 128) if I8 else (-8, 8)
    G2 = [int(v) for v in 16384 + rng.integers(-4000, 4000, DM)]
    B2 = [int(v) if rng.random() < 0.5 else 0 for v in rng.integers(-300, 300, DM)]
    WG = rng.integers(wlo, whi, (DM, F))
    WU = rng.integers(wlo, whi, (DM, F))
    WD = rng.integers(wlo, whi, (F, DM))
    MULG = rng.integers(64, 300, (NBF, C))
    MULU = rng.integers(64, 300, (NBF, C))
    MULD = rng.integers(64, 300, (DB, C))
    NQS2, S2H, GSH = 11, 11, gsh
    SC, Q8 = [], []
    for m in range(M):
        y = rn_ref(X1[m], G2, B2, P["kc"], P["epsk"], P["sa"], P["sg"], P.get("U"))
        sc, q = rq_ref(y)
        SC.append(sc); Q8.append(q)
    Q8a = np.array(Q8)
    ACCG, ACCU = Q8a @ WG, Q8a @ WU
    S1G = pick_s1(ACCG, MULG, C, SC, NQS2, 254)
    S1U = pick_s1(ACCU, MULU, C, SC, NQS2, 20000)
    GQ = np.zeros((M, F), dtype=int)
    U = np.zeros((M, F), dtype=int)
    for m in range(M):
        for n in range(F):
            q = clamp(rshift_round(first(ACCG[m, n], MULG[n // C, n % C], S1G) * SC[m], NQS2), -128, 127)
            GQ[m, n] = (GL if act is None else act)[q + 128]
            U[m, n] = clamp(rshift_round(first(ACCU[m, n], MULU[n // C, n % C], S1U) * SC[m], NQS2), -32768, 32767)
    H = [[clamp(rshift_round(int(GQ[m, n]) * int(U[m, n]), GSH), -32768, 32767) for n in range(F)] for m in range(M)]
    SC2, Q2 = [], []
    for m in range(M):
        sc, q = rq_ref(H[m])
        SC2.append(sc); Q2.append(q)
    ACCD = np.array(Q2) @ WD
    S1D = pick_s1(ACCD, MULD, C, SC2, S2H, 20000)
    OUT2 = [[clamp(clamp(rshift_round(first(ACCD[m, n], MULD[n // C, n % C], S1D) * SC2[m], S2H), -32768, 32767) + X1[m][n], -32768, 32767)
             for n in range(DM)] for m in range(M)]
    NCH, KSFB = 1, 0
    if fbn:
        SKE = S // 2 if I8 else S
        NCH, FBE = NBF // fbn, fbn * C
        KSFB = FBE // SKE
        SC2c, ACCDc = [], []
        for c in range(NCH):
            s_, q_ = [], []
            for m in range(M):
                sc, q = rq_ref(H[m][c * FBE:(c + 1) * FBE])
                s_.append(sc); q_.append(q)
            SC2c.append(s_); ACCDc.append(np.array(q_) @ WD[c * FBE:(c + 1) * FBE])
        S1D = max(pick_s1(ACCDc[c], MULD, C, SC2c[c], S2H, 20000) for c in range(NCH))
        def part(acc, cm, rs):
            t = clamp((2 * (first(acc, cm, S1D) * int(rs))) >> S2H, -131076, 131076)
            return (t + 1) >> 1
        OUT2 = []
        for m in range(M):
            row = []
            for n in range(DM):
                a = 0
                for c in range(NCH):
                    a = clamp(a + part(ACCDc[c][m, n], MULD[n // C, n % C], SC2c[c][m]), -(1 << 23), (1 << 23) - 1)
                row.append(clamp(a + X1[m][n], -32768, 32767))
            OUT2.append(row)
        SC2 = sum(SC2c, [])
    return dict(F=F, NBF=NBF, I8=I8, G2=G2, B2=B2, WG=WG, WU=WU, WD=WD, MULG=MULG, MULU=MULU, MULD=MULD,
                NQS2=NQS2, S2H=S2H, GSH=GSH, S1G=S1G, S1U=S1U, S1D=S1D, SC=SC, SC2=SC2, OUT2=OUT2, NCH=NCH, KSFB=KSFB, FBN=fbn,
                gsat=int(np.sum(np.abs(GQ) >= 127)))
