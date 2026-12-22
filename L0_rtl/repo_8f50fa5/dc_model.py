"""Shared parts of the decode tests: random one-layer Qwen3 parameters (dec_ref format), GEMM weight layout (S = 2), random input."""
import math

S = 2


def pk(vals, w):
    r = 0
    for i, v in enumerate(vals):
        r |= (int(v) & ((1 << w) - 1)) << (w * i)
    return r


def s16(v, j):
    b = (v >> (16 * j)) & 0xFFFF
    return b - 65536 if b >= 32768 else b


def wimg(W, K, N, i8, C):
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


def make_layer(rng, DM, H, HKV, D, F, qkn, lut=None):
    """Random one-layer parameters; s1 of each stage etc. chosen by dec_ref.decode_layer(cal=True) on the first token"""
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
    L = dict(H=H, HKV=HKV, D=D, qkn=bool(qkn), G1=gain(DM), B1=bias(DM), kc=int(round(math.sqrt(DM) * 256)), epsk=1000, sa=13, sg=14,
             WQ=mat(DM, H * D, I8["Q"]), WK=mat(DM, HKV * D, I8["K"]), WV=mat(DM, HKV * D, I8["V"]), WO=mat(H * D, DM, I8["O"]),
             MULQ=mul(H * D), MULK=mul(HKV * D), MULV=mul(HKV * D), MULO=mul(DM),
             S1Q=0, S1K=0, S1V=0, NQS2=11, S1a=0, S2Q=0, S1b=0, M2=[mul(D) for _ in range(HKV)], S1O=0, S2O=11,
             GQN=gain(D), GKN=gain(D), kcd=int(round(math.sqrt(D) * 256)), epsq=1000, epsk2=1000, nsa=13, nsgq=14, nsgk=14,
             G2=gain(DM), B2=bias(DM), WG=mat(DM, F, I8["G"]), WU=mat(DM, F, I8["U"]), WD=mat(F, DM, I8["D"]),
             MULG=mul(F), MULU=mul(F), MULD=mul(DM), S1G=0, S1U=0, S1D=0, MNQS2=11, S2H=11, GSH=8,
             LUT=lut if lut is not None else [rng.randint(-128, 127) for _ in range(256)])
    return L, I8


def rand_x(rng, DM, kind):
    if kind == 0:
        return [rng.randint(-4000, 4000) for _ in range(DM)]
    if kind == 1:
        return [rng.randint(-15, 15) for _ in range(DM)]
    if kind == 2:
        return [rng.randint(-30000, 30000) for _ in range(DM)]
    return [rng.choice([-32768, 32767, 100, -7]) for _ in range(DM)]


def proj_s2(L, p):
    return {"Q": L["NQS2"], "K": L["NQS2"], "V": L["NQS2"], "O": L["S2O"], "G": L["MNQS2"], "U": L["MNQS2"], "D": L["S2H"]}[p]


def proj_s1(L, p):
    return L["S1" + p]
