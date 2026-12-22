"""Integer reference for one LLM decode layer (one token, batch = 1), Qwen3 structure: RMSNorm, GQA, QK-norm, RoPE, SwiGLU.
All formulas use the same integer functions from al_ref already used by prefill (rn_ref / rq_ref / rope_row / g_ref / first / sm_ref),
so as long as dec_core matches this reference it is numerically identical to prefill (see "decode integration design notes -> numerics").

decode_layer(L, cache, x, t) -> (x_out, trace)
  L: one layer's parameters (dict), cache: K8 / SK / V8 lists per KV head (the current token is appended), x: INT16 residual of the current token, t: position.
Self-check (python3 dec_ref.py): build a prefill layer with al_ref.build / build_mlp, take the last row as "decode token M-1",
  KV cache from the first M-1 rows computed by prefill; the decode output must be bit-identical to the last prefill row (attention sublayer + MLP sublayer)."""
import numpy as np

from al_ref import rn_ref, rq_ref, rope_row, g_ref, sm_ref, clamp, rshift_round, first, bl


def sat16(v):
    return clamp(v, -32768, 32767)


def proj(x8, W, mult, sc, s1, s2, out8=False):
    """Per-channel projection = fused GEMM output = gemv per-channel mode: g_ref(acc, mult[n], sc, s1, s2), then saturated to INT8 when out8"""
    acc = np.array(x8, dtype=np.int64) @ np.array(W, dtype=np.int64)
    y = [g_ref(int(acc[n]), int(mult[n]), sc, s1, s2) for n in range(len(mult))]
    return [clamp(v, -128, 127) for v in y] if out8 else y


def pick_s1(acc, mult, sc, s2, target):
    """Smallest s1 such that max|rsr(first(acc, mult, s1) * sc, s2)| <= target (same as al_ref.pick_s1, single-row version)"""
    for s1 in range(32):
        if max(abs(rshift_round(first(int(a), int(m), s1) * sc, s2)) for a, m in zip(acc, mult)) <= target:
            return s1
    return 31


def cproj(L, cal, x8, wk, mk, sc, s1k, s2k, target, out8=False):
    """Projection; with cal=True s1 is first chosen from the data (written back to L[s1k])"""
    if cal:
        acc = np.array(x8, dtype=np.int64) @ np.array(L[wk], dtype=np.int64)
        L[s1k] = pick_s1(acc, L[mk], sc, L[s2k], target)
    return proj(x8, L[wk], L[mk], sc, L[s1k], L[s2k], out8)


def attn_head(q8, sq, K8, SK, V8, m2, s1a, s2q, s1b, qm=127):
    """decode_attn formulas (one query head): scores -> softmax -> weighted sum -> output scaling"""
    D = len(q8)
    xs = [g_ref(sum(q8[d] * k[d] for d in range(D)), sk, sq, s1a, s2q) for k, sk in zip(K8, SK)]
    p, zm, ze = sm_ref(xs, qm)
    acc2 = [sum(p[t] * V8[t][d] for t in range(len(V8))) for d in range(D)]
    return [g_ref(acc2[d], m2[d], zm, s1b, min(31, ze)) for d in range(D)]


def decode_layer(L, cache, x, t, cal=False):
    """cal=True: choose the shifts of each stage (S1Q/K/V/O/G/U/D, S1a, S2Q, S1b) from this data and write them back to L; the test first runs once with cal (on a copy of the cache) to fix the parameters"""
    H, HKV, D = L["H"], L["HKV"], L["D"]
    G = H // HKV
    tr = {}
    U = L.get("U")                               # N1b-2: per-channel residual shift (the two residual RMSNorms; not used by QK-norm)
    QM = 16383 if L.get("P14") else 127          # N1b-2: 14-bit probabilities
    # ---- attention sublayer
    y = rn_ref(x, L["G1"], L["B1"], L["kc"], L["epsk"], L["sa"], L["sg"], u=U)
    sc, x8 = rq_ref(y)
    q = cproj(L, cal, x8, "WQ", "MULQ", sc, "S1Q", "NQS2", 20000)
    k = cproj(L, cal, x8, "WK", "MULK", sc, "S1K", "NQS2", 20000)
    v = cproj(L, cal, x8, "WV", "MULV", sc, "S1V", "NQS2", 120, out8=True)
    tr.update(sc=sc, x8=x8, q=q, k=k, v=v)
    q8s, sqs = [], []
    for h in range(H):
        qh = q[h * D:(h + 1) * D]
        if L["qkn"]:
            qh = rn_ref(qh, L["GQN"], [0] * D, L["kcd"], L["epsq"], L["nsa"], L["nsgq"])
        s_, q8 = rq_ref(rope_row(qh, t))
        q8s.append(q8); sqs.append(s_)
    for j in range(HKV):
        kh = k[j * D:(j + 1) * D]
        if L["qkn"]:
            kh = rn_ref(kh, L["GKN"], [0] * D, L["kcd"], L["epsk2"], L["nsa"], L["nsgk"])
        s_, k8 = rq_ref(rope_row(kh, t))
        cache["K8"][j].append(k8); cache["SK"][j].append(s_); cache["V8"][j].append(v[j * D:(j + 1) * D])
    tr.update(q8=q8s, sq=sqs)
    if cal:                                      # the three attention shifts, chosen as in al_ref.build
        A1 = [[(sum(a * b for a, b in zip(q8s[h], kk)), sk) for kk, sk in zip(cache["K8"][h // G], cache["SK"][h // G])] for h in range(H)]
        mx1 = max(abs(a) for r in A1 for a, _ in r)
        L["S1a"] = clamp(bl(mx1 * max(max(cache["SK"][j]) for j in range(HKV))) - 14, 0, 31)
        L["S2Q"] = clamp(bl(max(abs(first(a, sk, L["S1a"])) * sqs[h] for h in range(H) for a, sk in A1[h])) - 11, 0, 31)
        mx2 = 0
        for h in range(H):
            p, _, _ = sm_ref([g_ref(a, sk, sqs[h], L["S1a"], L["S2Q"]) for a, sk in A1[h]], QM)
            V8 = cache["V8"][h // G]
            mx2 = max(mx2, max(abs(sum(p[tt] * V8[tt][d] for tt in range(len(V8)))) for d in range(D)))
        L["S1b"] = clamp(bl(mx2 * max(max(m) for m in L["M2"])) - 15, 0, 31)
    o = []
    for h in range(H):
        j = h // G
        o += attn_head(q8s[h], sqs[h], cache["K8"][j], cache["SK"][j], cache["V8"][j], L["M2"][j], L["S1a"], L["S2Q"], L["S1b"], QM)
    sco, o8 = rq_ref(o)
    x1 = [sat16(a + b) for a, b in zip(cproj(L, cal, o8, "WO", "MULO", sco, "S1O", "S2O", 20000), x)]
    tr.update(o=o, x1=x1)
    # ---- MLP sublayer (SwiGLU, numerics same as al_ref.build_mlp)
    y2 = rn_ref(x1, L["G2"], L["B2"], L["kc"], L["epsk"], L["sa"], L["sg"], u=U)
    sc2, h8 = rq_ref(y2)
    gq = cproj(L, cal, h8, "WG", "MULG", sc2, "S1G", "MNQS2", 254, out8=True)
    u = cproj(L, cal, h8, "WU", "MULU", sc2, "S1U", "MNQS2", 20000)
    hh = [sat16(rshift_round(L["LUT"][g + 128] * uu, L["GSH"])) for g, uu in zip(gq, u)]
    sc3, a8 = rq_ref(hh)
    x2 = [sat16(a + b) for a, b in zip(cproj(L, cal, a8, "WD", "MULD", sc3, "S1D", "S2H", 20000), x1)]
    tr.update(hh=hh, x2=x2)
    return x2, tr


# ======================= self-check: bit-identical to the last row of the prefill reference (al_ref.build / build_mlp) =======================
def from_prefill(P, Q):
    """Converts al_ref's prefill parameters into decode_layer parameters (MQA: HKV = 1, no QK-norm)"""
    C = P["C"]
    flat = lambda M: [int(v) for v in np.array(M).reshape(-1)]
    L = dict(H=P["H"], HKV=1, D=P["D"], qkn=False, G1=P["G"], B1=P["B"], kc=P["kc"], epsk=P["epsk"], sa=P["sa"], sg=P["sg"],
             WQ=P["WQ"], WK=P["WK"], WV=P["WV"], WO=P["WO"], MULQ=flat(P["MULQ"]), MULK=flat(P["MULK"]), MULV=flat(P["MULV"]),
             MULO=flat(P["MULO"]), S1Q=P["S1Q"], S1K=P["S1K"], S1V=P["S1V"], NQS2=P["NQS2"], S1a=P["S1a"], S2Q=P["S2Q"],
             S1b=P["S1b"], M2=[flat(P["MUL2"])], S1O=P["S1O"], S2O=P["S2O"],
             G2=Q["G2"], B2=Q["B2"], WG=Q["WG"], WU=Q["WU"], WD=Q["WD"], MULG=flat(Q["MULG"]), MULU=flat(Q["MULU"]),
             MULD=flat(Q["MULD"]), S1G=Q["S1G"], S1U=Q["S1U"], S1D=Q["S1D"], MNQS2=Q["NQS2"], S2H=Q["S2H"], GSH=Q["GSH"],
             LUT=Q["LUT"])
    return L


def selfcheck(cfg, F, I8, n1=False):
    """n1=True (N1b-2): per-channel residual shift + 14-bit probabilities + 16-bit activation table, compared with the prefill reference (with the same three enabled)"""
    from al_ref import build, build_mlp, GL
    import math as _m
    import random as _r
    U = None
    if n1:
        ru = _r.Random(3)
        U = [ru.randint(0, 7) for _ in range(cfg[4])]
        U[0] = 7
    P = build(*cfg, u=U, p14=n1)
    ACT = [max(-32768, min(32767, int(round(0.5 * (q / 16) * (1 + _m.erf(q / 16 / _m.sqrt(2))) * 4096)))) for q in range(-128, 128)] if n1 else None
    Q = build_mlp(P, F, I8, act=ACT, gsh=(20 if n1 else 8))
    Q["LUT"] = ACT if n1 else [int(v) for v in GL]
    L = from_prefill(P, Q)
    L["U"] = U; L["P14"] = n1
    M = P["M"]
    m = M - 1                                    # last decode token: KV cache = first M-1 rows of prefill
    # prefill's K8 / SK (each token's K after RoPE + quantization) and V
    K8, SK = [], []
    for tt in range(M):
        s_, k8 = rq_ref(rope_row(P["Kp"][tt], tt))
        K8.append(k8); SK.append(s_)
    cache = dict(K8=[K8[:m]], SK=[SK[:m]], V8=[[list(map(int, r)) for r in P["Vp"][:m]]])
    x2, tr = decode_layer(L, cache, list(map(int, P["X"][m])), m)
    ok_k = cache["K8"][0][m] == K8[m] and cache["SK"][0][m] == SK[m]
    ok_o = tr["o"] == [int(v) for v in P["Oc"][m]]
    ok_x1 = tr["x1"] == [int(v) for v in P["OUT"][m]]
    ok_x2 = x2 == [int(v) for v in Q["OUT2"][m]]
    return ok_k, ok_o, ok_x1, ok_x2


if __name__ == "__main__":
    allok = True
    for cfg, F, I8 in [((4, 4, 2, 2, 16, 2, 8), 32, 1), ((4, 4, 4, 2, 32, 2, 16), 32, 0), ((8, 4, 2, 1, 16, 1, 8), 8, 1),
                       ((4, 8, 4, 4, 32, 2, 16), 64, 0)]:
      for n1 in (False, True):
        if n1 and cfg[2] < 4:
            continue
        r = selfcheck(cfg, F, I8, n1)
        allok &= all(r)
        print(f"cfg {cfg} F={F} I8={I8} n1={int(n1)}: new token K {'identical' if r[0] else 'not identical'}, attention output {'identical' if r[1] else 'not identical'}, "
              f"attention sublayer {'identical' if r[2] else 'not identical'}, MLP sublayer {'identical' if r[3] else 'not identical'}")
    print("DEC_REF self-check:", "all bit-identical to the prefill reference" if allok else "mismatches found")
