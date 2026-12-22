# approximate placement of the REP 2 local chain (to be written into cp10.tcl) compared with the optimum (pinplan's two-level search)
import sys, importlib.util
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], sys.argv[3]]
spec = importlib.util.spec_from_file_location('pp', 'pinplan.py'); pp = importlib.util.module_from_spec(spec); spec.loader.exec_module(pp)
import numpy as np
RP = pp.RP; S = pp.S; rd = pp.rd
def toward(a, b, x):           # walk x from a toward b along the shorter arc
    d = (b - a) % RP
    return (a + x) % RP if d <= RP / 2 else (a - x) % RP
def best1(points, bias=0.0):   # point on the ring minimizing the max distance to these points (+ bias)
    v = rd(S[:, None], np.array(points)[None, :]).max(axis=1) + bias; k = int(np.argmin(v)); return S[k], v[k]
def heur(y, pins, bias):
    sq = pp.ring_s(pp.XL, y); G = {}
    for p in pins: G.setdefault(pp.hb_edge(p), []).append(pp.hb_s(p))
    grp = []
    for ss in G.values():
        ps, r = best1(ss); grp.append((ps, r + bias, ss))   # pin group treated as a disk: center ps, radius r (+ bias)
    # sweep the u_dlm position m: cost = max(d(u_dql, m), per group max((d(m, ps) + R) / 2, R))
    cost = rd(S, sq).astype(float)
    for ps, R, _ in grp: cost = np.maximum(cost, np.maximum((rd(S, ps) + R) / 2, R))
    m = S[int(np.argmin(cost))]
    cs = []
    for ps, R, ss in grp:                      # each u_dl copy goes between m and ps: (d(m, ps) - R) / 2 from ps
        x = max(0.0, (float(rd(m, ps)) - R) / 2); cs.append((toward(ps, m, x), ss))
    reg = max([float(rd(sq, m))] + [float(rd(m, c)) for c, _ in cs])
    pin = max(float(rd(c, np.array(ss)).max()) for c, ss in cs)
    return reg, pin
H, E = pp.H, pp.E
def span(n, lo, hi): p = (hi - lo) / n; return [lo + p * (k + 0.5) for k in range(n)]
for tag, yd in (("A uniform", pp.uniform(pp.NDN)), ("dn bottom 0.27", span(pp.NDN, E, E + 0.27 * (H - 2 * E)))):
    for bias in (300.0,):
        hr, hp, orr, op = [], [], [], []
        for k, b in enumerate(pp.DNBITS):
            if not b[2]: continue
            r, p = heur(yd[k], b[2], bias); hr.append(r); hp.append(p)
            o = pp.local_cost(yd[k], b[2], 2, bias); orr.append(o[0]); op.append(o[1])
        hr, hp, orr, op = map(np.array, (hr, hp, orr, op))
        print(f"{tag:12s} bias {bias:.0f}: approx register segment max {hr.max():.0f} median {np.median(hr):.0f} to pin {hp.max():.0f} | optimum register segment max {orr.max():.0f} median {np.median(orr):.0f} to pin {op.max():.0f}")
