# a few concrete candidates: pin band + bit order + channel width, REP 2 offset 300. Wires per edge / width of that channel.
import sys, importlib.util
lef, MX, MYS = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = [sys.argv[0], lef, MX, MYS]
spec = importlib.util.spec_from_file_location('pp', 'pinplan.py'); pp = importlib.util.module_from_spec(spec); spec.loader.exec_module(pp)
import numpy as np
H, E = pp.H, pp.E
def run(tag, yd, yu, rep=2, bias=300):
    pp.ARCS = []
    dn = np.array([pp.dn_cost(y, rep) for y in yd])
    L = [pp.local_cost(yd[k], b[2], rep, bias) for k, b in enumerate(pp.DNBITS)]
    lr = np.array([r[0] for r in L if r]); lp = max(r[1] for r in L if r)
    up = np.array([pp.up_cost(yu[k], pp.UPBITS[k], rep) for k in range(pp.NUP)])
    ld = pp.load(pp.ARCS); pp.ARCS = None
    w = [pp.MYB, float(MX), pp.MYT, float(MX)]
    big = int((dn > 600).sum() + (lr > 600).sum() + (up > 600).sum())
    print(f"  {tag:30s} REP{rep} farthest down {dn.max():4.0f} local {lr.max():4.0f} (to pin {lp:3.0f}) up {up.max():4.0f}  >600 total {big:3d} bits | wires/um bottom {ld[0]/w[0]:.0f} right {ld[1]/w[1]:.0f} top {ld[2]/w[2]:.0f} left {ld[3]/w[3]:.0f}")
def span(n, lo, hi, rev=False):
    p = (hi - lo) / n; y = [lo + p * (k + 0.5) for k in range(n)]; return y[::-1] if rev else y
print(f"MX {MX}, bottom / top channel {pp.MYB:.0f} / {pp.MYT:.0f}: tile {pp.W:.1f} x {H:.1f}")
run("reference A uniform (v10f)", pp.uniform(pp.NDN), pp.uniform(pp.NUP), 1, 500)
run("A uniform", pp.uniform(pp.NDN), pp.uniform(pp.NUP))
for fd in (0.27, 0.4):
    for fu in (0.15, 0.3):
        for rv in (False, True):
            yd = span(pp.NDN, E, E + fd * (H - 2 * E)); yu = span(pp.NUP, H - E - fu * (H - 2 * E), H - E, rv)
            run(f"dn bottom {fd} / up top {fu}{' reversed' if rv else ''}", yd, yu)
