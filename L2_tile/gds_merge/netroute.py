#!/usr/bin/env python3
# netroute.py (read-only, run directly on the login node, Python 3.9): maps the worst setup path of signoff onto the layout segment by segment.
#   Reads sta_wc.txt written by fin10 (first path in ==WORST==: delay of each cell), the tile's 6_final.def (cell positions + routing of every net), the hard-block abstract LEF (size).
#   For each segment (previous cell -> next cell): positions of both ends, straight-line (Manhattan) distance, actual routed length (per layer), length over the hard block, delay of this stage.
#   "actual / straight-line" much larger than 1 = detour; only M8 / M9 can run over the hard block.
#   Usage: python3 netroute.py <tile dir> <hard-block LEF>
import re, sys
from collections import defaultdict

G, lef = sys.argv[1], sys.argv[2]
deff = f"{G}/orfs/results/asap7/npu_tile/base/6_final.def"
t = open(lef, errors="replace").read()
bw, bh = map(float, re.search(r"SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", t).groups())
# 1) worst path (data part)
st = open(f"{G}/sta_wc.txt", errors="replace").read()
w = st.split("==WORST==", 1)[1]
p1 = w.split("data arrival time", 1)[0]
steps = []   # (delay, time, inst, pin, cell)
for m in re.finditer(r"^\s*([-\d.]+)\s+([-\d.]+)\s+[\^v]\s+(\S+)/(\S+)\s+\((\S+)\)", p1, re.M):
    steps.append((float(m.group(1)), float(m.group(2)), m.group(3), m.group(4), m.group(5)))
# start from hard block u (the clock comes before it)
k0 = max(i for i, s in enumerate(steps) if s[2] == "u")
steps = steps[k0:]
sl = re.search(r"([-\d.]+)\s+slack", w)
insts = []
for s in steps:
    if not insts or insts[-1] != s[2]: insts.append(s[2])
want = set(insts)
print(f"worst setup path (slack {sl.group(1) if sl else '?'} ps): " + " -> ".join(insts))
# 2) DEF
unit = 1000.0; comps = {}; nets = {}; sec = None; net = None; conns = []; segs = []
pt = re.compile(r"\(\s*(\S+)\s+(\S+)(?:\s+\S+)?\s*\)")
norm = lambda n: n.replace("\\", "")
def flush():
    if net is not None and sum(1 for c, _ in conns if c in want) >= 2: nets[net] = (list(conns), list(segs))
with open(deff, errors="replace") as fh:
    for line in fh:
        s = line.strip()
        if sec is None:
            if s.startswith("UNITS DISTANCE MICRONS"): unit = float(s.split()[3])
            elif s.startswith("COMPONENTS "): sec = "C"
            elif s.startswith("NETS "): sec = "N"
            continue
        if s.startswith("END COMPONENTS"): sec = None; continue
        if s.startswith("END NETS"): flush(); sec = None; break
        if sec == "C":
            m = re.match(r"-\s+(\S+)\s+(\S+).*?\+\s+(?:PLACED|FIXED|FIRM)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)", s)
            if m and norm(m.group(1)) in want | {"u"}: comps[norm(m.group(1))] = (m.group(2), int(m.group(3)) / unit, int(m.group(4)) / unit)
            continue
        if s.startswith("- "):
            flush(); net = s.split()[1]; conns = []; segs = []; s = s[2 + len(net):]
        if net is None: continue
        m = re.search(r"(?:ROUTED|NEW)\s+(M\d+)\b(.*)", s)
        if m:
            px = py = None; pts = []
            for a, b in pt.findall(m.group(2)):
                x = px if a == "*" else float(a); y = py if b == "*" else float(b); pts.append((x / unit, y / unit)); px, py = x, y
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]): segs.append((m.group(1), x0, y0, x1, y1))
        elif not s.startswith("+"):
            for c, p in re.findall(r"\(\s*(\S+)\s+(\S+)\s*\)", s): conns.append((norm(c), p))
hx0, hy0 = comps["u"][1], comps["u"][2]; hx1, hy1 = hx0 + bw, hy0 + bh
print(f"hard block u: ({hx0:.1f}, {hy0:.1f}) ~ ({hx1:.1f}, {hy1:.1f}) um (only M8 / M9 can run over the hard block)")
def over(x0, y0, x1, y1):
    if y0 == y1:
        if not (hy0 <= y0 <= hy1): return 0.0
        a, b = sorted((x0, x1)); return max(0.0, min(b, hx1) - max(a, hx0))
    if x0 == x1:
        if not (hx0 <= x0 <= hx1): return 0.0
        a, b = sorted((y0, y1)); return max(0.0, min(b, hy1) - max(a, hy0))
    return 0.0
dly = {}
for d, tm, i, p, c in steps: dly[i] = dly.get(i, 0) + d
def pos(i):
    if i == "u": return None
    return comps.get(i, (None, None, None))[1:]
tot_m = tot_r = tot_o = 0.0
print(f"   {'segment':42s} {'straight':>7s} {'actual':>7s} {'over hb':>8s}  per layer (um)          stage delay")
for a, b in zip(insts, insts[1:]):
    cand = [n for n, (cs, sg) in nets.items() if any(c == a for c, _ in cs) and any(c == b for c, _ in cs)]
    pa, pb = pos(a), pos(b)
    dm = abs(pa[0] - pb[0]) + abs(pa[1] - pb[1]) if pa and pb and None not in pa + pb else None
    if not cand: print(f"   {a + ' -> ' + b:42s} no wire connecting them found"); continue
    cs, sg = nets[cand[0]]
    L = defaultdict(float); O = 0.0
    for lay, x0, y0, x1, y1 in sg: L[lay] += abs(x1 - x0) + abs(y1 - y0); O += over(x0, y0, x1, y1)
    R = sum(L.values()); tot_r += R; tot_o += O; tot_m += dm or 0
    ly = " ".join(f"{k}:{v:.0f}" for k, v in sorted(L.items()) if v >= 1)
    print(f"   {a + ' -> ' + b:42s} {('%7.0f' % dm) if dm is not None else '      ?'} {R:7.0f} {O:8.0f}  {ly:18s} {dly.get(b, 0):6.1f} ps")
print(f"   total: straight-line {tot_m:.0f} um, actual routing {tot_r:.0f} um (incl. branches of whole nets), over the hard block {tot_o:.0f} um")
for i in insts:
    if i != "u" and i in comps: print(f"   {i} ({comps[i][0]}) at ({comps[i][1]:.1f}, {comps[i][2]:.1f})")
