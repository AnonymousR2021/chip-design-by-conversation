#!/usr/bin/env python3
# m9use.py (read-only, run directly on the login node, Python 3.9): how much M9 the tile uses and where -> can the top level run vertical M9 power stripes over the tile and via down to the tile's M8 power stripes.
#   Reads the tile's 6_final.def (routing segments in NETS / SPECIALNETS) and counts wires on M9: total length, which nets (clock / signal), one bin per BIN um in x,
#   which bins have no M9 at all from bottom to top (= the top level can place a vertical M9 power stripe there). Also reports whether M8 has routing (between power stripes).
#   Usage: python3 m9use.py <tile 6_final.def> [BIN um, default 2]
import re, sys
from collections import defaultdict

f = sys.argv[1]; BIN = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
unit = 1000.0; die = None; sec = None; net = None
m9len = defaultdict(float); m9segs = []; m8sig = 0.0
pt = re.compile(r"\(\s*(\S+)\s+(\S+)(?:\s+\S+)?\s*\)")
with open(f, errors="replace") as fh:
    for line in fh:
        if sec is None:
            if line.startswith("UNITS DISTANCE MICRONS"): unit = float(line.split()[3])
            elif line.startswith("DIEAREA"):
                v = [float(x) for x in re.findall(r"-?\d+", line)]; die = (v[0] / unit, v[1] / unit, v[2] / unit, v[3] / unit)
            elif line.startswith("NETS ") or line.startswith("SPECIALNETS "): sec = line.split()[0]
            continue
        if line.startswith("END NETS") or line.startswith("END SPECIALNETS"): sec = None; continue
        s = line.strip()
        if s.startswith("- "): net = s.split()[1]
        # routing segment: [+ ROUTED|NEW] LAYER [width (special nets)] ( x y ) ( x y ) ...
        m = re.search(r"(?:ROUTED|NEW|FIXED|COVER)\s+(M\d+)\b(.*)", s)
        if not m: continue
        lay, rest = m.group(1), m.group(2)
        if lay not in ("M8", "M9"): continue
        pts = []; px = py = None
        for a, b in pt.findall(rest):
            x = px if a == "*" else float(a); y = py if b == "*" else float(b)
            pts.append((x, y)); px, py = x, y
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            L = (abs(x1 - x0) + abs(y1 - y0)) / unit
            if lay == "M9":
                m9len[(sec, net)] += L; m9segs.append((x0 / unit, y0 / unit, x1 / unit, y1 / unit))
            elif sec == "NETS":
                m8sig += L

W = die[2] - die[0] if die else 911.52
tot = sum(m9len.values()); nets = len(m9len)
clk = sum(v for (s, n), v in m9len.items() if re.search(r"clk|ctrunk|clkbuf", n or ""))
spc = sum(v for (s, n), v in m9len.items() if s == "SPECIALNETS")
print(f"tile {W:.2f} um wide; M9 routing {tot:.0f} um ({nets} nets), of which clock {clk:.0f} um, power / ground {spc:.0f} um; signal / clock wires on M8 {m8sig:.0f} um")
top = sorted(m9len.items(), key=lambda kv: -kv[1])[:8]
for (s, n), v in top: print(f"   longest on M9: {n} ({'power' if s == 'SPECIALNETS' else 'signal/clock'}) {v:.0f} um")
nb = int(W / BIN) + 1; occ = [0.0] * nb
for x0, y0, x1, y1 in m9segs:
    a, b = sorted((x0, x1)); h = abs(y1 - y0) if x0 == x1 else 0.1
    for k in range(max(0, int((a - 0.1) / BIN)), min(nb, int((b + 0.1) / BIN) + 1)): occ[k] += h
free = [k for k in range(nb) if occ[k] == 0]
runs = [];
for k in free:
    if runs and k == runs[-1][1] + 1: runs[-1][1] = k
    else: runs.append([k, k])
print(f"{nb} bins of {BIN} um in x: {len(free)} bins with no M9 at all ({100 * len(free) / nb:.0f}%), {len(runs)} contiguous empty runs")
wide = [r for r in runs if (r[1] - r[0] + 1) * BIN >= 4]
print(f"   {len(wide)} empty runs >= 4 um wide: " + ", ".join(f"{r[0] * BIN:.0f}~{(r[1] + 1) * BIN:.0f}" for r in wide[:25]) + (" ..." if len(wide) > 25 else ""))
print("   (vertical top-level M9 power stripes go into these empty runs and via down to the tile's M8 power stripes; one M8 stripe every 21.6 um, 42 each for VDD / VSS)")
