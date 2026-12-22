"""SRAM LEF check: size of each macro, minimum distance of signal pins from the top / bottom edge, minimum pin spacing, whether all pins are inside the macro.
Usage: python3 lef_check.py <sram dir> [minimum edge distance um]  -> prints one line per macro, then 'LEFCHECK OK' or 'LEFCHECK BAD'."""
import re, sys, os
d = sys.argv[1]; need = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
bad = 0
for f in sorted(os.listdir(d)):
    if not f.endswith(".lef"): continue
    t = open(os.path.join(d, f)).read()
    w, h = map(float, re.search(r"SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", t).groups())
    pins = []
    for m in re.finditer(r"PIN (\S+)\n(.*?)END \1\n", t, re.S):
        if "USE SIGNAL" not in m.group(2): continue
        for r in re.finditer(r"RECT ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)", m.group(2)):
            pins.append(tuple(map(float, r.groups())))
    edge = min(min(y0, h - y1) for x0, y0, x1, y1 in pins)
    inside = all(0 <= x0 and x1 <= w + 1e-9 and 0 <= y0 and y1 <= h + 1e-9 for x0, y0, x1, y1 in pins)
    by = {}
    for x0, y0, x1, y1 in pins: by.setdefault(x0, []).append(y0)
    gap = min((min(b - a for a, b in zip(sorted(v), sorted(v)[1:])) for v in by.values() if len(v) > 1), default=99)
    ok = inside and edge + 1e-9 >= need and gap >= 0.096 - 1e-9
    bad += not ok
    print(f"   {f[:-4]:22s} {w:8.3f} x {h:8.3f}  pins {len(pins):4d}  from top/bottom >= {edge:.3f}  same-edge spacing >= {gap:.3f}  {'OK' if ok else 'BAD'}")
print("LEFCHECK", "OK" if not bad else "BAD")
