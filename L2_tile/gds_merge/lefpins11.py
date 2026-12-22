#!/usr/bin/env python3
# lefpins11.py (read-only, run directly on the login node, Python 3.9): reads the tile abstract LEF and collects pin statistics for 2-tile planning.
#   1) grouped by bus name: count / direction / layer / which edge / coordinate range along the edge
#   2) auto-pair xxx_out <-> xxx_in (and _o / _i): when two tiles abut, whether output bit i and input bit i face each other (coordinate difference along the edge)
#   Usage: python3 lefpins11.py $SCR/abs_tile_v11h/npu_tile.lef
import re, sys
from collections import defaultdict, Counter

lef = sys.argv[1]
txt = open(lef, errors="replace").read()
m = re.search(r"^\s*MACRO\s+(\S+)(.*?)^\s*END\s+\1\s*$", txt, re.S | re.M)
body = m.group(2)
W, H = map(float, re.search(r"SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", body).groups())
print(f"MACRO {m.group(1)}  {W} x {H} um")

pins = {}
for pm in re.finditer(r"^\s*PIN\s+(\S+)(.*?)^\s*END\s+\1\s*$", body, re.S | re.M):
    name, pb = pm.group(1), pm.group(2)
    d = re.search(r"DIRECTION\s+(\w+)", pb); use = re.search(r"USE\s+(\w+)", pb)
    rects = []; layer = None
    for line in pb.split("\n"):
        lm = re.match(r"\s*LAYER\s+(\S+)", line)
        if lm: layer = lm.group(1)
        rm = re.match(r"\s*RECT\s+(?:MASK\s+\d+\s+)?([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", line)
        if rm: rects.append((layer,) + tuple(map(float, rm.groups())))
    pins[name] = dict(dir=d.group(1) if d else "?", use=use.group(1) if use else "SIGNAL", rects=rects)

def edge(r):
    _, x1, y1, x2, y2 = r
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    dist = {"L": cx, "R": W - cx, "B": cy, "T": H - cy}
    e = min(dist, key=dist.get)
    return e, (cy if e in "LR" else cx), dist[e]

def base(n):
    mm = re.match(r"^(.*?)\[(\d+)\]$", n)
    return (mm.group(1), int(mm.group(2))) if mm else (n, None)

groups = defaultdict(list)
for n, p in pins.items():
    b, i = base(n); groups[b].append((i, n, p))

print(f"\n{len(pins)} pins, {len(groups)} groups (group name | count | direction | layer | edge | range along edge um | max distance from edge um)")
info = {}
for b in sorted(groups, key=lambda k: (-len(groups[k]), k)):
    g = groups[b]; dirs = Counter(p["dir"] for _, _, p in g)
    if all(p["use"] in ("POWER", "GROUND") for _, _, p in g):
        lay = Counter(r[0] for _, _, p in g for r in p["rects"])
        print(f"   {b:<20} {len(g):>5} | power | {dict(lay)}"); continue
    es = Counter(); pos = []; far = 0; lay = Counter(); per = {}
    for i, n, p in g:
        if not p["rects"]: continue
        r = p["rects"][0]; e, s, dd = edge(r); es[e] += 1; pos.append(s); far = max(far, dd); lay[r[0]] += 1
        per[i] = (e, s)
    info[b] = per
    print(f"   {b:<20} {len(g):>5} | {','.join(f'{k}{v}' for k, v in dirs.items())} | {','.join(lay)} | "
          f"{','.join(f'{k}{v}' for k, v in es.items())} | {min(pos):.1f} ~ {max(pos):.1f} | {far:.2f}")

print("\npairs (output bit i <-> input bit i; coordinates along the edge should line up when abutting):")
opp = {"L": "R", "R": "L", "B": "T", "T": "B"}
done = False
for b in sorted(info):
    for so, si in (("_out", "_in"), ("_o", "_i")):
        if not b.endswith(so): continue
        bi = b[: -len(so)] + si
        if bi not in info: continue
        po, pi = info[b], info[bi]; common = sorted(set(po) & set(pi), key=lambda x: (x is None, x))
        if not common: continue
        eo = Counter(po[k][0] for k in common); ei = Counter(pi[k][0] for k in common)
        diffs = [abs(po[k][1] - pi[k][1]) for k in common if opp[po[k][0]] == pi[k][0]]
        nopp = len(diffs)
        msg = f"   {b} ({dict(eo)}) <-> {bi} ({dict(ei)}): {len(common)} bits, {nopp} bits on opposite edges"
        if diffs:
            diffs.sort()
            msg += f"; coordinate difference along the edge median {diffs[len(diffs)//2]:.2f} / max {diffs[-1]:.2f} um, {sum(d > 1 for d in diffs)} bits differ by > 1 um"
        print(msg); done = True
if not done:
    print("   (no paired bus names such as xxx_out / xxx_in found; paste the group names above and I will pair them by hand)")
