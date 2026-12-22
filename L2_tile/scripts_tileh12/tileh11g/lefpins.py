# hard-block LEF pin distribution (read-only): where the clk pin is; which edge each input / output pin group is on (by which edge the pin center is nearest)
import sys, re, collections
t = open(sys.argv[1], errors="replace").read()
W, H = map(float, re.search(r"SIZE\s+([\d.]+)\s+BY\s+([\d.]+)", t).groups())
E = collections.defaultdict(lambda: collections.Counter()); D = {}; clk = None
for m in re.finditer(r"^\s*PIN\s+(\S+)(.*?)^\s*END\s+\1(?=\s)", t, re.M | re.S):
    n, body = m.group(1), m.group(2)
    if re.search(r"USE\s+(POWER|GROUND)", body): continue
    d = re.search(r"DIRECTION\s+(\w+)", body); d = d.group(1) if d else "?"
    r = re.search(r"LAYER\s+(\S+)\s*;\s*RECT\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", body)
    if not r: continue
    lay = r.group(1); x = (float(r.group(2)) + float(r.group(4))) / 2; y = (float(r.group(3)) + float(r.group(5))) / 2
    side = min((x, "L"), (W - x, "R"), (y, "B"), (H - y, "T"))[1]
    b = re.sub(r"\[\d+\]$", "", n)
    if n == "clk": clk = (x, y, lay, side)
    E[(d, b)][side] += 1; D[(d, b)] = lay
print(f"   hard block {W} x {H} um; clk pin: " + (f"({clk[0]:.1f}, {clk[1]:.1f}) {clk[2]}, near edge {clk[3]}" if clk else "not found"))
for (d, b), c in sorted(E.items(), key=lambda kv: (kv[0][0], -sum(kv[1].values()))):
    print(f"   {d:6s} {b:14s} {sum(c.values()):5d} bits {D[(d,b)]:4s} " + " ".join(f"{s}{c[s]}" for s in "LRTB" if c[s]))
