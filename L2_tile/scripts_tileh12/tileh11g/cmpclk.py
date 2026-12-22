# align two copies of a clock path (post-CTS / post-route) by cell name and list each stage's delay and the difference
import sys, re
def clk(f, tag):
    t = open(f, errors="replace").read()
    if tag: t = t.split(tag, 1)[1]
    t = t.split("data arrival time", 1)[1]          # the capture-clock part
    d = {}; order = []
    for m in re.finditer(r"^\s*(?:\d+\s+)?(?:[\d.]+\s+)?([\d.]+)\s+([\d.]+)\s+[\^v]\s+(\S+)/(?:Y|CLK)\b", t, re.M):
        n = m.group(3); d[n] = (float(m.group(1)), float(m.group(2))); order.append(n)
        if "/CLK" in m.group(0): break
    return d, order
a, oa = clk(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""); b, ob = clk(sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "")
print(f"   {'cell':28s} {'post-CTS':>8s} {'post-route':>8s} {'diff':>7s}   (delay of each stage, ps)")
tot = 0
for n in ob:
    x = a.get(n, (None,))[0]; y = b[n][0]; dd = None if x is None else y - x
    if dd is not None: tot += dd
    flag = "  <<" if dd is not None and dd > 30 else ""
    print(f"   {n[:28]:28s} {('%8.1f' % x) if x is not None else '      --'} {y:8.1f} {('%7.1f' % dd) if dd is not None else '     --'}{flag}")
print(f"   arrival: post-CTS {a[oa[-1]][1] if oa else 0:.0f}, post-route {b[ob[-1]][1] if ob else 0:.0f}; sum of differences of same-name cells {tot:.0f}")
