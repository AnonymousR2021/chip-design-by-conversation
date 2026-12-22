import sys, re, collections
t = open(sys.argv[1], errors="replace").read(); R = collections.defaultdict(dict)
for sec in re.split(r"^==LAT ", t, flags=re.M)[1:]:
    h = sec.split("==", 1)[0].split(); c, g, n = h[0], h[1], h[2]
    rest = sec.split("data arrival time", 1)
    if len(rest) < 2: continue
    m = re.findall(r"([-\d.]+)\s+[\^v]\s+\S+/CLK \(", rest[1])
    if m: R[(g, n)][c] = float(m[0])
print(f"   {'group':12s} {'register':28s} {'SS clock':>8s} {'FF clock':>8s}")
for (g, n), d in R.items():
    f = lambda c: f"{d[c]:8.0f}" if c in d else "     --"
    print(f"   {g:12s} {n[:28]:28s} {f('wc')} {f('bc')}")
