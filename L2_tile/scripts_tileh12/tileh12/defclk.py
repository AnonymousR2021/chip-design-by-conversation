# count from the DEF how long (um) the clock nets (names containing clk / ctrunk / clkbuf / delaybuf) run on each layer, compared with all signal nets
import sys, re, collections
f = open(sys.argv[1], errors="replace"); unit = 1000.0
L = collections.defaultdict(float); A = collections.defaultdict(float); innets = False; cur = None; isclk = False; last = None
for line in f:
    if line.startswith("UNITS DISTANCE MICRONS"): unit = float(line.split()[3])
    if line.startswith("NETS "): innets = True; continue
    if line.startswith("END NETS"): break
    if not innets: continue
    s = line.strip()
    if s.startswith("- "):
        cur = s.split()[1]; isclk = bool(re.search(r"clk|ctrunk|clkbuf|delaybuf", cur)); continue
    m = re.match(r"\+?\s*(?:ROUTED|NEW)\s+(\w+)\s+(?:\d+\s+)?(.*)", s)
    if not m: continue
    lay, rest = m.group(1), m.group(2)
    pts = re.findall(r"\(\s*(\S+)\s+(\S+)(?:\s+\S+)?\s*\)", rest); prev = None; seg = 0.0
    for x, y in pts:
        if prev is None: prev = (float(x), float(y)); continue
        nx = prev[0] if x == "*" else float(x); ny = prev[1] if y == "*" else float(y)
        seg += abs(nx - prev[0]) + abs(ny - prev[1]); prev = (nx, ny)
    (L if isclk else A)[lay] += seg / unit
tc = sum(L.values()); ta = sum(A.values())
print(f"   total clock wire {tc:.0f} um, other signal wire {ta:.0f} um")
for lay in sorted(set(L) | set(A), key=lambda z: (len(z), z)):
    print(f"   {lay:4s} clock {L[lay]:9.0f} um ({100*L[lay]/max(tc,1):5.1f}%)   signal {A[lay]:10.0f} um")
