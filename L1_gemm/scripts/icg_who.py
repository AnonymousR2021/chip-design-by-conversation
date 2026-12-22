"""Which RTL registers each of the largest clock-gating cells (ICG) controls (grouped by name), and where the enable comes from. Reads the synthesized netlist only.
Usage: python3 icg_who.py <netlist.v> [look at the top K largest, default 3]
  Register output nets in the synthesized netlist are mostly anonymous (_123_); the RTL name is on an assign alias or on the net after one inverter / buffer ->
  for each register, walk down from QN / Q (through INV/BUF, at most 3 levels) to the first named net, then group by name with indices removed."""
import re, sys, collections
f = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
OUTP = {"Y", "Q", "QN", "CON", "SN", "GCLK"}
inst_re = re.compile(r"^\s*([A-Za-z_][\w$]*)\s+(\\\S+|[A-Za-z_][\w$]*)\s*\(\s*$")
pin_re = re.compile(r"\.(\w+)\s*\(\s*(.*?)\s*\)\s*,?\s*$")
asg_re = re.compile(r"^\s*assign\s+(.+?)\s*=\s*(.+?)\s*;\s*$")
norm = lambda n: re.sub(r"\s+", "", n.lstrip("\\"))
anon = lambda n: bool(re.fullmatch(r"_\d+_(\[\d+\])?", n)) or n in ("", "1'b0", "1'b1")
ins, drv = {}, {}; loads = collections.defaultdict(list); alias = collections.defaultdict(set)
cur = None; pins = {}
with open(f) as fh:
    for line in fh:
        if cur is None:
            m = asg_re.match(line)
            if m:
                a, b = norm(m.group(1)), norm(m.group(2)); alias[a].add(b); alias[b].add(a); continue
            m = inst_re.match(line)
            if m and m.group(1) not in ("module", "input", "output", "wire", "assign", "reg"):
                cur = (m.group(2).lstrip("\\"), m.group(1)); pins = {}
            continue
        m = pin_re.search(line)
        if m: pins[m.group(1)] = norm(m.group(2))
        if line.strip().startswith(");"):
            name, cell = cur; ins[name] = (cell, pins)
            for p, n in pins.items():
                if not n: continue
                if p in OUTP: drv[n] = name
                else: loads[n].append((name, p))
            cur = None
isreg = lambda c: any(k in c for k in ("DFF", "DHL", "DLL"))
isbuf = lambda c: any(k in c for k in ("BUF", "INV", "HB"))
def named(n, depth=3):
    """Starting from net n (itself / aliases / downstream through INV/BUF), find the first named net"""
    front = [n]; seen = set()
    for _ in range(depth + 1):
        nxt = []
        for x in front:
            if x in seen: continue
            seen.add(x)
            if not anon(x): return x
            for a in alias.get(x, ()):
                if not anon(a): return a
            for li, lp in loads.get(x, []):
                c, ps = ins[li]
                if isbuf(c) and ps.get("Y"): nxt.append(ps["Y"])
        front = nxt
    return None
cls = lambda n: re.sub(r"\[\d+\]", "[*]", n) if n else "(anonymous)"
# gated clock of each ICG -> (through buffers) -> registers
icgs = {i: ps for i, (c, ps) in ins.items() if "ICG" in c}
def gated(g):
    out = []; front = [g]; seen = set()
    while front:
        n = front.pop()
        if n in seen or not n: continue
        seen.add(n)
        for li, lp in loads.get(n, []):
            c, ps = ins[li]
            if isreg(c): out.append(li)
            elif isbuf(c) and ps.get("Y"): front.append(ps["Y"])
    return out
fan = sorted(((len(gated(ps.get("GCLK"))), i) for i, ps in icgs.items()), reverse=True)
print(f"netlist: {len(ins)} instances, {len(icgs)} clock-gating cells; largest {K}: " + ", ".join(f"{i} {n}" for n, i in fan[:K]))
for n, i in fan[:K]:
    ps = icgs[i]; regs = gated(ps.get("GCLK"))
    c = collections.Counter(cls(named(ins[r][1].get("QN") or ins[r][1].get("Q") or "")) for r in regs)
    print(f"\n== {i}: controls {n} registers, enable ENA = {ps.get('ENA')} ({named(ps.get('ENA', '')) or 'anonymous'})")
    print("   registers grouped by RTL name (top 15 groups):")
    for k, v in c.most_common(15): print(f"     {v:6d}  {k}")
    # trace the enable back 4 levels, list the named nets
    front = [ps.get("ENA")]; seen = set(); nm = collections.Counter(); srcreg = collections.Counter()
    for lv in range(6):
        nxt = []
        for x in front:
            if not x or x in seen: continue
            seen.add(x)
            for a in [x] + sorted(alias.get(x, ())):
                if not anon(a): nm[cls(a)] += 1
            d = drv.get(x)
            if d is None: continue
            dc, dps = ins[d]
            if isreg(dc): srcreg[cls(named(dps.get("QN") or dps.get("Q") or ""))] += 1; continue
            nxt += [m for p, m in dps.items() if p not in OUTP and m]
        front = nxt
    print("   named nets in the enable cone (6 levels back): " + ", ".join(f"{k} x{v}" for k, v in nm.most_common(8)))
    print("   source registers in the enable cone: " + ", ".join(f"{k} x{v}" for k, v in srcreg.most_common(8)))
