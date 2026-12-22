"""Worst-path classification (steps 1~3 of the six-step method): reads OpenSTA report_checks text (-fields {fanout cap slew input_pins}); for each path collects
   slack / endpoint type / logic levels / buffer levels / cell delay / wire delay / launch and capture clock arrival / RTL names on the path, then groups by (start module -> end module).
Usage: python3 path_stats.py <report.txt> [show the first N, default 15] [synthesized netlist netlist.v]
   With a netlist: start / end registers are labeled by the RTL name of their own output net (first named net via assign alias or downstream INV/BUF; same method as icg_who.py)."""
import re, sys, collections
txt = open(sys.argv[1]).read(); NSHOW = int(sys.argv[2]) if len(sys.argv) > 2 else 15
NETF = sys.argv[3] if len(sys.argv) > 3 else None
OUTP = {"Y", "Q", "QN", "CON", "SN", "GCLK", "QN0", "QN1"}
pin_re = re.compile(r"^\s*(?:\d+\s+[\d.]+\s+)?(?:[\d.]+\s+)?(-?[\d.]+)\s+(-?[\d.]+)\s+[\^v]\s+(\S+)\s+\((\S+)\)\s*$")
net_re = re.compile(r"^\s+(\S+) \(net\)\s*$")
anon = lambda n: bool(re.fullmatch(r"(_\d+_|net\d+|n\d+)(\[\d+\])?", n))
def mod(n):
    if not n: return "?"
    n = re.sub(r"\[\d+\]", "[*]", n)
    parts = n.split(".")
    return ".".join(parts[:-1]) if len(parts) > 1 else n
paths = []
for blk in re.split(r"(?=^Startpoint: )", txt, flags=re.M):
    if not blk.startswith("Startpoint:"): continue
    sp = re.search(r"Startpoint: (\S+) \(([^)]*)\)", blk); ep = re.search(r"Endpoint: (\S+) \(([^)]*)\)", blk)
    sl = re.search(r"(-?[\d.]+)\s+slack \((?:MET|VIOLATED)\)", blk)
    if not (sp and ep and sl): continue
    arr = blk.split("data arrival time")[0]
    req = blk.split("data arrival time")[1] if "data arrival time" in blk else ""
    lines = arr.splitlines()
    cell = wire = 0.0; lv = nb = 0; launch = None; nets = []; maxfo = 0
    for l in lines:
        m = pin_re.match(l)
        if m:
            d, t, inst_pin, c = float(m.group(1)), float(m.group(2)), m.group(3), m.group(4)
            pin = inst_pin.split("/")[-1] if "/" in inst_pin else ""
            if launch is None: launch = t; continue           # clock pin of the launching register = launch clock arrival
            if pin in OUTP:
                cell += d; lv += 1
                if re.match(r"(BUF|HB|INV|CKINV)", c): nb += 1
                fo = re.match(r"^\s*(\d+)\s", l)
                if fo: maxfo = max(maxfo, int(fo.group(1)))
            else: wire += d
            continue
        n = net_re.match(l)
        if n and not anon(n.group(1)): nets.append(n.group(1))
    cap = None
    pm = re.search(r"(-?[\d.]+)\s+clock \S+ \((?:rise|fall) edge\)", req)
    per = float(pm.group(1)) if pm else 0.0
    for l in req.splitlines():
        m = pin_re.match(l)
        if m: cap = float(m.group(2)) - per; break
    if cap is None:
        m = re.search(r"(-?[\d.]+)\s+(-?[\d.]+)\s+clock network delay \(propagated\)", req)
        if m: cap = float(m.group(2)) - per
    et = "gating check" if "gating" in ep.group(2) else ("SRAM/macro" if re.search(r"\.m(\.u)?$|MB\[", ep.group(1)) else ("output port" if "output" in ep.group(2) else "register"))
    paths.append(dict(sl=float(sl.group(1)), sp=sp.group(1), ep=ep.group(1), et=et, lv=lv, nb=nb, cell=cell, wire=wire,
                      la=launch, ca=cap, fo=maxfo, s0=mod(nets[0] if nets else ""), s1=mod(nets[-1] if nets else ""), nets=nets))
def load_names(f, want):
    """Synthesized netlist: instance -> RTL name of its output net (only for instances in want)"""
    inst_re = re.compile(r"^\s*([A-Za-z_][\w$]*)\s+(\\\S+|[A-Za-z_][\w$]*)\s*\(\s*$")
    pr = re.compile(r"\.(\w+)\s*\(\s*(.*?)\s*\)\s*,?\s*$"); ar = re.compile(r"^\s*assign\s+(.+?)\s*=\s*(.+?)\s*;\s*$")
    norm = lambda n: re.sub(r"\s+", "", n.lstrip("\\"))
    ins = {}; loads = collections.defaultdict(list); alias = collections.defaultdict(set); cur = None; pins = {}
    for line in open(f):
        if cur is None:
            m = ar.match(line)
            if m: a_, b_ = norm(m.group(1)), norm(m.group(2)); alias[a_].add(b_); alias[b_].add(a_); continue
            m = inst_re.match(line)
            if m and m.group(1) not in ("module", "input", "output", "wire", "assign", "reg"): cur = (m.group(2).lstrip("\\"), m.group(1)); pins = {}
            continue
        m = pr.search(line)
        if m: pins[m.group(1)] = norm(m.group(2))
        if line.strip().startswith(");"):
            ins[cur[0]] = (cur[1], pins)
            for p, n in pins.items():
                if n and p not in OUTP: loads[n].append(cur[0])
            cur = None
    def named(n):
        front = [n]; seen = set()
        for _ in range(4):
            nxt = []
            for x in front:
                if x in seen or not x: continue
                seen.add(x)
                if not anon(x): return x
                for a2 in alias.get(x, ()):
                    if not anon(a2): return a2
                for li in loads.get(x, []):
                    c, ps = ins[li]
                    if re.match(r"(BUF|HB|INV|CKINV)", c) and ps.get("Y"): nxt.append(ps["Y"])
            front = nxt
        return None
    out = {}
    for w in want:
        if w in ins:
            c, ps = ins[w]
            out[w] = named(ps.get("QN") or ps.get("Q") or ps.get("GCLK") or "") or (c if "ICG" in c else None)
    return out
if NETF:
    nm = load_names(NETF, {p["sp"] for p in paths} | {p["ep"] for p in paths})
    for p in paths:
        cls = lambda n: re.sub(r"\[\d+\]", "[*]", n)
        p["s0"] = cls(nm[p["sp"]]) if nm.get(p["sp"]) else p["s0"]
        e = nm.get(p["ep"])
        p["s1"] = cls(e) if e else (cls(p["ep"]) if p["et"] == "SRAM/macro" else p["s1"])
print(f"{len(paths)} paths (worst 1 per endpoint)")
if not paths: sys.exit(1)
P = sorted(paths, key=lambda p: p["sl"])
f = lambda x: f"{x:.0f}" if x is not None else "?"
print(f"{'slack':>7s} {'endpoint':12s} {'levels':>6s} {'bufs':>4s} {'cell ps':>7s} {'wire ps':>7s} {'launch':>6s} {'capture':>7s} {'skew':>5s} {'max fo':>6s}  start module -> end module")
for p in P[:NSHOW]:
    sk = (p["ca"] - (p["la"] or 0)) if (p["ca"] is not None and p["la"] is not None) else None
    print(f"{p['sl']:7.1f} {p['et']:6s} {p['lv']:4d} {p['nb']:4d} {p['cell']:7.0f} {p['wire']:7.0f} {f(p['la']):>6s} {f(p['ca']):>6s} {f(sk):>5s} {p['fo']:6d}  {p['s0']} -> {p['s1']}")
print("\ngrouped by (start module -> end module, endpoint type):")
g = collections.defaultdict(list)
for p in P: g[(p["s0"], p["s1"], p["et"])].append(p)
for k, v in sorted(g.items(), key=lambda kv: min(p["sl"] for p in kv[1]))[:20]:
    ws = min(p["sl"] for p in v); n = len(v)
    al = sum(p["lv"] for p in v) / n; ab = sum(p["nb"] for p in v) / n
    ac = sum(p["cell"] for p in v) / n; aw = sum(p["wire"] for p in v) / n
    print(f"   {n:3d} paths  worst {ws:7.1f}  mean levels {al:4.1f} (buffers {ab:4.1f})  cell {ac:5.0f} / wire {aw:5.0f} ps  {k[0]} -> {k[1]}  [{k[2]}]")
tot_c = sum(p["cell"] for p in P); tot_w = sum(p["wire"] for p in P)
print(f"\nall {len(P)}: cell delay {100*tot_c/max(1,tot_c+tot_w):.0f}% / wire delay {100*tot_w/max(1,tot_c+tot_w):.0f}%; buffers / inverters share of logic levels {100*sum(p['nb'] for p in P)/max(1,sum(p['lv'] for p in P)):.0f}%")
print("endpoint types: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(p["et"] for p in P).most_common()))
