"""Number of registers directly controlled by each clock gate (ICG) in the synthesized netlist (the synthesized netlist has no clock buffers). Usage: python3 icg_fanout.py <netlist.v> [limit]
   Output: clock-gate count, fanout distribution, the 10 largest; last line 'ICGFAN OK/BAD max N' (OK only if max fanout < limit)."""
import re, sys, collections
f, lim = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10000
inst_re = re.compile(r"^\s*([A-Za-z_][\w$]*)\s+(\\\S+|[A-Za-z_][\w$]*)\s*\(\s*$")
pin_re = re.compile(r"\.(\w+)\s*\(\s*(.*?)\s*\)\s*,?\s*$")
gclk = {}; clkuse = collections.Counter(); cur = None; pins = {}
with open(f) as fh:
    for line in fh:
        if cur is None:
            m = inst_re.match(line)
            if m and m.group(1) not in ("module", "input", "output", "wire", "assign"): cur = (m.group(2).lstrip("\\"), m.group(1)); pins = {}
            continue
        m = pin_re.search(line)
        if m: pins[m.group(1)] = m.group(2).lstrip("\\").strip()
        if line.strip().startswith(");"):
            name, cell = cur
            if "ICG" in cell and "GCLK" in pins: gclk[name] = pins["GCLK"]
            elif any(k in cell for k in ("DFF", "DHL", "DLL")) and pins.get("CLK"): clkuse[pins["CLK"]] += 1
            cur = None
fo = sorted(((clkuse.get(n, 0), i) for i, n in gclk.items()), reverse=True)
v = [a for a, _ in fo]
print(f"{len(fo)} clock gates, controlling {sum(v)} registers in total")
if v:
    for lo, hi in ((0, 10), (10, 100), (100, 1000), (1000, 5000), (5000, 10000), (10000, 10**9)):
        print(f"   fanout {lo:>5}-{hi if hi < 10**9 else '':<5}: {sum(1 for a in v if lo <= a < hi):5d}")
    print("   10 largest: " + ", ".join(f"{i} {a}" for a, i in fo[:10]))
mx = v[0] if v else 0
print(f"ICGFAN {'OK' if mx < lim else 'BAD'} max {mx} (limit {lim})")
