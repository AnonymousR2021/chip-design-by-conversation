# Round 22: insert clock gates with enable tied to 1 for flip-flops whose "clock comes directly from clk (not through a clock gate)", so all flip-flop clocks have the same structure
#   (root clock tree -> clock gate -> short subtree -> flip-flop). Worst hold path of round 21: start point not through a gate (clock arrives at 761 ps), end point through 1 (929 ps).
# Usage: python3 icg_ungated.py <netlist> <netlist with src, or -> <output netlist> [group size, default 64] [--dry]
#   How they are found: clk and its aliases (assign X = clk; propagated level by level; after flattening each keep_hierarchy instance has one .clk alias) connected directly to a flip-flop CLK pin are ungated.
#   Grouping: first by clock net (same alias = same keep_hierarchy instance, physically together already); those on clk itself further by RTL source (file:line); at most N per group.
#   One ICGx2_ASAP7_75t_R per group: .CLK(original clock net) .ENA(TIEHI) .SE(TIELO) .GCLK(new net); the CLK of the group's flip-flops is moved to the new net. Function unchanged (clock always on).
import sys, re, collections
args = [a for a in sys.argv[1:] if not a.startswith("--")]; DRY = "--dry" in sys.argv
POSF = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--pos=")), None)   # flip-flop coordinates (name x y); if given, group by position
net_in, src_in, net_out = args[0], args[1], args[2]; GN = int(args[3]) if len(args) > 3 else 64
t = open(net_in).read()
mods = re.findall(r"^module\s+(\S+)", t, re.M)
if len(mods) != 1: sys.exit(f"ICGU FAIL: netlist has {len(mods)} modules, should have only 1 (flattened)")
def nm(s): return s.strip().rstrip(";").strip()
# clock aliases: assign A = B; where B is clk or a known alias
asg = collections.defaultdict(list)
for a, b in re.findall(r"^\s*assign\s+(\\\S+|\S+)\s*=\s*(\\\S+|\S+)\s*;", t, re.M):
    asg[nm(b)].append(nm(a))
CK = {"clk"}; todo = ["clk"]
while todo:
    x = todo.pop()
    for y in asg.get(x, []):
        if y not in CK: CK.add(y); todo.append(y)
# cell instance blocks
CELL = re.compile(r"^(\s*)(\w+)\s+(\\\S+\s|\S+)\s*\((.*?)\);", re.M | re.S)
CLKP = re.compile(r"\.CLK\(\s*(\\\S+\s|[^)\s]+)\s*\)")
ff = []; nff = 0; nicg = 0
for m in CELL.finditer(t):
    typ, inst, body = m.group(2), nm(m.group(3)), m.group(4)
    if typ.startswith("ICG"): nicg += 1
    if not re.match(r"(DFF|SDF|ASYNC_DFF)", typ): continue
    nff += 1
    c = CLKP.search(body)
    if c and nm(c.group(1)) in CK: ff.append((inst, nm(c.group(1)), m.start(4) + c.start(1), m.start(4) + c.end(1)))
# RTL source (in the src netlist, the (* src = "..." *) before each instance)
src = {}
if src_in != "-":
    s = open(src_in).read()
    for a, inst in re.findall(r'\(\*\s*src\s*=\s*"([^"]*)"\s*\*\)\s*\n\s*\w+\s+(\\\S+\s|\S+)\s*\(', s):
        mm = re.match(r"([^:|]+:\d+)", a); src[nm(inst)] = mm.group(1) if mm else a
groups = collections.defaultdict(list)
for inst, ck, a, b in ff:
    key = ck if ck != "clk" else "clk@" + src.get(inst, "?")
    groups[key].append((inst, ck, a, b))
POS = {}
if POSF:
    for l in open(POSF):
        p = l.split()
        if len(p) == 3: POS[p[0].replace("\\", "")] = (float(p[1]), float(p[2]))
def split(g):                                   # repeatedly halve by coordinates (along the wider spread) until each group <= GN
    if len(g) <= GN: return [g]
    xs = [POS[i[0].replace("\\", "")] for i in g]
    ax = 0 if (max(x for x, _ in xs) - min(x for x, _ in xs)) >= (max(y for _, y in xs) - min(y for _, y in xs)) else 1
    g = [i for _, i in sorted(zip(xs, g), key=lambda z: z[0][ax])]
    h = len(g) // 2; return split(g[:h]) + split(g[h:])
chunks = []; npos = 0; spans = []
for k in sorted(groups):
    g = sorted(groups[k])
    gp = [i for i in g if i[0].replace("\\", "") in POS]; gn = [i for i in g if i[0].replace("\\", "") not in POS]
    npos += len(gp)
    for c in (split(gp) if gp else []):
        chunks.append((k, c))
        xy = [POS[i[0].replace("\\", "")] for i in c]
        spans.append(max(x for x, _ in xy) - min(x for x, _ in xy) + max(y for _, y in xy) - min(y for _, y in xy))
    for i in range(0, len(gn), GN): chunks.append((k, gn[i:i + GN]))
if POSF:
    spans.sort()
    print(f"ICGU grouping by position: coordinates for {npos} / {len(ff)}; group span (width + height, coordinate units) median {spans[len(spans) // 2] if spans else 0:.0f}, max {spans[-1] if spans else 0:.0f}")
sz = [len(c) for _, c in chunks]
print(f"ICGU flip-flops {nff}, existing clock gates {nicg}; clock-net aliases {len(CK)} (incl. clk)")
print(f"ICGU ungated flip-flops {len(ff)} -> {len(groups)} classes (by clock net / RTL source), split into {len(chunks)} groups (at most {GN} each), per group mean {sum(sz) / max(1, len(sz)):.1f} min {min(sz) if sz else 0} max {max(sz) if sz else 0}")
srcn = sum(1 for i, _, _, _ in ff if i in src); print(f"ICGU RTL source found for {srcn} / {len(ff)}")
big = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:6]
for k, v in big: print(f"ICGU   class {k[:90]}: {len(v)}")
if DRY: sys.exit(0)
# rewrite the netlist: replace CLK connections from back to front, then add wires and clock gates before endmodule
rep = []
for gi, (k, c) in enumerate(chunks):
    for inst, ck, a, b in c: rep.append((a, b, f"icgu_gclk_{gi}"))
rep.sort(reverse=True); out = t
for a, b, new in rep: out = out[:a] + new + (" " if out[b - 1] == " " and out[a] == "\\" else "") + out[b:]
wires, add = [], []
for gi, (k, c) in enumerate(chunks):
    ck = c[0][1]; cks = ck + " " if ck.startswith("\\") else ck
    wires.append(f"  wire icgu_gclk_{gi};"); wires.append(f"  wire icgu_hi_{gi};"); wires.append(f"  wire icgu_lo_{gi};")
    # constants use TIE cells (writing 1'b1 directly makes OpenROAD treat it as the power net one_, and detailed routing reports DRT-0305)
    add.append(f"  TIEHIx1_ASAP7_75t_R icgu_th_{gi} ( .H(icgu_hi_{gi}) );")
    add.append(f"  TIELOx1_ASAP7_75t_R icgu_tl_{gi} ( .L(icgu_lo_{gi}) );")
    add.append(f"  ICGx2_ASAP7_75t_R icgu_{gi} ( .CLK({cks}), .ENA(icgu_hi_{gi}), .SE(icgu_lo_{gi}), .GCLK(icgu_gclk_{gi}) );")
h = out.index(";", out.index("module")) + 1                      # end of the module header (port list): wires are declared before use
out = out[:h] + "\n  // ---- icg_ungated.py: output wires of the always-on clock gates\n" + "\n".join(wires) + out[h:]
i = out.rindex("endmodule")
out = out[:i] + "  // ---- icg_ungated.py: always-on clock gates for ungated flip-flops\n" + "\n".join(add) + "\n" + out[i:]
open(net_out, "w").write(out)
# self-check: count again
o = open(net_out).read(); left = 0; nff2 = 0
for m in CELL.finditer(o):
    if not re.match(r"(DFF|SDF|ASYNC_DFF)", m.group(2)): continue
    nff2 += 1; c = CLKP.search(m.group(4))
    if c and nm(c.group(1)) in CK: left += 1
nicg2 = len(re.findall(r"^\s*ICG\w*\s", o, re.M))
print(f"ICGU done: flip-flops {nff2} (should = {nff}), ungated left {left} (should be 0), clock gates {nicg2} (should = {nicg} + {len(chunks)})")
nhi = len(re.findall(r"^\s*TIEHIx1_ASAP7_75t_R icgu_th_", o, re.M)); nlo = len(re.findall(r"^\s*TIELOx1_ASAP7_75t_R icgu_tl_", o, re.M))
c1 = len(re.findall(r"1'b1", o))
print(f"ICGU constant cells: TIEHI {nhi}, TIELO {nlo} (should be {len(chunks)} each); no 1'b1 constants in the added part")
ok = nff2 == nff and left == 0 and nicg2 == nicg + len(chunks) and nhi == nlo == len(chunks) and "1'b1" not in "\n".join(add)
print("ICGU OK" if ok else "ICGU FAIL"); sys.exit(0 if ok else 1)
