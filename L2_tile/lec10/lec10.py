# lec10: proves that the u_dl registers copied by cp10 (u_dlc_<n>) are equivalent to the originals, and writes a "merged back" netlist for LEC.
#   tilev10c 6_final LEC: design1 (1_synth) has 8068 boundary points, design2 (6_final) 8542; 8068 match by name -> the extra 474 = copies.
#   (1) Structural check: every copy must have exactly one original register: same flip-flop type, D on the same net (clock net may differ -- copies hang on other clock buffers;
#       only checked to be on the clock tree: clock net name starts with clknet / clk_). Same D + same clock -> same value stored every cycle.
#   (2) Merge back: delete the copy and replace its output net with the original register's output net (inverters after the copy, u_dlc_<n>_s<j>, are kept and driven by the original),
#       so the boundary points are the same as in 1_synth again, and LEC checks that all remaining logic (incl. the copied inverter chains and the moved hard-block pins) is equivalent to the synthesized netlist.
#   Usage: python3 lec10.py <6_final_lec.v> <output: merged netlist>     (runs on Python 3.9)
import re, sys, collections

src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()

# instance: a line starting "<master> <name> (" ... ");"   names may be escaped (\xxx ending with one space)
INST = re.compile(r'(?m)^[ \t]*([A-Za-z_][\w]*)[ \t]+(\\\S+[ \t]|[A-Za-z_][\w$]*)[ \t]*\((.*?)\);[ \t]*\n?', re.S)
PIN = re.compile(r'\.(\w+)\(([^()]*)\)')
dffs = []          # (master, name, pins, span)
bufin = {}         # non-inverting buffers: output net -> input net (repair during routing may have inserted buffers on the D net, so the D of original and copy are no longer the same net)
for m in INST.finditer(text):
    master, name, body = m.group(1), m.group(2).strip(), m.group(3)
    if master in ("module", "endmodule"):
        continue
    pins = {p: n.strip() for p, n in PIN.findall(body)}
    if re.match(r'(BUF|HB)', master) and "A" in pins and "Y" in pins:
        bufin[pins["Y"]] = pins["A"]
    if master.startswith("DFF"):
        dffs.append((master, name, pins, m.span()))
def root(n):
    k = 0
    while n in bufin and k < 50:
        n = bufin[n]; k += 1
    return n, k
clones = [d for d in dffs if re.fullmatch(r'(u_dlc|u_selc)_\d+', d[1])]
others = [d for d in dffs if not re.fullmatch(r'(u_dlc|u_selc)_\d+', d[1])]
byD = collections.defaultdict(list)
for d in others:
    if "D" in d[2]:
        byD[(d[0], root(d[2]["D"])[0])].append(d)
print(f"LEC10 flip-flops {len(dffs)}, of which copies u_dlc_* {len(clones)}")

bad = []; pairs = []; clkcls = collections.Counter(); origcls = collections.Counter(); nthru = 0
for c in clones:
    master, name, pins, span = c
    if not all(k in pins for k in ("D", "CLK", "QN")):
        bad.append(f"{name}: incomplete pins {sorted(pins)}"); continue
    rd, k = root(pins["D"]); nthru += bool(k)
    cand = byD.get((master, rd), [])
    if len(cand) != 1:
        bad.append(f"{name}: D={pins['D']} found {len(cand)} original registers of the same type and D (should be 1)"); continue
    o = cand[0]
    if "QN" not in o[2]:
        bad.append(f"{name}: original register {o[1]} has no QN"); continue
    ck = pins["CLK"]
    if not re.match(r'\\?(clknet|clk_)', ck):
        bad.append(f"{name}: clock net {ck} does not look like it is on the clock tree")
    clkcls[re.sub(r'\d+', '#', ck)] += 1
    origcls[re.sub(r'\[\d+\]', '[]', o[1])[:20]] += 1
    pairs.append((c, o))
print(f"LEC10 structural check: {len(pairs)} / {len(clones)} have a unique original register of the same type with the same D source (only through non-inverting buffers) ({nthru} with D through buffers); {len(bad)} problems")
for b in bad[:10]:
    print("LEC10   problem: " + b)
print("LEC10 clock nets of the copies (digits replaced by #): " + ", ".join(f"{k} {v}" for k, v in clkcls.most_common(6)))
print("LEC10 original registers (first 20 chars of name): " + ", ".join(f"{k} {v}" for k, v in origcls.most_common(4)))
if bad:
    print("LEC10 structural check failed, no merged netlist written <<<"); sys.exit(1)

# merge back: delete instances from back to front (spans stay valid), then delete wire declarations, then rename nets
spans = sorted([c[3] for c, o in pairs], reverse=True)
out = text
for a, b in spans:
    out = out[:a] + out[b:]
nrep = 0; nwire = 0
for c, o in pairs:
    cq = c[2]["QN"]; oq = o[2]["QN"]
    new = oq + " " if oq.startswith("\\") else oq
    # wire declarations (a separate line "wire u_dlcn_1_0;")
    out, k = re.subn(r'(?m)^[ \t]*wire[ \t]+' + re.escape(cq) + r'[ \t]*;[ \t]*\n', '', out); nwire += k
    out, k = re.subn(r'(?<![\w$\\])' + re.escape(cq) + r'(?![\w$\[])', lambda m: new, out); nrep += k
left = len(re.findall(r'(?m)^[ \t]*DFF\S*[ \t]+(?:u_dlc|u_selc)_\d+[ \t]*\(', out))
print(f"LEC10 merged back: deleted {len(spans)} copies, deleted {nwire} wire declarations, reconnected {nrep} pins (= inputs of the first stage after the copies); u_dlc_ flip-flops left {left} (should be 0)")
if left or nrep < len(pairs):
    print("LEC10 merge back incomplete <<<"); sys.exit(1)
open(dst, "w").write(out)
print(f"LEC10 wrote {dst}")
