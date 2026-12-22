import sys, re, collections
log, outdir = sys.argv[1], sys.argv[2]
t = open(log, errors="replace").read()
if "GDIAG_BEGIN" not in t:
    print("   diagnosis did not run (no GDIAG_BEGIN in 5_1_grt.log) <<<"); sys.exit(0)
if "GDIAG_DONE" not in t: print("   diagnosis did not finish (no GDIAG_DONE) <<<")
errs = re.findall(r"^GDIAG_ERR.*$", t, re.M)
for e in errs[:8]: print("   " + e + "  <<<")
if len(errs) > 8: print(f"   ... {len(errs)} GDIAG_ERR in total")
lines = re.findall(r"^GDIAG .*$", t, re.M)
open(f"{outdir}/gdiag_lines.txt", "w").write("\n".join(lines) + "\n")
reps = re.findall(r"^GDIAG_REP (\S+)\n(.*?)^GDIAG_REP_END", t, re.M | re.S)
open(f"{outdir}/gdiag_rep.txt", "w").write("".join(f"=== {n}\n{b}\n" for n, b in reps))
for l in lines:
    if l.startswith("GDIAG GROUPS"): print("   " + l[6:])
comp = [l.split("|")[0].split()[2:] for l in lines if l.startswith("GDIAG COMP")]
if comp: print("   u_s2 flip-flops (core: rise/fall/other): " + "; ".join(f"{c[0]}: {c[2]}/{c[4]}/{c[6]}" for c in comp))
num = lambda x: None if x == "none" else float(x)
grp = lambda p: re.sub(r"\\?\[\d+\\?\]$", "", p.split("/")[-1])
core = {}
for l in lines:
    f = l.split()
    if f[1] == "CORE": core[(f[2], f[3], int(f[4]))] = (num(f[6]), grp(f[7]) if len(f) > 7 else "?", int(f[5]))
ks = sorted({k for _, _, k in core})
cols = [("wc", "max", "SS setup"), ("wc", "min", "SS hold"), ("bc", "max", "FF setup"), ("bc", "min", "FF hold")]
fs = lambda v: "   none" if v is None else f"{v:7.1f}"
if core:
    print("   glue s3 -> core, worst per core (slack ps / endpoint pin group):")
    print("     core " + "".join(f"| {n:22s}" for _, _, n in cols))
    for k in ks:
        print(f"     {k:2d} " + "".join(f"| {fs(core.get((c, x, k), (None, '', 0))[0])} {core.get((c, x, k), (None, '-', 0))[1]:14s}" for c, x, _ in cols))
pin = collections.defaultdict(lambda: (None, 0, None))
for l in lines:
    f = l.split()
    if f[1] == "PIN":
        key = (f[2], f[3], f[5]); s = float(f[7]); m, n, k = pin[key]
        pin[key] = (s, int(f[6]), int(f[4])) if m is None or s < m else (m, n, k)
for c, x, nm in cols:
    rows = sorted(((v[0], g, v[1], v[2]) for (cc, xx, g), v in pin.items() if cc == c and xx == x), key=lambda r: r[0])
    if rows: print(f"   {nm} worst pin groups (worst over the 8 cores): " + "; ".join(f"{g} {s:.1f} (core {k}, {n} pins)" for s, g, n, k in rows[:6]) + f"; best group {rows[-1][1]} {rows[-1][0]:.1f}")
clk = {}
for l in lines:
    f = l.split()
    if f[1] == "CLK" and "none" not in f[5:9]:
        le, ce, la, ca = map(float, f[5:9]); clk[(f[2], f[3], int(f[4]))] = (la - le, ca - ce, le, ce, f[10])
if clk:
    print("   clocks (full clock report of each core's worst setup path): glue s3 clock arrival G / core clk arrival C / G - C;  SS / FF ratio")
    for k in ks:
        a, b = clk.get(("wc", "max", k)), clk.get(("bc", "max", k))
        s = f"     core {k}: "
        if a: s += f"SS G {a[0]:7.1f} C {a[1]:7.1f} G-C {a[0]-a[1]:7.1f} lib setup {a[4]:>7s} | "
        if b: s += f"FF G {b[0]:7.1f} C {b[1]:7.1f} G-C {b[0]-b[1]:7.1f} lib setup {b[4]:>7s}"
        if a and b and b[1] and (b[0] - b[1]): s += f" | ratio C {a[1]/b[1]:.3f} G-C {(a[0]-a[1])/(b[0]-b[1]):.3f}"
        print(s)
    for c in ("wc", "bc"):
        h = [(k, clk[(c, "min", k)]) for k in ks if (c, "min", k) in clk]
        if h: print(f"   hold paths ({c}) launch / capture edge: " + "; ".join(f"{k}: {v[2]:.1f}/{v[3]:.1f}" for k, v in h[:3]) + (" ..." if len(h) > 3 else ""))
dcd = [l.split() for l in lines if l.startswith("GDIAG DCD")]
for c in ("wc", "bc"):
    d = [f for f in dcd if f[2] == c]
    if d: print(f"   glue duty-cycle distortion {c} (fall insertion - rise insertion, same core u_s2): " + "; ".join(f"{f[3]}: {f[6]}" if f[6] != "none" else f"{f[3]}: none ({' '.join(f[7:])})" for f in d))
print(f"   diagnostic lines {len(lines)} -> {outdir}/gdiag_lines.txt; full reports {len(reps)} -> {outdir}/gdiag_rep.txt")
