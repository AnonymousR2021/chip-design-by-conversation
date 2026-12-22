import sys, re, collections
t = open(sys.argv[1], errors="replace").read(); S = collections.defaultdict(list)
for sec in re.split(r"^==SIDE ", t, flags=re.M)[1:]:
    s = sec.split()[0]; rest = sec.split("data arrival time", 1)
    if len(rest) < 2: continue
    pat = r"([-\d.]+)\s+[\^v]\s+u/clk\b" if s == "M" else r"([-\d.]+)\s+[\^v]\s+\S+/CLK \("
    m = re.findall(pat, rest[1])
    if m: S[s].append(float(m[0]))
name = {"L": "left channel", "R": "right channel", "T": "top channel", "B": "bottom channel", "M": "hard-block clk pin"}
for s in "LRTBM":
    if S[s]: print(f"   clock arrival {name[s]:6s}: " + " ".join(f"{v:.0f}" for v in S[s]) + " ps" + ("  (plus 1205 ~ 1704 ps inside the hard block)" if s == "M" else ""))
