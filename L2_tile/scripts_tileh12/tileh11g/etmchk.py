# computed from the report: arrival time required by the abstract (relative to u/clk arrival) = data required time - time on the u/clk line
import sys, re
ref = {("aw_row?0?", "max"): 1929, ("ms_rv", "max"): 1917, ("cfg_res", "max"): 2757,
       ("aw_row?0?", "min"): 1282, ("ms_rv", "min"): 1319, ("cfg_res", "min"): 1419}
t = open(sys.argv[1], errors="replace").read()
print(f"   {'port':10s} {'chk':4s} {'u/clk lat':>10s} {'required':>9s} {'abstract: rel u/clk':>16s} {'full hb':>9s} {'diff':>7s}")
for sec in re.split(r"^==ETM ", t, flags=re.M)[1:]:
    h = sec.split("==", 1)[0].split(); p, d = h[0], h[1]
    if "EERR" in sec[:300]: print(f"   {p:10s} {d:4s} error: " + sec.split("EERR", 1)[1].splitlines()[0][:80]); continue
    cap = sec.split("data arrival time", 1)[-1]
    uc = re.findall(r"([-\d.]+)\s+[\^v]\s+u/clk\b", cap); rq = re.findall(r"([-\d.]+)\s+data required time", sec)
    lib = re.findall(r"([-\d.]+)\s+[-\d.]+\s+library (setup|hold) time", sec)
    lat = re.findall(r"([-\d.]+)\s+[-\d.]+\s+.*(?:latency|clock tree|insertion).*", cap)
    if not uc or not rq: print(f"   {p:10s} {d:4s} u/clk or required not read"); continue
    ed = re.findall(r"[-\d.]+\s+([-\d.]+)\s+clock clk \(rise edge\)", cap); E = float(ed[0]) if ed else 0.0
    u = float(uc[0]) - E                 # clock latency to u/clk (capture edge itself removed; the setup check is 1 period)
    f = ref.get((p, d)); r = float(rq[0]); rel = r - u        # required time relative to "launch edge 0 + hard-block clk-pin latency"; same reference as the full hard block (clk-pin edge = 0)
    print(f"   {p:10s} {d:4s} {u:10.1f} {r:9.1f} {rel:16.1f} {f:9d} {rel - f:7.1f}   lib {lib[0][1] if lib else '?'} {lib[0][0] if lib else '?'}" + (f"  latency line {lat}" if lat else ""))
