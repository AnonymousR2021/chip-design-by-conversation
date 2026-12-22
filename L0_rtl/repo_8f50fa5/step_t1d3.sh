#!/bin/bash
# T1d-3: fixes the idle-power calculation and recompares before/after gating (power recomputed only, existing netlists, no resynthesis / placement).
#   Reason: T1d-1/2 idle power used set_power_activity -global, and in OpenSTA global overrides all nets and skips propagation,
#   so gated clocks (ICG output = clock x enable duty cycle) were not computed and were treated as full-speed clocks -> with 99% gating coverage the idle power even rose slightly.
#   Now: idle = inputs not toggling (duty 0), the rest propagated by OpenSTA. Before gating (out_t1d) and after gating (out_t1d2) recomputed with the same method.
#   New SYN_PWRONLY=1: read netlist -> clocks -> power, no placement (wire capacitance not counted, for before/after comparison).
cd ~/chip3 || exit 1
[ "$(md5sum < syn/run_syn.py | cut -d' ' -f1)" = "086894d6f0d657641dd9639fea13da33" ] || { echo "syn/run_syn.py differs from my version (T1d-1), not overwriting"; tar czf "${DL:-$HOME/Downloads}/t1d3_src_now.tgz" syn/run_syn.py syn/run_s7.sh; exit 1; }
for d in syn/out_t1d syn/out_t1d2; do for m in pf_gemm pf_nq pf_pj pf_mlp pf_kv pf_attn; do [ -f $d/$m/netlist.v ] || { echo "$d/$m/netlist.v missing"; exit 1; }; done; done
mkdir -p bak_t1d3 && cp syn/run_syn.py syn/run_s7.sh bak_t1d3/
cp t1d3/syn/run_syn.py syn/
grep -q "SYN_PWRONLY" syn/run_s7.sh || sed -i 's/-e SYN_CG /-e SYN_CG -e SYN_PWRONLY /' syn/run_s7.sh
grep -q "SYN_PWRONLY" syn/run_s7.sh || { echo "run_s7.sh was not changed"; cp bak_t1d3/* syn/; exit 1; }
export SYN_CG=1 SYN_STA_ONLY=1 SYN_PWRONLY=1 SYN_TLIM=3600
for d in out_t1d out_t1d2; do
  for b in "pf_gemm pf_nq pf_pj" "pf_mlp pf_kv pf_attn"; do
    SYN_OUTD=syn/$d ./syn/run_s7.sh $b > /dev/null 2>&1; cat syn/s7_out.txt >> t1d3_$d.txt
  done
done
grep -a "failed\|error\|unset_power" t1d3_out_t1d*.txt | head -5
python3 - <<'PY' | tee t1d3_summary.txt
import re
def load(f):
    r = {}
    for l in open(f, errors="ignore"):
        m = re.match(r".*SYN\[asap7\] (\S+) \(.*?\): area (\d+) um\^2; (.*)", l)
        if not m: continue
        rest = m.group(3)
        cg = re.search(r"of which (\d+) \((\d+)%\)", rest)
        pi = re.search(r"idle power \(.*?\) (.*?)(;|$)", rest)
        comp = dict((k, float(v)) for k, v in re.findall(r"(Sequential|Combinational|Clock|Macro|Total) ([\d.]+) mW", pi.group(1))) if pi else {}
        r[m.group(1)] = (cg.group(2) if cg else "?", comp)
    return r
a, b = load("t1d3_out_t1d.txt"), load("t1d3_out_t1d2.txt")
print("== idle power (fixed method, wires not included; inputs not toggling, clock running at 1 GHz), before gating T1d-1 -> after gating T1d-2")
for k in ["pf_gemm", "pf_nq", "pf_pj", "pf_mlp", "pf_kv", "pf_attn"]:
    if k not in a or k not in b or "Total" not in a[k][1] or "Total" not in b[k][1]: print(f"{k:8s} results missing"); continue
    x, y = a[k][1], b[k][1]
    print(f"{k:8s} gating {a[k][0]:>3s}% -> {b[k][0]:>3s}% | idle {x['Total']:7.3f} -> {y['Total']:7.3f} mW (down {(1 - y['Total'] / x['Total']) * 100:4.0f}%) | "
          f"flip-flops {x.get('Sequential', 0):.3f} -> {y.get('Sequential', 0):.3f}, clock net {x.get('Clock', 0):.3f} -> {y.get('Clock', 0):.3f}, SRAM {x.get('Macro', 0):.3f} -> {y.get('Macro', 0):.3f}")
ga, gb = a.get("pf_gemm", (0, {}))[1].get("Total"), b.get("pf_gemm", (0, {}))[1].get("Total")
if ga and gb: print(f"MAC array at full size (262144 MAC = 2048 x this slice) idle estimate: {ga * 2048 / 1000:.1f} W -> {gb * 2048 / 1000:.1f} W")
PY
n=$(grep -c "mW (down" t1d3_summary.txt)
if [ "$n" -ge 1 ]; then git add syn/run_syn.py syn/run_s7.sh step_t1d3.sh t1d3_summary.txt && git commit -qm "T1d-3: fixed idle-power method (no -global, gated clocks propagate), before/after gating comparison" && git log --oneline | head -1
else echo "no results, restoring the original files"; cp bak_t1d3/* syn/; fi
