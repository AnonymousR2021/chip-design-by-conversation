#!/bin/bash
#SBATCH -J npu_signoff
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o logs/signoff_%j.txt
# Power step 2 + signoff STA (industry signoff practice: post-route netlist + extracted parasitics (SPEF) + propagated clocks (real clock tree) + simulated toggle rates):
#   Inputs: 6_final.v / 6_final.sdc / 6_final.spef of the GDS job, gem.vcd / stats.txt from step 1
#   1) VCD -> toggle-rate annotation (pwr_annot.py, matched by name to the nets of the post-route netlist)
#   2) OpenSTA, TT typical-corner libraries (ORFS uses the FF fast corner for place and route by default; timing is rechecked here at TT, the same corner as synthesis):
#      a. signoff timing: WNS / TNS / clock skew          b. idle power (clock running, data static)          c. active power (real toggles of the VCD window)
#   Signoff version (from round 4): period read from 6_final.sdc (fallback round 1400 ps / round 4 1000 ps), frequency / throughput computed from it; results in <GDS dir>/signoff/.
#   The VCD is from the F2-c RTL simulation: the per-bank write registers added in F2-e are not in the VCD; OpenSTA propagates toggle rates forward from the annotated signals.
#   Read order: TT libraries first, then 6_final.odb (contains tech / cells / routing; same as review rev3, already working on the server). The first version read verilog + link_design and hit ORD-2010 (no tech LEF).
#   Version 3: reported separately by launch / capture clock (industry signoff style): internal clk->clk (the hard block's own capability, incl. SRAM / clock gates) | input vclk->clk | output clk->vclk.
#     I/O use the virtual clock vclk (latency 1150 ps, measured at the FF corner); the internal clock tree is slower at TT, so I/O slack depends on the top-level budget and is looked at separately.
#   The repository is not changed.
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
CH=$(readlink -f $NPU/chip3); cd $CH || exit 1
SIF=$NPU/images/orfs.sif
G=${GDSDIR:?set the GDS directory with GDSDIR=...}; RS=$G/orfs/results/asap7/gemm16x16x8/base; P=$CH/syn/pwr_F2-c
echo "start $(date)  node $(hostname)  git $(git log --oneline | head -1)  GDS dir $G"
for f in $RS/6_final.odb $RS/6_final.v $RS/6_final.sdc $P/gem.vcd $P/stats.txt; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
[ -s $RS/6_final.spef ] && echo "   parasitics: $RS/6_final.spef ($(du -h $RS/6_final.spef | cut -f1))" || echo "   no 6_final.spef, only estimated wire RC can be used <<<"
PER=$(python3 - $RS/6_final.sdc << 'PYEOF'
import re, sys
t = open(sys.argv[1]).read()
for l in t.splitlines():
    if "create_clock" in l and re.search(r"-name\s+\{?clk\}?\s", l):
        m = re.search(r"-period\s+([\d.]+)", l)
        if m: print(float(m.group(1))); break
else:
    m = re.search(r"^set\s+clk_period\s+([\d.]+)", t, re.M)
    if m: print(float(m.group(1)))
PYEOF
)
[ -n "$PER" ] || { echo "clk period not found in 6_final.sdc <<<"; grep -n "create_clock\|clk_period" $RS/6_final.sdc | head -5; exit 1; }
echo "   clock period (6_final.sdc): $PER ps"
Q=$G/signoff; rm -rf $Q; mkdir -p $Q/lib

echo "== 1) asap7 TT-corner standard-cell libraries (RVT, unpacked)"
apptainer exec --cleanenv -B $Q:/q $SIF bash -c 'cd /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM 2>/dev/null || cd $(dirname $(find / -name "asap7sc7p5t_*RVT_TT_nldm*.lib*" 2>/dev/null | head -1)); for f in *RVT_TT_nldm*.lib*; do case $f in *.gz) zcat $f > /q/lib/${f%.gz};; *) cp $f /q/lib/;; esac; done'
n=$(ls $Q/lib/*.lib 2>/dev/null | wc -l); echo "   $n: $(ls $Q/lib | tr '\n' ' ' | cut -c1-200)"
[ $n -ge 4 ] || { echo "TT libraries not found <<<"; exit 1; }

echo "== 2) VCD toggle rates -> post-route netlist  $(date +%H:%M)"
SC=$(python3 - $P/gem.vcd << 'PYEOF'
import sys
st = []
for line in open(sys.argv[1]):
    s = line.split()
    if not s: continue
    if s[0] == "$scope":
        st.append(s[2].lstrip("\\"))
        if st[-1] == "gem": print(".".join(st)); break
    elif s[0] == "$upscope": st.pop()
    elif s[0] == "$enddefinitions": break
PYEOF
)
[ -n "$SC" ] || { echo "the gem level was not found in the VCD <<<"; exit 1; }
echo "   hard-block hierarchy in the VCD: $SC"
python3 $CH/syn/pwr_annot.py $P/gem.vcd $(ls $Q/lib/*.lib $G/sram/*.lib | tr '\n' ',' | sed 's/,$//') 10 $SC $RS/6_final.v $Q/annot.tcl > $Q/annot_log.txt 2>&1 \
  || { tail -20 $Q/annot_log.txt; echo "annotation failed <<<"; exit 1; }
sed 's/^/   /' $Q/annot_log.txt | tail -3
# pwr_annot.py scales toggle rates to 1 GHz (toggles per cycle x 1e9 / s); when the constraint period is not 1000 ps, scale proportionally to the real frequency (toggles per cycle unchanged)
FS=$(python3 -c "print(1000.0 / $PER)")
n0=$(grep -c "\*\$PU}" $Q/annot.tcl); sed -i "s/\*\$PU}/*\$PU*$FS}/g" $Q/annot.tcl; n1=$(grep -c "\*\$PU\*$FS}" $Q/annot.tcl)
[ "$n0" -gt 0 ] && [ "$n0" = "$n1" ] || { echo "toggle-rate scaling failed ($n0 / $n1) <<<"; exit 1; }
echo "   toggle rates scaled to $(python3 -c "print(round(1e6 / $PER))") MHz (x $FS, $n1 lines)"
python3 - $Q/annot_log.txt << 'PYEOF'
import re, sys
t = open(sys.argv[1]).read()
m = re.search(r"VCD bits (\d+), netlist driven nets (\d+), annotated pins (\d+)", t)
if m:
    v, d, a = map(int, m.groups())
    print(f"   coverage: {a} wires annotated = {100 * a / max(1, v):.0f}% of the VCD signal bits (toggles of the other wires propagated by OpenSTA from annotated registers / inputs)")
PYEOF

echo "== 3) OpenSTA (TT corner, SPEF, propagated clocks)  $(date +%H:%M)"
LIBS=$(ls $Q/lib/*.lib | sed "s|$Q|/q|"; ls $G/sram/*.lib | sed "s|$G|/gds|")
mk() {   # $1 = file name, $2 = mode (sta / idle / act)
  { for l in $LIBS; do echo "read_liberty $l"; done
    echo "read_db /res/6_final.odb"; echo "read_sdc /res/6_final.sdc"
    echo 'if {[file exists /res/6_final.spef]} { read_spef /res/6_final.spef; puts "SPEF_OK" } else { puts "NO_SPEF" }'
    echo "set_propagated_clock [all_clocks]"
    case $2 in
      sta)  echo 'puts "==WNS=="; report_worst_slack -max -digits 3; report_tns -digits 3; report_worst_slack -min -digits 3'
            cat << 'GRPEOF'
proc ws {dly args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -group_path_count 1 -endpoint_path_count 1 {*}$args] {
    set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s }
  }
  return $m
}
puts "==GRP=="
foreach {k f t} {int clk clk in vclk clk out clk vclk} {
  if {[catch {puts "GRP $k [ws max -from [get_clocks $f] -to [get_clocks $t]] [ws min -from [get_clocks $f] -to [get_clocks $t]]"} e]} { puts "GRPERR $k $e" }
}
puts "==INTPATH=="
catch {report_checks -path_delay max -from [get_clocks clk] -to [get_clocks clk] -digits 1}
catch {report_checks -path_delay min -from [get_clocks clk] -to [get_clocks clk] -digits 1}
GRPEOF
            echo 'puts "==SKEW=="; report_clock_skew -digits 3'
            echo 'puts "==PATH=="; report_checks -path_delay max -digits 3 -fields {fanout cap slew}';;
      idle) echo 'set_power_activity -input -activity 0 -duty 0'; echo 'puts "==PWR=="; report_power -digits 6';;
      act)  echo 'source /q/annot.tcl'; echo 'puts "==PWR=="; report_power -digits 6'
            echo 'puts "==ANNOT=="; catch {report_activity_annotation}';;
    esac; } > $Q/$1
}
mk sta.tcl sta; mk idle.tcl idle; mk act.tcl act
for m in sta idle act; do
  apptainer exec --cleanenv -B $Q:/q -B $RS:/res -B $G:/gds $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && openroad -no_splash -exit /q/$m.tcl" > $Q/$m.txt 2>&1 &
done
wait
echo "   done $(date +%H:%M)"
grep -h "SPEF_OK\|NO_SPEF" $Q/sta.txt | head -1 | sed 's/^/   /'

echo "== 4) results"
python3 - $Q $P/stats.txt $PER << 'PYEOF'
import re, sys
Q, st = sys.argv[1], dict(l.split(None, 1) for l in open(sys.argv[2]) if l.strip())
PER = float(sys.argv[3]); FM = 1e6 / PER   # constraint frequency MHz
def pw(fn):
    t = open(f"{Q}/{fn}").read()
    t = t.split("==PWR==")[-1] if "==PWR==" in t else ""
    return {g: float(v) * 1e3 for g, v in re.findall(r"^(Sequential|Combinational|Clock|Macro|Pad|Total)\s+\S+\s+\S+\s+\S+\s+([-\d.eE+]+)", t, re.M)}
s = open(f"{Q}/sta.txt").read()
sw = s.split("==WNS==")[-1].split("==SKEW==")[0] if "==WNS==" in s else ""
ws_all = re.findall(r"worst slack(?: (?:max|min))?\s+(-?[\d.]+)", sw); tn = re.search(r"tns(?: max)?\s+(-?[\d.]+)", sw)
if ws_all:
    ws = float(ws_all[0])
    print(f"   signoff timing (TT corner, post-route parasitics, real clock tree) all paths: WNS {ws:+.1f} ps, TNS {tn.group(1) if tn else '?'} ps -> constraint {PER:.0f} ps, max frequency about {1e6 / (PER - ws):.0f} MHz"
          + (f"; worst hold slack {float(ws_all[1]):+.1f} ps" if len(ws_all) > 1 else ""))
else:
    print("   timing report could not be parsed, see sta.txt:\n" + s[-800:])
g = dict((k, (a, b)) for k, a, b in re.findall(r"^GRP (\w+) (\S+) (\S+)", s, re.M))
nm = {"int": "internal clk->clk (hard block)", "in": "input vclk->clk", "out": "output clk->vclk"}
if g:
    print("   per path group (setup / hold, ps):")
    for k in ("int", "in", "out"):
        if k in g:
            a, b = g[k]
            fx = f"  -> max about {1e6 / (PER - float(a)):.0f} MHz" if a not in ("none",) and k == "int" else ""
            print(f"     {nm[k]:24s} setup {a:>10s}  hold {b:>10s}{fx}")
    if "int" in g and g["int"][0] != "none":
        print(f"   ** signoff frequency (internal paths, TT corner): about {1e6 / (PER - float(g['int'][0])):.0f} MHz; internal worst hold {g['int'][1]} ps")
else:
    print("   group report could not be parsed (see the ==GRP== section of sta.txt): " + " ".join(re.findall(r"^GRPERR .*", s, re.M))[:300])
ip = s.split("==INTPATH==")[-1].split("==SKEW==")[0] if "==INTPATH==" in s else ""
for blk in re.findall(r"Startpoint: .*?slack \((?:MET|VIOLATED)\)", ip, re.S)[:2]:
    sp_ = re.search(r"Startpoint: (\S+)", blk).group(1); ep_ = re.search(r"Endpoint: (\S+)", blk).group(1)
    ty = re.search(r"Path Type: (\w+)", blk); sl = re.search(r"(-?[\d.]+)\s+slack", blk)
    print(f"     internal worst {ty.group(1) if ty else '?'}: {sp_} -> {ep_}  slack {sl.group(1) if sl else '?'}")
sk = re.findall(r"(-?[\d.]+)\s+setup skew", s.split("==SKEW==")[-1]) if "==SKEW==" in s else []
if sk: print(f"   clock skew (setup) {sk[0]} ps")
I, A = pw("idle.txt"), pw("act.txt")
fmt = lambda d: ", ".join(f"{k} {v:.2f}" for k, v in d.items())
print(f"   idle power ({FM:.0f} MHz, clock running): {fmt(I) or 'parse failed'} mW")
print(f"   active power (VCD window, {FM:.0f} MHz): {fmt(A) or 'parse failed'} mW")
if I.get("Total") and A.get("Total"):
    win, wb = int(st["win"]), int(st["win_busy"]); lc, gb = int(st["layer_cycles"]), int(st["gem_busy"])
    fw, fb = wb / win, gb / max(1, lc)
    pb = I["Total"] + (A["Total"] - I["Total"]) / max(fw, 1e-9)     # power while the hard block is busy (idle cycles in the window counted as idle)
    pav = I["Total"] + (pb - I["Total"]) * fb
    print(f"   hard block busy {fw:.0%} of the {win} window cycles; busy {fb:.0%} of the whole layer's {lc} cycles ({st.get('gem_gemms', '?').strip()} GEMMs)")
    print(f"   hard-block busy power about {pb:.1f} mW; whole-layer mean about {pav:.1f} mW; hard-block energy for this layer (M=64 tokens) about {pav * lc * PER * 1e-6:.1f} nJ")
    tops = 4096 * FM / 1e6
    print(f"   peak throughput 2048 MAC x 2 x {FM:.0f} MHz = {tops:.2f} TOPS -> busy energy-efficiency ceiling about {tops * 1e3 / pb:.1f} TOPS/W (multiply by array utilization for real)")
a = open(f"{Q}/act.txt").read()
if "==ANNOT==" in a: print("   annotation statistics: " + " ".join(a.split("==ANNOT==")[-1].split())[:300])
PYEOF
for m in sta idle act; do grep -aiE "^Error|ERROR" $Q/$m.txt | head -3 | sed "s/^/   [$m] /"; done
echo "end $(date)  (details: $Q/{sta,idle,act}.txt)"
