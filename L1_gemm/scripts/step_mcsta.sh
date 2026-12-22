#!/bin/bash
#SBATCH -J npu_mcsta
#SBATCH -p day
#SBATCH -c 6
#SBATCH --mem=120G
#SBATCH -t 6:00:00
#SBATCH -o logs/mcsta_%j.txt
# Multi-corner signoff STA (read-only, repository unchanged, no re-place / re-route): the same GDS (6_final.odb + 6_final.spef + propagated clocks) with SS / TT / FF standard-cell libraries
#   Industry: setup is checked at the slowest corner (SS), hold at the fastest (FF); both must be met for signoff. Reported per path group (internal / input / output).
#   Limitations (recorded as is): the SRAM macros have only one corner .lib (fakeram-generated, does not vary with corner); only one set of SPEF parasitics (no RC corners).
#   Also checks whether the container has LVS tools (KLayout / Netgen / Magic) and asap7 LVS rules.
#   Usage: GDSDIR=<GDS dir> sbatch step_mcsta.sh
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif
G=${GDSDIR:?set the GDS directory with GDSDIR=...}; RS=$G/orfs/results/asap7/gemm16x16x8/base
CORNERS=${CORNERS:-"SS TT FF"}
echo "start $(date)  node $(hostname)  GDS dir $G  corners: $CORNERS"
for f in $RS/6_final.odb $RS/6_final.sdc $RS/6_final.spef; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
Q=$G/mcsta; rm -rf $Q; mkdir -p $Q

echo "== 1) asap7 standard-cell libraries per corner (RVT, unpacked)"
for C in $CORNERS; do
  mkdir -p $Q/lib_$C
  apptainer exec --cleanenv -B $Q:/q $SIF bash -c "d=/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM; ls \$d/*RVT_${C}_nldm*.lib* > /dev/null 2>&1 || d=\$(dirname \$(find / -name 'asap7sc7p5t_*RVT_${C}_nldm*.lib*' 2>/dev/null | head -1)); cd \$d && for f in *RVT_${C}_nldm*.lib*; do case \$f in *.gz) zcat \$f > /q/lib_$C/\${f%.gz};; *) cp \$f /q/lib_$C/;; esac; done"
  n=$(ls $Q/lib_$C/*.lib 2>/dev/null | wc -l)
  echo "   $C: $n ($(ls $Q/lib_$C 2>/dev/null | sed 's/asap7sc7p5t_//; s/_nldm.*//' | tr '\n' ' ' | cut -c1-150))"
  [ $n -ge 4 ] || { echo "   libraries for corner $C not found <<<"; exit 1; }
done

echo "== 2) OpenSTA per corner (SPEF, propagated clocks, per path group)  $(date +%H:%M)"
for C in $CORNERS; do
  { for l in $Q/lib_$C/*.lib; do echo "read_liberty /q/lib_$C/$(basename $l)"; done
    for l in $G/sram/*.lib; do echo "read_liberty /gds/sram/$(basename $l)"; done
    echo "read_db /res/6_final.odb"; echo "read_sdc /res/6_final.sdc"
    echo 'read_spef /res/6_final.spef; puts "SPEF_OK"'
    echo "set_propagated_clock [all_clocks]"
    cat << 'TCLEOF'
proc ws {dly args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -group_path_count 1 -endpoint_path_count 1 {*}$args] {
    set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s }
  }
  return $m
}
foreach {k f t} {int clk clk in vclk clk out clk vclk} {
  if {[catch {puts "GRP $k [ws max -from [get_clocks $f] -to [get_clocks $t]] [ws min -from [get_clocks $f] -to [get_clocks $t]]"} e]} { puts "GRPERR $k $e" }
}
puts "==SKEW=="; report_clock_skew -digits 3
puts "==INTPATH=="
catch {report_checks -path_delay max -from [get_clocks clk] -to [get_clocks clk] -digits 1}
catch {report_checks -path_delay min -from [get_clocks clk] -to [get_clocks clk] -digits 1}
puts "==HOLDN=="
catch {puts "HOLDVIOL [llength [find_timing_paths -path_delay min -slack_max 0 -group_path_count 100000 -endpoint_path_count 1]]"}
TCLEOF
  } > $Q/sta_$C.tcl
  apptainer exec --cleanenv -B $Q:/q -B $RS:/res -B $G:/gds $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && openroad -no_splash -exit /q/sta_$C.tcl" > $Q/sta_$C.txt 2>&1 &
done
wait
echo "   done $(date +%H:%M)"

echo "== 3) results (constraint period from 6_final.sdc; frequency = 1e6 / (period - internal setup slack))"
PER=$(grep -oE "create_clock.*-period +[0-9.]+" $RS/6_final.sdc | grep -oE "[0-9.]+$" | head -1)
python3 - $Q "$CORNERS" ${PER:-1000} << 'PYEOF'
import re, sys
Q, CS, PER = sys.argv[1], sys.argv[2].split(), float(sys.argv[3])
print(f"   constraint period {PER:.0f} ps")
print(f"   {'cnr':4s} | {'int setup':>9s} {'int hold':>9s} {'freq':>8s} | {'in setup':>9s} {'in hold':>9s} | {'out setup':>9s} {'out hold':>9s} | {'skew':>7s} {'hold viol':>9s}")
res = {}
for C in CS:
    t = open(f"{Q}/sta_{C}.txt").read()
    g = dict((k, (a, b)) for k, a, b in re.findall(r"^GRP (\w+) (\S+) (\S+)", t, re.M))
    sk = re.findall(r"(-?[\d.]+)\s+setup skew", t.split("==SKEW==")[-1]) if "==SKEW==" in t else []
    hv = re.search(r"^HOLDVIOL (\d+)", t, re.M)
    f = lambda k, i: g.get(k, ("?", "?"))[i]
    try: fm = f"{1e6 / (PER - float(f('int', 0))):.0f}"
    except Exception: fm = "?"
    res[C] = g
    print(f"   {C:4s} | {f('int',0):>9s} {f('int',1):>9s} {fm:>8s} | {f('in',0):>9s} {f('in',1):>9s} | {f('out',0):>9s} {f('out',1):>9s} | {(sk[0] if sk else '?'):>7s} {(hv.group(1) if hv else '?'):>8s}")
    if "SPEF_OK" not in t: print(f"   [{C}] SPEF not read <<<")
    for e in re.findall(r"^(?:Error|ERROR).*", t, re.M)[:3]: print(f"   [{C}] {e}")
    ip = t.split("==INTPATH==")[-1].split("==HOLDN==")[0] if "==INTPATH==" in t else ""
    for blk in re.findall(r"Startpoint: .*?slack \((?:MET|VIOLATED)\)", ip, re.S)[:2]:
        sp_ = re.search(r"Startpoint: (\S+)", blk).group(1); ep_ = re.search(r"Endpoint: (\S+)", blk).group(1)
        ty = re.search(r"Path Type: (\w+)", blk); sl = re.search(r"(-?[\d.]+)\s+slack", blk)
        print(f"        {C} internal worst {ty.group(1) if ty else '?'}: {sp_} -> {ep_}  slack {sl.group(1) if sl else '?'}")
def num(x):
    try: return float(x)
    except Exception: return None
print("   verdict (industry: setup at SS, hold at all corners):")
if "SS" in res:
    a = num(res["SS"].get("int", ("?",))[0])
    if a is not None: print(f"     SS internal frequency about {1e6 / (PER - a):.0f} MHz -> {'>= 800 MHz met' if 1e6 / (PER - a) >= 800 else '< 800 MHz not met'}")
bad = [(C, k) for C in res for k in ("int", "in", "out") if (num(res[C].get(k, ("?", "?"))[1]) or 0) < 0]
print("     hold: " + ("all corners, all path groups >= 0, passed" if not bad else "violations: " + ", ".join(f"{C}/{k} {res[C][k][1]}" for C, k in bad)))
PYEOF

echo "== 4) LVS tool check (presence only)"
apptainer exec --cleanenv $SIF bash -c 'for t in klayout netgen magic; do p=$(command -v $t 2>/dev/null || ls /OpenROAD-flow-scripts/tools/install/*/bin/$t 2>/dev/null | head -1); echo "   $t: ${p:-none}"; done
  r=$(ls /OpenROAD-flow-scripts/flow/platforms/asap7/*.lylvs /OpenROAD-flow-scripts/flow/platforms/asap7/lvs/* 2>/dev/null | head -3); echo "   asap7 LVS rules: ${r:-not found}"
  grep -l "lvs" /OpenROAD-flow-scripts/flow/Makefile /OpenROAD-flow-scripts/flow/scripts/*.mk 2>/dev/null | head -3 | sed "s/^/   ORFS files mentioning lvs: /"'
echo "end $(date)  (details: $Q/sta_*.txt)"
