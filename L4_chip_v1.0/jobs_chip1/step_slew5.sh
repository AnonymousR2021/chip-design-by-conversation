#!/bin/bash
# step_slew5.sh -- read-only check of the v1 max slew violations (5_2_route.odb fourth-round version + its RCX spef, design unchanged)
#   per violating pin: limit / actual / excess, its net, driver cell and type, number of loads on the net, whether it is a core (macro) pin, net span (by cell centers, macros by macro center)
#   summary: excess distribution, number of nets involved, driver types, share of macro pins, net span distribution, worst 15 nets
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
G=${OUT:-$SCR/chip4}; NC=${SLURM_CPUS_PER_TASK:-8}
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
S=$G/orfs/results/asap7/npu_chip/base
echo "== max slew check (read-only)  $(date)  node $(hostname)"
for f in $S/5_2_route.odb $G/5_2_route_rcx.spef $G/open_nohr.tcl; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
[ $G/5_2_route_rcx.spef -nt $S/5_2_route.odb ] || { echo "spef is older than 5_2_route.odb <<<"; exit 1; }
cat > $G/slew5.tcl << 'TCL'
puts "SL_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc esc {s} { return [string map [list {[} {\[} {]} {\]}] $s] }
proc odbinst {name} { set b [ord::get_db_block]; foreach c [list $name [esc $name]] { set i [$b findInst $c]; if {$i ne "" && $i ne "NULL"} { return $i } }; return "" }
proc ctr {cell} { global u; set i [odbinst [pn $cell]]; if {$i eq ""} { return "" }; set b [$i getBBox]; return [list [expr {([$b xMin] + [$b xMax]) / 2.0 / $u}] [expr {([$b yMin] + [$b yMax]) / 2.0 / $u}]] }
sta::redirect_file_begin /gds/slew5_raw.txt
report_check_types -max_slew -violators
sta::redirect_file_end
set fh [open /gds/slew5_raw.txt]; set V {}
while {[gets $fh ln] >= 0} { if {[regexp {^\s*(\S+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\(VIOLATED\)} $ln -> pin lim sl sk]} { lappend V [list $pin $lim $sl $sk] } }
close $fh
puts "SL_N [llength $V]"
set out [open /gds/slew5.txt w]; array set NETI {}
foreach v $V {
  lassign $v pin lim sl sk
  set p [lindex [get_pins -quiet $pin] 0]; if {$p eq ""} { puts $out "V|$pin|$lim|$sl|$sk|?|?|?|0|?|0"; continue }
  set c [get_cells -of_objects $p]; set mac [expr {[get_property $c ref_name] eq "npu_array" ? 1 : 0}]
  set net [get_nets -quiet -of_objects $p]; set nn [expr {$net eq "" ? "?" : [pn $net]}]
  if {![info exists NETI($nn)]} {
    set dn "-"; set dr "-"; set nl 0; set xs {}; set ys {}
    if {$net ne ""} {
      foreach q [get_pins -quiet -of_objects $net] {
        set qc [get_cells -of_objects $q]
        if {[get_property $q direction] eq "output"} { set dn [pn $qc]; set dr [get_property $qc ref_name] } else { incr nl }
        set xy [ctr $qc]; if {$xy ne ""} { lappend xs [lindex $xy 0]; lappend ys [lindex $xy 1] }
      }
    }
    set span 0; if {[llength $xs] > 1} { set span [format %.0f [expr {[tcl::mathfunc::max {*}$xs] - [tcl::mathfunc::min {*}$xs] + [tcl::mathfunc::max {*}$ys] - [tcl::mathfunc::min {*}$ys]}]] }
    set NETI($nn) [list $dn $dr $nl $span]
  }
  lassign $NETI($nn) dn dr nl span
  puts $out "V|$pin|$lim|$sl|$sk|$nn|$dn|$dr|$nl|$span|$mac"
}
close $out
puts "SL_DONE [clock seconds]"
TCL
apptainer exec --cleanenv -B $G:/gds -B $G/open_nohr.tcl:/OpenROAD-flow-scripts/flow/scripts/open.tcl --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/slew5.tcl; exit' | $MK GUI_TIMING=1 open_5_2_route.odb" > $G/slew5.out 2>&1
grep -a "Peak memory" $G/slew5.out | tail -1 | sed 's/^/   /'
grep -aq "^SL_DONE" $G/slew5.out && [ -s $G/slew5.txt ] || { echo "!! not finished, last 25 lines:"; tail -25 $G/slew5.out | sed 's/^/      /'; exit 1; }
python3 - $G/slew5.txt << 'PY'
import sys, collections
R = []
for l in open(sys.argv[1]):
    p = l.rstrip("\n").split("|")
    if len(p) == 11 and p[0] == "V": R.append(p)
def f(x):
    try: return float(x)
    except: return 0.0
n = len(R); print(f"== max slew violating pins {n}")
if not n: sys.exit(0)
lims = collections.Counter(p[2] for p in R); print("   limits (ps):", dict(lims.most_common(5)))
over = [f(p[3]) - f(p[2]) for p in R]
print(f"   actual slew worst {max(f(p[3]) for p in R):.0f} ps; excess over limit: max {max(over):.0f}, median {sorted(over)[n//2]:.0f}")
b = [(0, 25), (25, 50), (50, 100), (100, 200), (200, 1e9)]
print("   excess distribution:", ", ".join(f"{lo}-{hi if hi < 1e8 else 'up'}: {sum(1 for o in over if lo <= o < hi)}" for lo, hi in b))
nets = collections.defaultdict(list)
for p in R: nets[p[5]].append(p)
print(f"   nets involved {len(nets)}; violating pins that are core (macro) pins {sum(1 for p in R if p[10] == '1')}")
print("   driver types (per net):", dict(collections.Counter(v[0][7] for v in nets.values()).most_common(8)))
sp = [f(v[0][9]) for v in nets.values()]
sb = [(0, 100), (100, 300), (300, 1000), (1000, 3000), (3000, 1e9)]
print("   net span um (per net, cell centers; macros by macro center, reference only):", ", ".join(f"{lo}-{hi if hi < 1e8 else 'up'}: {sum(1 for s in sp if lo <= s < hi)}" for lo, hi in sb))
print("   per core (violating pins):", dict(collections.Counter(p[1].split("/")[0].split(".")[0] if "." in p[1].split("/")[0] else "top" for p in R).most_common(10)))
print("   worst 15 nets (worst pin excess / violating pins / driver / load count / span):")
W = sorted(nets.items(), key=lambda kv: -max(f(p[3]) - f(p[2]) for p in kv[1]))[:15]
for nn, v in W:
    print(f"      {nn[:60]:60s} over {max(f(p[3]) - f(p[2]) for p in v):5.0f}  pins {len(v):3d}  {v[0][7]:22s} loads {v[0][8]:>4s}  span {v[0][9]:>6s}")
PY
echo "== check done (read-only).  $(date)"
