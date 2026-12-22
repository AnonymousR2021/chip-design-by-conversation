#!/bin/bash
#SBATCH -J npu_gsta11
#SBATCH -p devel
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:40:00
#SBATCH -o logs/npu/gsta11_%j.txt
# gsta11 (read-only, about 5 ~ 10 minutes): after routing (6_final.odb + 6_final.spef), see all violation classes at once instead of just the worst path.
#   SS: internal (clk -> clk) setup violations classified by "start group -> end group" (count / worst / start and end of the worst); also per end group (incl. ports).
#   FF: internal hold violations classified the same way.
#   Transition violations (SS / FF): classified by "driver cell type | driver instance name prefix", listing the worst few.
#   Reads the design the same way as section 6 (signoff) of step_tile_h.sh: one openroad per corner, reading only that corner's libraries.
#   Usage: OUT=$SCR/tilev11 sbatch gsta11.sh   (the directory must contain 6_final.odb / 6_final.spef / constraint_sta.sdc / libs.txt)
NPU=${NPU:-$HOME/npu}
SIF=$NPU/images/orfs.sif; G=${OUT:?OUT=<tile dir> is required}; R=$G/orfs/results/asap7/npu_tile/base
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
echo "start $(date)  $G"
for f in $R/6_final.odb $R/6_final.spef $G/constraint_sta.sdc $G/libs.txt; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
tr -d '\000' < $G/libs.txt > $G/libs_gsta.txt
WCL=$(grep -aE "^WC_LIB_FILES" $G/libs_gsta.txt | sed -E 's/^WC_LIB_FILES *[:=]+ *//'); BCL=$(grep -aE "^BC_LIB_FILES" $G/libs_gsta.txt | sed -E 's/^BC_LIB_FILES *[:=]+ *//')
echo "   SS libraries $(echo $WCL | wc -w), FF libraries $(echo $BCL | wc -w)"
for C in wc bc; do
  L=$WCL; DLY=max; [ $C = bc ] && { L=$BCL; DLY=min; }
  { for l in $L; do echo "read_liberty $l"; done
    echo "read_db /gds/orfs/results/asap7/npu_tile/base/6_final.odb"; echo "read_sdc /gds/constraint_sta.sdc"
    echo "read_spef /gds/orfs/results/asap7/npu_tile/base/6_final.spef"
    echo "set_propagated_clock [get_clocks clk]"
    echo "set DLY $DLY; set CN $C"
    cat << 'TCL'
proc grp {n} {
  if {[regexp {^u/} $n]} { return "hard_block" }
  if {![regexp {/} $n]} { regexp {^([a-z_]+)} $n -> g; return "port$g" }
  set g $n; regexp {^([A-Za-z_.]+)} $n -> g; return $g
}
# (1) internal (clk -> clk): start group -> end group
set ps [find_timing_paths -path_delay $DLY -from [get_clocks clk] -to [get_clocks clk] -slack_max 0 -group_path_count 200000 -endpoint_path_count 1]
array set N {}; array set W {}; array set S {}
foreach p $ps {
  set e [get_full_name [get_property $p endpoint]]; set st [get_full_name [get_property $p startpoint]]; set s [get_property $p slack]
  set k "[grp $st] -> [grp $e]"
  if {![info exists N($k)]} { set N($k) 0; set W($k) $s; set S($k) "$st -> $e" }
  incr N($k); if {$s < $W($k)} { set W($k) $s; set S($k) "$st -> $e" }
}
puts "GSTA $CN $DLY internal violating endpoints total [llength $ps]"
foreach k [lsort [array names N]] { puts "GSTA $CN $DLY | $k | $N($k) paths | worst [format %.1f $W($k)] | $S($k)" }
# (2) all (incl. one-sided I/O): by end group
set ps [find_timing_paths -path_delay $DLY -slack_max 0 -group_path_count 200000 -endpoint_path_count 1]
array unset N; array unset W; array set N {}; array set W {}
foreach p $ps { set k [grp [get_full_name [get_property $p endpoint]]]; set s [get_property $p slack]; if {![info exists N($k)]} { set N($k) 0; set W($k) $s }; incr N($k); if {$s < $W($k)} { set W($k) $s } }
foreach k [lsort [array names N]] { puts "GEND $CN $DLY | end $k | $N($k) paths | worst [format %.1f $W($k)]" }
# (3) transition violations: write to a file, read back each violating pin, find the driver of its net
report_check_types -max_slew -violators > /gds/gsta_slew_$CN.txt
set f [open /gds/gsta_slew_$CN.txt]; set txt [read $f]; close $f
array set D {}; array set DW {}; set nv 0
foreach line [split $txt "\n"] {
  if {![regexp {^\s*(\S+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*(\(VIOLATED\))?\s*$} $line -> pn lim sl sk]} continue
  set pq [string map {[ ? ] ? \\ {}} $pn]
  if {[catch {set pin [get_pins -quiet $pq]}] || [llength $pin] != 1} continue
  incr nv
  set dm "?"; set dn "?"
  catch {
    set net [get_nets -of_objects $pin]
    foreach dp [get_pins -of_objects $net -filter "direction==output"] { set c [get_cells -of_objects $dp]; set dm [get_property $c ref_name]; set dn [get_full_name $c] }
  }
  set pre $dn; regexp {^([A-Za-z_.]+)} $dn -> pre
  set k "driver $dm | $pre"
  if {![info exists D($k)]} { set D($k) 0; set DW($k) $sk }
  incr D($k); if {$sk < $DW($k)} { set DW($k) $sk }
}
puts "GSLEW $CN violating pins $nv"
foreach k [lsort [array names D]] { puts "GSLEW $CN | $k | $D($k) | worst [format %.1f $DW($k)]" }
puts "==END=="
TCL
  } > $G/gsta_$C.tcl
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && export PLATFORM_DIR=/OpenROAD-flow-scripts/flow/platforms/asap7 && openroad -no_splash -exit /gds/gsta_$C.tcl" > $G/gsta_$C.txt 2>&1 &
done
wait
for C in wc bc; do
  echo "== $C  ($([ $C = wc ] && echo 'SS setup' || echo 'FF hold'))"
  grep -a "^GSTA\|^GEND\|^GSLEW" $G/gsta_$C.txt | sed 's/^/   /'
  grep -a -i "^Error\|^\[ERROR" $G/gsta_$C.txt | head -5 | sed 's/^/   !! /'
  grep -q "==END==" $G/gsta_$C.txt || { echo "   did not finish, last 15 lines: <<<"; tail -15 $G/gsta_$C.txt | sed 's/^/      /'; }
done
echo "end $(date)"
