#!/bin/bash
#SBATCH -J npu_ocvc
#SBATCH -p day
#SBATCH --requeue
#SBATCH -c 4
#SBATCH --mem=128G
#SBATCH -t 4:00:00
#SBATCH -o logs/npu/ocvc_%j.txt
# ocv_clu (read-only): before freezing the 16-tile cluster (adapted from the 2-tile ocv_pair: npu_clu, tiles sorted by block number, dn / up take the worst of the 15 adjacent tile pairs), see how much on-chip variation (OCV) it tolerates, same basis as the tile's ocv11.
#   For each corner (SS / FF) apply a flat derate d: early x (1 - d), late x (1 + d) (clock, data and the tile macro's timing arcs all derated), CRPR on.
#   tile v13 is about 0.8% (SS hold reaches 0 first), so the sweep here is finer: 0 / 0.5 / 1 / 1.5 / 2 / 3 / 4 %.
#   Besides all internal (clk -> clk), also reported per group (cluster head -> tile0 / tile0 -> cluster head / dn / up / tile0 -> FIFO / FIFO(k_cr) -> tile0), to see which reaches 0 first.
#   d = 0 must equal signoff (clu1e: SS setup +111.9 / SS hold +69.9 / FF hold +26.4); otherwise the reading method is wrong.
#   Usage: OUT=$SCR/clu1e sbatch clu1/ocv_clu.sh
NPU=${NPU:-$HOME/npu}
SIF=$NPU/images/orfs.sif; G=${OUT:?OUT=<tile dir> is required}; R=$G/orfs/results/asap7/npu_clu/base
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
echo "start $(date)  $G"
[ -w $G ] || { echo "$G is not writable (read-only frozen directory?) -- use the original directory <<<"; exit 1; }
for f in $R/6_final.odb $R/6_final.spef $G/constraint_sta.sdc $G/libs.txt; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
tr -d '\000' < $G/libs.txt > $G/libs_gsta.txt
WCL=$(grep -aE "^WC_LIB_FILES" $G/libs_gsta.txt | sed -E 's/^WC_LIB_FILES *[:=]+ *//'); BCL=$(grep -aE "^BC_LIB_FILES" $G/libs_gsta.txt | sed -E 's/^BC_LIB_FILES *[:=]+ *//')
echo "   SS libraries $(echo $WCL | wc -w), FF libraries $(echo $BCL | wc -w)"
for C in wc bc; do
  L=$WCL; DLY=max; [ $C = bc ] && { L=$BCL; DLY=min; }
  { for l in $L; do echo "read_liberty $l"; done
    echo "read_db /gds/orfs/results/asap7/npu_clu/base/6_final.odb"; echo "read_sdc /gds/constraint_sta.sdc"
    echo "read_spef /gds/orfs/results/asap7/npu_clu/base/6_final.spef"
    echo "set_propagated_clock [get_clocks clk]"
    echo "set CN $C"
    cat << 'TCL'
set sta_crpr_enabled 1
proc ws {dly} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -from [get_clocks clk] -to [get_clocks clk] -group_path_count 1 -endpoint_path_count 1] {
    set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s }
  }
  if {$m eq "none"} { return "none" }
  return [format %.1f $m]
}
proc nv {dly} { return [llength [find_timing_paths -path_delay $dly -from [get_clocks clk] -to [get_clocks clk] -slack_max 0 -group_path_count 200000 -endpoint_path_count 1]] }
proc wg {dly args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return [expr {$m eq "none" ? "none" : [format %.1f $m]}]
}
set T {}; foreach i [[ord::get_db_block] getInsts] { if {[[$i getMaster] getName] eq "npu_tile"} { lappend T [$i getName] } }
set T2 {}; foreach n $T { regexp {BK\\?\[(\d+)\\?\]} $n -> k; lappend T2 [list $k $n] }
set TC {}; foreach t [lsort -integer -index 0 $T2] { lappend TC [get_cells [lindex $t 1]] }; set t0 [lindex $TC 0]; set NTL [llength $TC]
puts "TILES $NTL"
# worst of the 15 adjacent tile pairs (dly: max / min; dir: dn = k -> k+1, up = k+1 -> k)
proc wpair {dly dir} { global TC NTL; set m none
  for {set k 0} {$k < $NTL - 1} {incr k} { set a [lindex $TC $k]; set b [lindex $TC [expr {$k + 1}]]; if {$dir eq "up"} { set x $a; set a $b; set b $x }
    foreach p [find_timing_paths -path_delay $dly -group_path_count 1 -endpoint_path_count 1 -from $a -to $b] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } } }
  return [expr {$m eq "none" ? "none" : [format %.1f $m]}] }
set Hh {}; set F {}
foreach c [all_registers -cells] { if {[get_property $c ref_name] eq "npu_tile"} continue
  set fn [get_full_name $c]; if {[regexp {\.(fq|fcnt|fwp|frp)\[} $fn] || [regexp {\.k_cr\$} $fn]} { lappend F $c } else { lappend Hh $c } }
foreach d {0 0.5 1 1.5 2 3 4} {
  set e [expr {1.0 - $d / 100.0}]; set l [expr {1.0 + $d / 100.0}]
  set_timing_derate -early $e
  set_timing_derate -late $l
  puts "OCV $CN d=$d% setup [ws max] (violations [nv max]) hold [ws min] (violations [nv min])"
  set dl [expr {$CN eq "wc" ? "max min" : "min"}]
  set g ""
  append g " | dn setup [wpair max dn] hold [wpair min dn] | up setup [wpair max up] hold [wpair min up]"
  foreach {k a} [list h2t [list -from $Hh -to $t0] t2h [list -from $t0 -to $Hh] t2f [list -from $t0 -to $F] f2t [list -from $F -to $t0]] {
    append g " | $k setup [wg max {*}$a] hold [wg min {*}$a]"
  }
  puts "OCVG $CN d=$d%$g"
}
puts "==END=="
TCL
  } > $G/ocv_$C.tcl
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && export PLATFORM_DIR=/OpenROAD-flow-scripts/flow/platforms/asap7 && openroad -no_splash -exit /gds/ocv_$C.tcl" > $G/ocv_$C.txt 2>&1 &
done
wait
for C in wc bc; do
  echo "== $C  ($([ $C = wc ] && echo 'SS' || echo 'FF'))  derate d: early x (1-d), late x (1+d); internal clk -> clk, ps"
  grep -a "^OCV " $G/ocv_$C.txt | sed 's/^/   /'
  echo "   -- per group:"; grep -a "^OCVG" $G/ocv_$C.txt | sed 's/^/   /'
  grep -a -i "^Error\|^\[ERROR" $G/ocv_$C.txt | head -5 | sed 's/^/   !! /'
  grep -q "==END==" $G/ocv_$C.txt || { echo "   did not finish, last 15 lines: <<<"; tail -15 $G/ocv_$C.txt | sed 's/^/      /'; }
done
echo "end $(date)"
