#!/bin/bash
#SBATCH -J npu_ocv11
#SBATCH -p day,scavenge
#SBATCH --requeue
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:40:00
#SBATCH -o logs/npu/ocv11_%j.txt
# ocv11 (read-only, about 5 minutes): before freezing, see how much on-chip variation (OCV) the tile-internal timing can tolerate.
#   Method: for each corner (SS / FF) apply a flat derate d = 0 / 2 / 4 / 6 / 8 / 10 %: early paths x (1 - d), late paths x (1 + d) (both clock and data),
#   with common path pessimism removal (CRPR: the shared part of the clock tree is not derated), report internal (clk -> clk) worst setup / hold slack and violation counts.
#   d = 0 should equal the fin10 signoff (v11h: SS setup +106.6, SS hold +17.0, FF hold +21.4) -- if not, the reading method is wrong and the later numbers cannot be trusted.
#   Internal only; cross-tile pair margins are large (at least +30) and are checked later when building the tile abstract.
#   Usage: OUT=$SCR/tilev11h sbatch ocv11.sh   (must use the writable original directory, not the read-only tile_frozen_*)
NPU=${NPU:-$HOME/npu}
SIF=$NPU/images/orfs.sif; G=${OUT:?OUT=<tile dir> is required}; R=$G/orfs/results/asap7/npu_tile/base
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
    echo "read_db /gds/orfs/results/asap7/npu_tile/base/6_final.odb"; echo "read_sdc /gds/constraint_sta.sdc"
    echo "read_spef /gds/orfs/results/asap7/npu_tile/base/6_final.spef"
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
foreach d {0 2 4 6 8 10} {
  set e [expr {1.0 - $d / 100.0}]; set l [expr {1.0 + $d / 100.0}]
  set_timing_derate -early $e
  set_timing_derate -late $l
  puts "OCV $CN d=$d% setup [ws max] (violations [nv max]) hold [ws min] (violations [nv min])"
}
puts "==END=="
TCL
  } > $G/ocv_$C.tcl
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && export PLATFORM_DIR=/OpenROAD-flow-scripts/flow/platforms/asap7 && openroad -no_splash -exit /gds/ocv_$C.tcl" > $G/ocv_$C.txt 2>&1 &
done
wait
for C in wc bc; do
  echo "== $C  ($([ $C = wc ] && echo 'SS' || echo 'FF'))  derate d: early x (1-d), late x (1+d); internal clk -> clk, ps"
  grep -a "^OCV" $G/ocv_$C.txt | sed 's/^/   /'
  grep -a -i "^Error\|^\[ERROR" $G/ocv_$C.txt | head -5 | sed 's/^/   !! /'
  grep -q "==END==" $G/ocv_$C.txt || { echo "   did not finish, last 15 lines: <<<"; tail -15 $G/ocv_$C.txt | sed 's/^/      /'; }
done
echo "end $(date)"
