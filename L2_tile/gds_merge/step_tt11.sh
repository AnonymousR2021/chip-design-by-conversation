#!/bin/bash
#SBATCH -J npu_tt11
#SBATCH -p day
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH -t 6:00:00
#SBATCH -o logs/npu/tt11_%j.txt
# TT corner + power (read-only, changes no hard-block / tile file; results written to OUT).
#   1) hard block (eco25, round 25b) with TT libraries: internal setup / hold + max frequency; write the hard-block TT timing model gemm_top5_tt.lib (as step_abs24.sh does: clock defined only);
#      power (700 MHz, flat toggle rates ACTS, once each).
#   2) tile (TILE, default tilev11h; and TILE0 = tilev10f with REP=1) with TT libraries + the gemm_top5_tt.lib above: internal setup / hold + max frequency; top-level power.
#      The hard-block abstract .lib has no power -> "Macro" is 0 in the tile power; whole tile = hard-block power + tile top-level power.
#   No simulation waveforms for activity; set_power_activity -global is used (same toggle rate on every net, clock nets per the clock) -- an assumption, gives a range.
#   SRAMs are fakeram: the .lib has only one corner; power numbers are rough estimates.
#   Usage: sbatch step_tt11.sh   (optional TILE= TILE0= OUT= ACTS="0.1 0.2" PER=1429)
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
HB=${HB:-$SCR/eco25}; RS=$HB/orfs/results/asap7/gemm16x16x8/base
T=${TILE:-$SCR/tilev11h}; T0=${TILE0:-$SCR/tilev10f}; O=${OUT:-$SCR/tt_v11h}
PER=${PER:-1429}; ACTS=${ACTS:-0.1 0.2}; TB=orfs/results/asap7/npu_tile/base
NLDM=/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM
echo "start $(date)  node $(hostname)  hard block $HB  tile $T (REP=1 reference $T0)  output $O  period $PER ps  toggle rates $ACTS"
for f in $RS/6_final.odb $RS/6_final.spef $T/$TB/6_final.odb $T/$TB/6_final.spef $T/constraint_sta.sdc; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
rm -rf $O; mkdir -p $O
# TT standard-cell libraries (platform directory inside the container)
apptainer exec --cleanenv $SIF bash -c "ls $NLDM/*RVT_TT*" > $O/ttlibs.txt 2>&1
n=$(grep -c "RVT_TT" $O/ttlibs.txt); echo "   $n TT libraries:"; sed 's|.*/|      |' $O/ttlibs.txt
[ "$n" -ge 5 ] || { echo "not enough TT libraries <<<"; exit 1; }
# every multi-bit flip-flop type (FAKE) used by the hard block must have a TT version
miss=0; for l in $HB/mcsta/lib_SS/*FAKE*.lib; do b=$(basename $l | sed 's/_SS_/_TT_/'); grep -q "$b" $O/ttlibs.txt || { echo "   no TT version: $b <<<"; miss=1; }; done
[ $miss = 0 ] || exit 1
sram=$(ls $HB/sram/*.lib | grep -v "_FF_"); echo "   SRAM .lib: $(echo $sram | wc -w) (single corner)"

hdr() {  # $1 = extra liberty files (paths inside the container)
  for l in $(cat $O/ttlibs.txt); do echo "read_liberty $l"; done
  for l in $1; do echo "read_liberty $l"; done
}
common='proc ws {dly} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -from [get_clocks clk] -to [get_clocks clk] -group_path_count 1 -endpoint_path_count 1] {
    set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  if {$m eq "none"} { return "none" }; return [format %.1f $m]
}
proc nv {dly} { return [llength [find_timing_paths -path_delay $dly -from [get_clocks clk] -to [get_clocks clk] -slack_max 0 -group_path_count 200000 -endpoint_path_count 1]] }
proc pw {tag} {
  foreach a $::ACTS {
    set_power_activity -global -activity $a -duty 0.5
    report_power > /out/pwr_${tag}_$a.txt
    puts "PWRDONE $tag $a"
  }
}'

echo "== 1) hard block TT: timing + timing model + power  $(date +%H:%M)"
{ hdr "$(for l in $sram; do echo /hbg/sram/$(basename $l); done)"
  cat << TCL
read_db /res/6_final.odb
create_clock -name clk -period $PER [get_ports clk]
read_spef /res/6_final.spef
set_propagated_clock [all_clocks]
set ACTS {$ACTS}
puts "LOAD_OK"
TCL
  echo "$common"
  cat << 'TCL'
set s [ws max]; puts "TT hb setup $s (violations [nv max]) hold [ws min] (violations [nv min])"
if {[catch {write_timing_model -library_name gemm_top5_tt -cell_name gemm_top5 /out/gemm_top5_tt.lib} e]} { puts "LIB_FAIL: $e" } else { puts "LIB_OK" }
pw hb
puts "==END=="
TCL
} > $O/hb_tt.tcl
apptainer exec --cleanenv -B $RS:/res -B $HB:/hbg -B $O:/out $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && openroad -no_splash -exit /out/hb_tt.tcl" > $O/hb_tt.txt 2>&1
grep -a "^TT\|LIB_OK\|LIB_FAIL\|^LOAD_OK" $O/hb_tt.txt | sed 's/^/   /'
grep -a -i "no liberty\|not found\|^Error\|\[ERROR" $O/hb_tt.txt | head -5 | sed 's/^/   !! /'
grep -q "==END==" $O/hb_tt.txt && [ -s $O/gemm_top5_tt.lib ] || { echo "   hard-block step did not finish, last 20 lines: <<<"; tail -20 $O/hb_tt.txt; exit 1; }
echo "   end $(date +%H:%M)"

echo "== 2) tile TT: timing + top-level power ($T and the REP=1 $T0)  $(date +%H:%M)"
for k in new old; do
  D=$T; [ $k = old ] && D=$T0
  [ -s $D/$TB/6_final.odb ] && [ -s $D/$TB/6_final.spef ] || { echo "   $k: $D missing files, skipped"; continue; }
  { hdr "/out/gemm_top5_tt.lib"
    echo "read_db /t/$TB/6_final.odb"
    if [ -s $D/constraint_sta.sdc ]; then echo "read_sdc /t/constraint_sta.sdc"; else echo "create_clock -name clk -period $PER [get_ports clk]"; fi
    echo "read_spef /t/$TB/6_final.spef"; echo "set_propagated_clock [get_clocks clk]"; echo "set ACTS {$ACTS}"; echo 'puts "LOAD_OK"'
    echo "$common"
    cat << TCL
puts "TT tile_$k setup [ws max] (violations [nv max]) hold [ws min] (violations [nv min])"
puts "CELLS tile_$k [llength [get_cells *]]"
pw tile_$k
puts "==END=="
TCL
  } > $O/tile_$k.tcl
  apptainer exec --cleanenv -B $D:/t -B $O:/out $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && openroad -no_splash -exit /out/tile_$k.tcl" > $O/tile_$k.txt 2>&1 &
done
wait
for k in new old; do
  [ -f $O/tile_$k.txt ] || continue
  grep -a "^TT\|^CELLS" $O/tile_$k.txt | sed 's/^/   /'
  grep -a -i "no liberty\|not found\|^Error\|\[ERROR" $O/tile_$k.txt | head -5 | sed 's/^/   !! /'
  grep -q "==END==" $O/tile_$k.txt || { echo "   tile_$k did not finish, last 15 lines: <<<"; tail -15 $O/tile_$k.txt; }
done

echo "== 3) summary (TT, period $PER ps)"
for l in $(grep -ah "^TT" $O/hb_tt.txt $O/tile_*.txt | awk '{print $2"|"$4}'); do
  n=${l%|*}; s=${l#*|}; awk -v n=$n -v s=$s -v p=$PER 'BEGIN{ if (s+0==s) printf "   %-9s internal max frequency about %.0f MHz (setup slack %s ps)\n", n, 1e6/(p-s), s }'
done
echo "   power (watts; Sequential / Combinational / Clock / Macro / total), frequency $(awk -v p=$PER 'BEGIN{printf "%.0f", 1e6/p}') MHz:"
for f in $(ls $O/pwr_*.txt 2>/dev/null); do
  b=$(basename $f .txt | sed 's/^pwr_//')
  awk -v b=$b '/^(Sequential|Combinational|Clock|Macro|Total)/{v[$1]=$(NF-1)} END{printf "   %-16s sequential %s  combinational %s  clock %s  macro %s  total %s\n", b, v["Sequential"], v["Combinational"], v["Clock"], v["Macro"], v["Total"]}' $f
done
echo "   whole tile = hb + tile_new (same toggle rate); extra top-level power of REP=2 = tile_new - tile_old"
echo "end $(date)"
