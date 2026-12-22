#!/bin/bash
#SBATCH -J npu_ppac
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=128G
#SBATCH -t 3:00:00
#SBATCH -o logs/npu/ppac_%j.txt
# ppa_clu (read-only): PPA of the 16-tile cluster (adapted from the 2-tile ppa_pair), same basis as the tile's step_tt11 (TT corner, 700 MHz, global toggle-rate assumption 0.1 / 0.2, report_power).
#   (1) TT timing: internal setup / hold, max frequency (SS is already in signoff)
#   (2) power: the tile macro's .lib (ETM) has timing but no power, so only the cluster head + top-level standard cells are counted here; tile power is added from step_tt11 run separately on tile v13
#   (3) area: die / two tiles / standard cells by category (hold buffers hold*, clock (clkbuf / ctrunk / wire on clock nets), registers, other logic, fill / tap / decap)
#   tile power (step_tt11, tile v13, TT): toggle rate 0.1 -> TW1 W, 0.2 -> TW2 W (default 0.595 / 0.745), multiplied by the tile count and added.
#   Usage: OUT=$SCR/clu1e sbatch clu1/ppa_clu.sh   (ATT= tile TT .lib, default $SCR/abs_tile_v13/npu_tile_tt.lib)
NPU=${NPU:-$HOME/npu}
SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}; G=${OUT:-$SCR/clu1e}
TW1=${TW1:-0.595}; TW2=${TW2:-0.745}
ATT=${ATT:-$SCR/abs_tile_v13/npu_tile_tt.lib}; PER=${PER:-1429}; ACTS=${ACTS:-0.1 0.2}
D=asap7/npu_clu/base; S=$G/orfs/results/$D; NLDM=/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM
echo "start $(date)  $G  tile TT library $ATT  period $PER  toggle rates $ACTS"
for f in $S/6_final.odb $S/6_final.spef $G/constraint_sta.sdc $ATT; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
mkdir -p $G/ppa; cp $ATT $G/ppa/npu_tile_tt.lib
apptainer exec --cleanenv $SIF bash -c "ls $NLDM/*RVT_TT*" > $G/ppa/ttlibs.txt 2>&1
n=$(grep -c "RVT_TT" $G/ppa/ttlibs.txt); echo "   $n TT standard-cell libraries"; [ "$n" -ge 5 ] || { echo "not enough TT libraries <<<"; exit 1; }
{ for l in $(cat $G/ppa/ttlibs.txt); do echo "read_liberty $l"; done
  echo "read_liberty /gds/ppa/npu_tile_tt.lib"
  echo "read_db /gds/orfs/results/$D/6_final.odb"; echo "read_sdc /gds/constraint_sta.sdc"; echo "read_spef /gds/orfs/results/$D/6_final.spef"
  echo "set_propagated_clock [get_clocks clk]"; echo "set ACTS {$ACTS}"
  cat << 'TCL'
proc ws {dly} { set m none
  foreach p [find_timing_paths -path_delay $dly -from [get_clocks clk] -to [get_clocks clk] -group_path_count 1 -endpoint_path_count 1] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return [expr {$m eq "none" ? "none" : [format %.1f $m]}] }
proc nv {dly} { return [llength [find_timing_paths -path_delay $dly -from [get_clocks clk] -to [get_clocks clk] -slack_max 0 -group_path_count 200000 -endpoint_path_count 1]] }
puts "TT clu setup [ws max] (violations [nv max]) hold [ws min] (violations [nv min])"
foreach a $ACTS {
  set_power_activity -global -activity $a -duty 0.5
  report_power > /gds/ppa/pwr_clu_$a.txt
  puts "PWRDONE $a"
}
# area by class (um^2): cell outline area
set blk [ord::get_db_block]; set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
set ck {}; foreach n [$blk getNets] { if {[$n getSigType] eq "CLOCK" || [regexp {^(clk|clknet_|ctrunk)} [$n getName]]} { foreach it [$n getITerms] { if {[$it isOutputSignal]} { dict set ck [[$it getInst] getName] 1 } } } }
array set A {}; array set N {}
foreach i [$blk getInsts] {
  set m [$i getMaster]; set mn [$m getName]; set nm [$i getName]
  set a [expr {[$m getWidth] / $u * [$m getHeight] / $u}]
  if {$mn eq "npu_tile"} { set k tile } elseif {[regexp {FILLER|TAPCELL|DECAP} $mn]} { set k fill } elseif {[regexp {^hold} $nm]} { set k hold } \
  elseif {[dict exists $ck $nm] || [regexp {^(clkbuf|ctrunk|clkload)} $nm]} { set k clock } elseif {[regexp {DFF|SDF|DHL|DLL} $mn]} { set k reg } else { set k logic }
  if {![info exists A($k)]} { set A($k) 0; set N($k) 0 }
  set A($k) [expr {$A($k) + $a}]; incr N($k)
}
set d [$blk getDieArea]; puts "AREA die [format %.1f [expr {[$d dx] / $u * [$d dy] / $u}]]"
foreach k {tile reg logic hold clock fill} { if {[info exists A($k)]} { puts "AREA $k [format %.1f $A($k)] $N($k)" } }
puts "==END=="
TCL
} > $G/ppa/ppa.tcl
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && openroad -no_splash -exit /gds/ppa/ppa.tcl" > $G/ppa/ppa.txt 2>&1
grep -a -i "^Error\|\[ERROR" $G/ppa/ppa.txt | head -5 | sed 's/^/   !! /'
grep -q "==END==" $G/ppa/ppa.txt || { echo "   did not finish, last 15 lines: <<<"; tail -15 $G/ppa/ppa.txt; exit 1; }
echo "== 1) TT timing (period $PER ps)"
grep -a "^TT" $G/ppa/ppa.txt | sed 's/^/   /'
s=$(awk '$1=="TT"{print $4}' $G/ppa/ppa.txt); awk -v s=$s -v p=$PER 'BEGIN{ if (s+0==s) printf "   cluster head / between-tile part TT max about %.0f MHz\n", 1e6/(p-s) }'
echo "== 2) power (watts, cluster head + top-level standard cells only; the tile macros have no power model) -- sequential / combinational / clock / macro / total"
NT=$(awk '$1=="AREA" && $2=="tile"{print $4}' $G/ppa/ppa.txt)
for f in $(ls $G/ppa/pwr_clu_*.txt); do
  b=$(basename $f .txt | sed 's/^pwr_clu_//')
  awk -v b=$b '/^(Sequential|Combinational|Clock|Macro|Total)/{v[$1]=$(NF-1)} END{printf "   toggle rate %-4s sequential %s  combinational %s  clock %s  macro %s  total %s\n", b, v["Sequential"], v["Combinational"], v["Clock"], v["Macro"], v["Total"]}' $f
  tw=$([ "$b" = 0.1 ] && echo $TW1 || echo $TW2); tot=$(awk '/^Total/{print $(NF-1)}' $f)
  awk -v n=${NT:-16} -v tw=$tw -v t=$tot -v b=$b 'BEGIN{ if (t+0==t) printf "     -> whole cluster (toggle rate %s): %d tiles x %.3f W + cluster head / clock tree / top level %.3f W = %.2f W (top level %.1f%%)\n", b, n, tw, t, n*tw+t, 100*t/(n*tw+t) }'
done
echo "== 3) area (um^2, cell outlines)"
awk '$1=="AREA" && $2=="die"{die=$3} $1=="AREA" && $2!="die"{a[$2]=$3; n[$2]=$4; if ($2!="tile" && $2!="fill") std+=$3}
  END{ printf "   die %.0f um^2 (%.3f mm^2)\n", die, die/1e6;
       printf "   %d tiles %.0f (%.1f%% die)\n", n["tile"], a["tile"], 100*a["tile"]/die;
       printf "   cluster head + top-level standard cells (excl. fill) %.0f (%.1f%% die)\n", std, 100*std/die;
       split("reg logic hold clock", ks, " "); for (i=1;i<=4;i++) { k=ks[i]; printf "     %-6s %8.0f um^2  %6d  (%.1f%% of standard cells)\n", k, a[k], n[k], 100*a[k]/std }
       printf "   fill / tap / decap %.0f (%d)\n", a["fill"], n["fill"] }' $G/ppa/ppa.txt
echo "end $(date)"
