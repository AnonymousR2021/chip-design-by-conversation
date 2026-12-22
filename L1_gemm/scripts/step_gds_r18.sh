#!/bin/bash
#SBATCH -J npu_gds18
#SBATCH -p day
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH -t 23:59:00
#SBATCH -o logs/npu/gds18_%j.txt
# 16x16x8 hard block GDS round 18: identical to round 17 (ORFS optimization corner SS, constraint 1000 ps unchanged, SRAM placement fixed from round 7); only the netlist changes to F2-n.
#   F2-n: accumulators of the array PEs follow the whole-row clock gate (clock gates 4,967 -> 2,919), to lower clock power (round 16 clock 139 mW, 8b 37 mW).
#   One change per round: comparing with round 17 shows the effect of F2-n on clock power / frequency.
#   Gates: (a) LEF (as in round 6)  (b) all libraries used by ORFS are SS corner  (c) post-CTS fmax (SS) >= 600 MHz, otherwise routing is not run.
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
CH=$(readlink -f $NPU/chip3); SIF=$NPU/images/orfs.sif; NC=${SLURM_CPUS_PER_TASK:-16}
G4=$CH/syn/gds_F2-e_r4; G6=$CH/syn/gds_F2-e_r6; NET=$CH/syn/net_F2-n; SCR=${SCR:-/scratch/$USER}; G=$SCR/gds_F2-n_r18; GR=$CH/syn/gds_F2-n_r18_res; G7=$CH/syn/gds_F2-e_r7; MP7=$G7/orfs/results/asap7/gemm16x16x8/base/2_2_floorplan_macro.tcl
R=$G/orfs/reports/asap7/gemm16x16x8/base; S=$G/orfs/results/asap7/gemm16x16x8/base; LG=$G/orfs/logs/asap7/gemm16x16x8/base
echo "start $(date)  node $(hostname)  CPU $NC  work dir (scratch) $G"
mkdir -p $SCR && touch $SCR/_t && [ -e $SCR/_t ] && rm $SCR/_t || { echo "scratch not writable <<<"; exit 1; }
for f in $NET/netlist.v $NET/macros.txt $NET/icg_fanout.txt $G6/constraint.sdc $G6/config.mk $G4/sram/gen_sram_fr.py $G4/sram/gen_sram.py $NPU/jobs/macro_gap.py $NPU/jobs/patch_lef.py $NPU/jobs/lef_check.py $MP7; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
grep -q "^ICGFAN OK" $NET/icg_fanout.txt || { echo "the F2-n netlist failed the clock-gate fanout check <<<"; exit 1; }
cmp -s $NET/macros.txt $G6/macros.txt || { echo "F2-n SRAM macros differ from round 6 <<<"; diff $G6/macros.txt $NET/macros.txt | head; exit 1; }
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
orfs() { apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK $1" >> $G/2_orfs.txt 2>&1; }

echo "== 1) prepare round-18 dir $G (netlist F2-n; config / constraints from round 6, optimization corner changed to SS; SRAM placement from round 7)"
rm -rf $G; mkdir -p $G/sram; cp $NET/netlist.v $NET/macros.txt $G/; cp $G6/constraint.sdc $G6/config.mk $G/
cp $G4/sram/gen_sram.py $G4/sram/gen_sram_fr.py $G/sram/
grep -q "^export CORNER = TC" $G/config.mk || { echo "round-6 config.mk has no CORNER = TC <<<"; exit 1; }
sed -i 's/^export CORNER = TC$/export CORNER = WC/' $G/config.mk
[ "$(grep -c "^export CORNER = WC$" $G/config.mk)" = 1 ] && ! grep -q "^export CORNER = TC" $G/config.mk || { echo "CORNER not changed to WC <<<"; exit 1; }
echo "   optimization corner: CORNER = TC -> WC (SS libraries)"
cp $MP7 $G/macro_place.tcl
grep -q "MACRO_PLACEMENT" $G/config.mk && { echo "config.mk already has a MACRO_PLACEMENT setting, not stacking another <<<"; exit 1; }
echo "export MACRO_PLACEMENT_TCL = /gds/macro_place.tcl" >> $G/config.mk
# SRAM names in the round-7 placement must match the SRAM instances of the F2-n netlist one to one (151)
grep -o '{[^}]*}' $G/macro_place.tcl | awk 'NR%2==1' | tr -d '{}' | sed 's/\\//g' | sort > $G/mp_names.txt
NM=$(wc -l < $G/mp_names.txt)
n=0; while read -r m; do grep -qF "$m " $G/netlist.v || { echo "   $m from the round-7 placement not found in the F2-n netlist <<<"; n=1; }; done < $G/mp_names.txt
[ "$NM" = 151 ] && [ $n = 0 ] || { echo "   SRAM placement does not match ($NM in round 7) -- stopping here <<<"; exit 1; }
echo "   SRAM placement: all 151 SRAM names of round 7 found in the F2-n netlist; MACRO_PLACEMENT_TCL added to config.mk"
grep -q "^set_clock_latency 1300 \[get_clocks vclk\]$" $G/constraint.sdc || { echo "round-6 constraint.sdc has no vclk latency 1300 <<<"; exit 1; }
echo "   netlist: F2-n ($(grep -c DFF $G/netlist.v) flip-flops, $(grep -c ICGx $G/netlist.v) clock gates); constraints byte-identical to round 6, config.mk only changes CORNER"
echo "== gate 0: are the standard-cell libraries used by ORFS SS corner?"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK print-LIB_FILES print-CORNER" > $G/libs.txt 2>&1
apptainer exec --cleanenv $SIF bash -c "grep -rlq MACRO_PLACEMENT_TCL /OpenROAD-flow-scripts/flow/scripts" || { echo "   this ORFS version does not support MACRO_PLACEMENT_TCL <<<"; exit 1; }
grep -E "^(CORNER|LIB_FILES)" $G/libs.txt | cut -c1-200 | sed 's/^/   /'
LF=$(grep "^LIB_FILES" $G/libs.txt)
echo "$LF" | grep -q "_SS_" && ! echo "$LF" | grep -qE "_(FF|TT)_" || { echo "   failed: LIB_FILES are not all SS corner <<<"; tail -5 $G/libs.txt; exit 1; }
echo "   passed ($(echo "$LF" | tr ' ' '\n' | grep -c "_SS_") SS libraries, no FF / TT)"

echo "== 2) SRAM LEF: pins away from the top/bottom edges"
o=$(python3 $NPU/jobs/patch_lef.py $G/sram/gen_sram_fr.py 2>&1) || { echo "$o"; echo "failed to patch the generator script <<<"; exit 1; }; echo "   $o"
o=$(python3 $G/sram/gen_sram_fr.py $G/sram $(awk '{print $1, $2, $3}' $G/macros.txt) 2>&1) || { echo "$o"; echo "SRAM macro generation failed <<<"; exit 1; }; echo "$o" | sed 's/^/   /'
echo "== gate 1: LEF size / .lib same as round 4, pins >= 0.4 um from the top/bottom edges?"
n=0; for f in $G4/sram/*.lib; do b=$(basename $f); cmp -s $f $G/sram/$b || { echo "   .lib differs from round 4: $b <<<"; n=1; }; done
for f in $G4/sram/*.lef; do b=$(basename $f); [ "$(grep SIZE $f)" = "$(grep SIZE $G/sram/$b 2>/dev/null)" ] || { echo "   size differs from round 4: $b <<<"; n=1; }; done
echo "   round-4 LEF:"; python3 $NPU/jobs/lef_check.py $G4/sram 0.4 | grep -v LEFCHECK
echo "   round-18 LEF:"; python3 $NPU/jobs/lef_check.py $G/sram 0.4 | tee $G/lef_check.txt | grep -v LEFCHECK
grep -q "^LEFCHECK OK" $G/lef_check.txt || n=1
[ $n = 0 ] || { echo "   failed -- stopping here, no place-and-route; paste this log to Claude"; exit 1; }
echo "   passed (.lib byte-identical, same sizes, all pins >= 0.4 um from the top/bottom edges)"

echo "== 3) ORFS: floorplan (SRAM placement fixed from round 7, SS corner)  $(date +%H:%M)"
orfs floorplan; rc=$?
echo "   exit code $rc  $(date +%H:%M)"
M=$S/2_2_floorplan_macro.tcl
[ $rc -eq 0 ] && [ -s $M ] || { echo "!! floorplan did not finish (or no 2_2_floorplan_macro.tcl), last 30 lines:"; tail -30 $G/2_orfs.txt; ls $S; exit 1; }
python3 $NPU/jobs/macro_gap.py $M $G/netlist.v $G/sram > $G/macro_gap.txt 2>&1; sed 's/^/   /' $G/macro_gap.txt
echo "== gate 1b: SRAM positions after floorplan identical to round 7?"
pl() { grep -o 'macro_name {[^}]*} -location {[^}]*} -orientation [A-Z0-9]*' $1 | sort; }
if diff <(pl $MP7) <(pl $M) > $G/mp_diff.txt && [ "$(pl $M | wc -l)" = 151 ]; then echo "   passed (all 151 positions and orientations identical)"; else echo "   failed: $(grep -c "^>" $G/mp_diff.txt) differ -- stopping here"; head -6 $G/mp_diff.txt; exit 1; fi
echo "   (SRAMs may still abut; pins are now away from the top/bottom edges, so they can be wired even when abutting. Minimum spacing is recorded only)"

echo "== 4) ORFS: placement -> clock tree (SS corner)  $(date +%H:%M)"
orfs cts; rc=$?
echo "   exit code $rc  $(date +%H:%M)"
[ $rc -eq 0 ] && [ -f $R/4_cts_final.rpt ] || { echo "!! stopped before the clock tree, last 30 lines:"; tail -30 $G/2_orfs.txt; exit 1; }
grep "^clk period_min" $R/4_cts_final.rpt | head -1 | sed 's/^/   after CTS (SS) /'
awk '/report_clock_skew/{p=1} p' $R/4_cts_final.rpt | grep -E "source latency|target latency|setup skew" | head -3 | sed 's/^/   after CTS /'
F=$(awk '/^clk period_min/{print $7; exit}' $R/4_cts_final.rpt)
echo "== gate 2: post-CTS fmax (SS corner) >= 600 MHz?"
awk -v f="${F:-0}" 'BEGIN{exit !(f >= 600)}' || { echo "   failed (fmax ${F:-not read}) -- stopping here, no routing; paste this log to Claude"; exit 1; }
echo "   passed ($F MHz)"
echo "== 5) ORFS: global route -> detailed route -> GDS  $(date +%H:%M)"
orfs finish; rc=$?
echo "   ORFS exit code $rc  $(date +%H:%M)"
if [ -f $LG/5_1_grt.log ]; then
  grep -A12 "GRT-0096" $LG/5_1_grt.log | grep -E "^Total" | sed 's/^/   global-route congestion: /'; grep -h "GRT-0116" $LG/5_1_grt.log | sed 's/^/   /'
  grep -E "^ *final *\|" $LG/5_1_grt.log | tail -1 | sed 's/^/   timing repair after global route (WNS in the third-to-last column): /'
fi
[ $rc -eq 0 ] || { echo "!! ORFS stopped midway, last 40 lines:"; tail -40 $G/2_orfs.txt; }
echo "== 6) results"
[ -f $S/6_final.gds ] && echo "   GDS: $(ls -la $S/6_final.gds | awk '{printf "%.0f MB", $5/1048576}')  $S/6_final.gds" || echo "   no GDS <<<"
F=$R/6_finish.rpt
if [ -f $F ]; then
  grep "^clk period_min" $F | head -1 | sed 's/^/   final (SS corner, ORFS own report) /'
  grep -A3 -iE "report_tns|report_worst_slack" $F | grep -iE "^tns|^worst slack" | head -4 | sed 's/^/   final /'
  awk '/report_clock_skew/{p=1} p' $F | grep -E "source latency|target latency|setup skew" | head -3 | sed 's/^/   final /'
  grep -iE "Design area|utilization" $F | head -2 | sed 's/^/   /'
fi
echo "== 7) routing DRC / antenna"
grep -h "Number of violations" $LG/5_2_route.log 2>/dev/null | tail -1 | sed 's/^/   last detailed-route iteration: /'
if [ -s $R/5_route_drc.rpt ]; then echo "   5_route_drc.rpt: $(grep -c "violation type" $R/5_route_drc.rpt)"; grep "violation type" $R/5_route_drc.rpt | sort | uniq -c | sed 's/^/     /'; grep -A1 "violation type" $R/5_route_drc.rpt | grep srcs | head -5 | sed 's/^/     /'; else echo "   5_route_drc.rpt: empty / missing (0 DRC)"; fi
grep -h "ANT-000[12]" $LG/5_*.log $LG/6_*.log 2>/dev/null | tail -2 | sed 's/^/   antenna: /'
echo "== 8) copy reports / logs back to the project dir $GR (GDS / odb stay in scratch: $S, purged after 30 days unused)"
mkdir -p $GR && cp -r $R $LG $GR/ 2>/dev/null && cp $G/2_orfs.txt $G/config.mk $G/macro_gap.txt $GR/ 2>/dev/null && echo "   done" || echo "   copy back failed (project dir may not be writable yet; all results are still in scratch) <<<"
[ -f $S/6_final.gds ] || exit 1
echo "end $(date)"
