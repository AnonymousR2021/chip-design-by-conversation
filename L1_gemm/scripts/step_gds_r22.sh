#!/bin/bash
#SBATCH -J npu_gds22
#SBATCH -p day
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH -t 23:59:00
#SBATCH -o logs/gds22_%j.txt
# 16x16x8 hard block GDS round 22 = round 21 (margin 30: multi-corner repair SS + FF, F2-n, round-19 clock-tree settings, I/O hold not repaired), only the netlist changes:
#   clock gates with enable tied to 1 are inserted for the 2947 ungated flip-flops (icg_ungated.py, grouped by RTL source + position, <= 64 per group), so every flip-flop clock
#   goes "clock tree -> clock gate -> subtree -> flip-flop". Root cause: the 47 hold violations left in round 21 start at points not through a clock gate (clock arrives at 761 ps)
#   and end at points through 1 clock gate (arrives at 929 ps) -- confirmed by the CKPATH check. The netlist changed, so the flow restarts from floorplan (SRAMs still use the round-7 placement).
#   Signoff clock 1000 ps unchanged.
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
CH=$(readlink -f $NPU/chip3); SIF=$NPU/images/orfs.sif; NC=${SLURM_CPUS_PER_TASK:-16}
G4=$CH/syn/gds_F2-e_r4; G6=$CH/syn/gds_F2-e_r6; NET=$CH/syn/net_F2-n; SCR=${SCR:-/scratch/$USER}; G=$SCR/gds_F2-n_r22; GR=$CH/syn/gds_F2-n_r22_res; PER=${PER:-1000}; R19=$SCR/cts19/v4; HM=${HM:-30}; POSF=$SCR/clkpwr/ffpos.txt; ICGU=$SCR/clkpwr/icg_ungated.py; G7=$CH/syn/gds_F2-e_r7; MP7=$G7/orfs/results/asap7/gemm16x16x8/base/2_2_floorplan_macro.tcl
R=$G/orfs/reports/asap7/gemm16x16x8/base; S=$G/orfs/results/asap7/gemm16x16x8/base; LG=$G/orfs/logs/asap7/gemm16x16x8/base
echo "start $(date)  node $(hostname)  CPU $NC  work dir (scratch) $G  clock constraint $PER ps"
mkdir -p $SCR && touch $SCR/_t && [ -e $SCR/_t ] && rm $SCR/_t || { echo "scratch not writable <<<"; exit 1; }
for f in $POSF $ICGU $NET/netlist_src.v $R19/config.mk $NET/netlist.v $NET/macros.txt $NET/icg_fanout.txt $G6/constraint.sdc $G6/config.mk $G4/sram/gen_sram_fr.py $G4/sram/gen_sram.py $NPU/jobs/macro_gap.py $NPU/jobs/patch_lef.py $NPU/jobs/lef_check.py $MP7; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
grep -q "^ICGFAN OK" $NET/icg_fanout.txt || { echo "the F2-n netlist failed the clock-gate fanout check <<<"; exit 1; }
cmp -s $NET/macros.txt $G6/macros.txt || { echo "F2-n SRAM macros differ from round 6 <<<"; diff $G6/macros.txt $NET/macros.txt | head; exit 1; }
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
orfs() { apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK $1" >> $G/2_orfs.txt 2>&1; }

echo "== 1) prepare round-22 dir $G (netlist F2-n + always-on clock gates; config / constraints from round 6, optimization corner SS; SRAM placement from round 7; clock-tree settings from round 19; multi-corner + hold margin $HM ps)"
rm -rf $G; mkdir -p $G/sram; cp $NET/macros.txt $G/; cp $G6/constraint.sdc $G6/config.mk $G/
echo "== gate n: insert always-on clock gates for ungated flip-flops"
python3 $ICGU $NET/netlist.v $NET/netlist_src.v $G/netlist.v 64 --pos=$POSF > $G/icgu.txt 2>&1; sed 's/^/   /' $G/icgu.txt
grep -q "^ICGU OK" $G/icgu.txt || { echo "   failed <<<"; exit 1; }
NG=$(grep -oE "split into [0-9]+ groups" $G/icgu.txt | grep -oE "[0-9]+"); NICG0=$(grep -c "^ *ICG" $NET/netlist.v)
cp $G4/sram/gen_sram.py $G4/sram/gen_sram_fr.py $G/sram/
grep -q "^export CORNER = TC" $G/config.mk || { echo "round-6 config.mk has no CORNER = TC <<<"; exit 1; }
sed -i 's/^export CORNER = TC$/export CORNER = WC/' $G/config.mk
[ "$(grep -c "^export CORNER = WC$" $G/config.mk)" = 1 ] && ! grep -q "^export CORNER = TC" $G/config.mk || { echo "CORNER not changed to WC <<<"; exit 1; }
echo "   optimization corner: CORNER = TC -> WC (SS libraries)"
CA=$(grep "^export CTS_ARGS" $R19/config.mk); [ -n "$CA" ] && echo "$CA" | grep -q -- "-dont_use_dummy_load" || { echo "CTS_ARGS in the round-19 config.mk is wrong <<<"; exit 1; }
grep -q "^export CTS_ARGS" $G/config.mk || { echo "round-6 config.mk has no CTS_ARGS <<<"; exit 1; }
sed -i "s|^export CTS_ARGS *=.*|$CA|" $G/config.mk
echo "   clock-tree settings (round 19): $(grep "^export CTS_ARGS" $G/config.mk | cut -c1-160)"
cat >> $G/config.mk << CFGEOF
# rounds 21 / 22: multi-corner repair (SS setup + FF hold), hold repair margin $HM ps
export HOLD_SLACK_MARGIN = $HM
export CORNERS = wc bc
export WC_LIB_FILES = \$(WC_NLDM_LIB_FILES) \$(ADDITIONAL_LIBS)
export BC_LIB_FILES = \$(BC_NLDM_LIB_FILES) \$(filter-out %_SS_nldm_FAKE.lib,\$(ADDITIONAL_LIBS)) \$(subst _SS_nldm_FAKE,_FF_nldm_FAKE,\$(filter %_SS_nldm_FAKE.lib,\$(ADDITIONAL_LIBS)))
CFGEOF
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
[ "$(grep -c "^set clk_period 1000$" $G/constraint.sdc)" = 1 ] || { echo "round-6 constraint.sdc does not have a unique set clk_period 1000 <<<"; exit 1; }
sed -i "s/^set clk_period 1000$/set clk_period $PER/" $G/constraint.sdc
printf '\n# rounds 21 / 22: I/O hold is not repaired by ORFS (I/O hold of a standalone hard block comes from the virtual-clock assumption; inside the tile it becomes an internal path)\nset_false_path -hold -from [all_inputs -no_clocks]\nset_false_path -hold -to [all_outputs]\n' >> $G/constraint.sdc
echo "   constraint differences from round 6 (clock period $PER ps; I/O hold not repaired):"; diff $G6/constraint.sdc $G/constraint.sdc | grep "^[<>]" | sed 's/^/     /'
echo "   netlist: F2-n ($(grep -c DFF $G/netlist.v) flip-flops, $(grep -c ICGx $G/netlist.v) clock gates); config.mk differences from round 19:"
diff <(grep -v "^#" $R19/config.mk) <(grep -v "^#" $G/config.mk) | grep "^[<>]" | sed 's/^/     /'; echo "     (only the multi-corner / hold-margin lines should appear above: same as round 21)"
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
echo "== gate t: are the TIEHI / TIELO cells in the SS library and not in the dont-use list?"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK print-DONT_USE_CELLS print-WC_NLDM_LIB_FILES" > $G/tie.txt 2>&1
DU=$(grep "^DONT_USE_CELLS" $G/tie.txt | sed -E 's/^DONT_USE_CELLS *[:=]+ *//'); SL=$(grep "^WC_NLDM_LIB_FILES" $G/tie.txt | sed -E 's/^WC_NLDM_LIB_FILES *[:=]+ *//' | tr ' ' '\n' | grep SIMPLE)
NT=$(apptainer exec --cleanenv $SIF bash -c "zcat -f $SL | grep -cE 'cell *\( *\"?(TIEHIx1|TIELOx1)_ASAP7_75t_R'")
echo "   SIMPLE library: $SL;  TIEHIx1 / TIELOx1 in it: $NT;  dont-use cells: $DU"
BAD=0; read -ra DUA <<< "$DU"; for c in TIEHIx1_ASAP7_75t_R TIELOx1_ASAP7_75t_R; do for p in "${DUA[@]}"; do [[ $c == $p ]] && BAD=1; done; done
[ "${NT:-0}" -ge 2 ] && [ $BAD = 0 ] || { echo "   failed <<<"; exit 1; }
echo "   passed"
echo "== gate 1: LEF size / .lib same as round 4, pins >= 0.4 um from the top/bottom edges?"
n=0; for f in $G4/sram/*.lib; do b=$(basename $f); cmp -s $f $G/sram/$b || { echo "   .lib differs from round 4: $b <<<"; n=1; }; done
for f in $G4/sram/*.lef; do b=$(basename $f); [ "$(grep SIZE $f)" = "$(grep SIZE $G/sram/$b 2>/dev/null)" ] || { echo "   size differs from round 4: $b <<<"; n=1; }; done
echo "   round-4 LEF:"; python3 $NPU/jobs/lef_check.py $G4/sram 0.4 | grep -v LEFCHECK
echo "   round-22 LEF:"; python3 $NPU/jobs/lef_check.py $G/sram 0.4 | tee $G/lef_check.txt | grep -v LEFCHECK
grep -q "^LEFCHECK OK" $G/lef_check.txt || n=1
[ $n = 0 ] || { echo "   failed -- stopping here, no place-and-route; paste this log to Claude"; exit 1; }
echo "   passed (.lib byte-identical, same sizes, all pins >= 0.4 um from the top/bottom edges)"

echo "== 3) ORFS: floorplan (SRAM placement fixed from round 7, SS corner)  $(date +%H:%M)"
orfs floorplan; rc=$?
echo "   exit code $rc  $(date +%H:%M)"
M=$S/2_2_floorplan_macro.tcl
[ $rc -eq 0 ] && [ -s $M ] || { echo "!! floorplan did not finish (or no 2_2_floorplan_macro.tcl), last 30 lines:"; tail -30 $G/2_orfs.txt; ls $S; exit 1; }
python3 $NPU/jobs/macro_gap.py $M $G/netlist.v $G/sram > $G/macro_gap.txt 2>&1; sed 's/^/   /' $G/macro_gap.txt
SY=$(ls $S/1_synth.v $S/1_2_yosys.v 2>/dev/null | head -1)
N1=$(grep -c "^ *ICG" $SY); F1=$(grep -c "DFF" $SY); F0=$(grep -c "DFF" $G/netlist.v)
echo "== gate n2: clock gates after ORFS synthesis $N1 (should = original $NICG0 + new $NG), flip-flops $F1 (should = $F0)"
[ "$N1" -ge $((NICG0 + NG)) ] && [ "$F1" = "$F0" ] || { echo "   failed (always-on clock gates optimized away?) <<<"; exit 1; }
echo "   passed"
echo "== gate p: after floorplan, are the constant nets of the always-on gates ordinary signal nets, with no other net treated as power / ground?"
cat > $G/pwrnet.tcl << 'TCLEOF'
read_db [lindex [lsort [glob /gds/orfs/results/asap7/gemm16x16x8/base/2_*floorplan*.odb]] end]
set blk [ord::get_db_block]; set bad {}
foreach n [$blk getNets] { set t [$n getSigType]; if {$t in {POWER GROUND} && ![string match -nocase *VDD* [$n getName]] && ![string match -nocase *VSS* [$n getName]]} { lappend bad "[$n getName]($t)" } }
set h [$blk findNet icgu_hi_0]
puts "PWRNET icgu_hi_0 [expr {$h eq "NULL" || $h eq "" ? "not found" : [$h getSigType]}]; other power / ground nets [llength $bad]: [lrange $bad 0 4]"
TCLEOF
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && openroad -no_splash -exit /gds/pwrnet.tcl" > $G/pwrnet.txt 2>&1
grep "^PWRNET" $G/pwrnet.txt | sed 's/^/   /'
grep -q "^PWRNET icgu_hi_0 SIGNAL; other power / ground nets 0:" $G/pwrnet.txt || { echo "   failed <<<"; tail -5 $G/pwrnet.txt; exit 1; }
echo "   passed"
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
echo "== gate 2: post-CTS fmax (SS corner) >= 750 MHz? (target 800)"
awk -v f="${F:-0}" 'BEGIN{exit !(f >= 750)}' || { echo "   failed (fmax ${F:-not read}) -- stopping here, no routing; paste this log to Claude"; exit 1; }
echo "   passed ($F MHz)"
n=$(grep -c "read_liberty -corner bc" $LG/4_1_cts.log 2>/dev/null); echo "   the clock-tree step read ${n:-0} FF-corner (bc) libraries (should be >= 5) $([ "${n:-0}" -ge 5 ] || echo '<<<')"
grep -h "RSZ-0046\|RSZ-0032" $LG/4_1_cts.log 2>/dev/null | sed 's/^/   hold repair after CTS: /'
echo "== 5) ORFS: global route -> detailed route -> GDS  $(date +%H:%M)"
orfs finish; rc=$?
echo "   ORFS exit code $rc  $(date +%H:%M)"
if [ -f $LG/5_1_grt.log ]; then
  grep -A12 "GRT-0096" $LG/5_1_grt.log | grep -E "^Total" | sed 's/^/   global-route congestion: /'; grep -h "GRT-0116" $LG/5_1_grt.log | sed 's/^/   /'
  grep -E "^ *final *\|" $LG/5_1_grt.log | tail -1 | sed 's/^/   timing repair after global route (WNS in the third-to-last column): /'
  grep -h "RSZ-0046\|RSZ-0032" $LG/5_1_grt.log | sed 's/^/   hold repair after global route: /'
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
