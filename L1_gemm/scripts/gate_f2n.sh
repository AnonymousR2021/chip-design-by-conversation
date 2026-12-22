#!/bin/bash
# F2-n: accumulators of the array PEs follow the whole-row clock gate (array_ov3; clock gates 4,967 -> 2,919, lower clock power; results and cycle counts bit-identical). Run on the login node:
#   patch -> iverilog compile -> chained submission: F2-n regression (cycle counts must not change) -> accept-commit F2-n
#   -> (Verilator full layer | synthesis + clock-gate count -> GDS round 18 (SS-corner optimization, as round 17) -> TT signoff + multi-corner signoff + final critical paths;
#       also, wherever round 18 stops, run one post-CTS critical-path report)
NPU=${NPU:-$HOME/npu}
cd $NPU/chip3 || exit 1
CH=$(readlink -f $NPU/chip3)
fail() { echo "<<< failed: $1 -- no job was submitted; paste the output above to Claude"; exit 1; }
FS="array_ov3.v"
echo "== 0) write scripts to jobs/"
cat > $NPU/jobs/patch_f2n.py << 'JOBEOF'
# F2-n: accumulate registers of the array PEs are no longer gated per PE (clock power). Results and cycle counts bit-identical. Usage: python3 patch_f2n.py <chip3 dir> [acc | accres]
# Reason (round-16 signoff + clock-gating experiments): clock power 139 mW (8b 37 mW), 4,967 clock gates (8b 953); 4,096 of them come from array_ov3.v:38,
#   the enable of each PE's acc / res (26 bits each) is en_l & pv (& pf), and pv differs per PE -> two clock gates per PE; the clock tree must reach more than 5,000 clock gates.
#   Just raising the clockgate threshold does not work (threshold 32: 326 clock gates, but 120,000 flip-flops become ungated).
# Industry practice: coarse-grain clock gating (one clock gate per row), fine grain by data selection. The change:
#   acc: acc <= (pv & pf) ? prod : acc + (prod & {pv}) -- when pv = 0 add 0, value unchanged; not a "hold" feedback mux,
#        so synthesis does not extract a pv enable; acc follows the row enable (en_l) and goes into the row-level clock gate.
#   res (accres mode only): res <= res ^ ((res ^ acc) & {pv & pf}) -- equals acc when pv & pf, otherwise unchanged.
import sys, os
d = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else "acc"
assert mode in ("acc", "accres"), mode
f = os.path.join(d, "array_ov3.v"); s = open(f).read()
assert "F2-n" not in s, "F2-n already applied"
old = ("        if (pv) begin                                          // stage 2: accumulate\n"
       "            if (pf) begin res <= acc; acc <= prod; end\n"
       "            else acc <= acc + prod;\n"
       "        end\n")
assert s.count(old) == 1, "PE accumulate code not found"
new = ("        // F2-n: accumulate no longer uses pv as an enable (previously every PE generated its own clock gate, 4,096 of them); when pv = 0 add 0, value unchanged, result bit-identical\n"
       "        acc <= (pv & pf) ? prod_x : acc + (prod_x & {AW{pv}});   // stage 2: accumulate\n")
if mode == "accres":
    new += "        res <= res ^ ((res ^ acc) & {AW{pv & pf}});              // F2-n: equals acc when pv & pf, otherwise unchanged (no enable extracted)\n"
else:
    new += "        if (pv & pf) res <= acc;                                // res is still gated per PE (updated once at the block boundary)\n"
s = s.replace(old, new)
decl = "    reg signed [12:0] prod;\n"
assert s.count(decl) == 1
s = s.replace(decl, decl + "    wire signed [AW-1:0] prod_x = prod;   // F2-n: sign-extend to AW bits\n")
open(f, "w").write(s)
print(f"array_ov3.v: F2-n ({mode}) accumulate changed to add-zero form" + (", res changed to XOR form" if mode == "accres" else ""))
JOBEOF
cat > $NPU/jobs/step_syn_f2n.sh << 'JOBEOF'
#!/bin/bash
#SBATCH -J npu_synf2n
#SBATCH -p day
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -o logs/synf2n_%j.txt
# F2-n hard block 16x16x8 synthesis (Yosys, same flow as GDS round 1 step_gds_f2c.sh: synthesis only, SRAM renaming) + SRAM macros (fakeram-format LEF / LIB).
#   Results go to chip3/syn/net_F2-n/. Clock-gate fanout is still checked (< 10000); also counts the instances of local replica registers (en_rep). Does not modify the repository.
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
CH=$(readlink -f $NPU/chip3); cd $CH || exit 1
SIF=$NPU/images/orfs.sif; K=sg_r16c16s8; G=$CH/syn/net_F2-n; G1=$CH/syn/gds_F2-c; GE=$CH/syn/net_F2-m
echo "start $(date)  node $(hostname)  git $(git log --oneline | head -1)"
H=$(git log --format=%h --grep="^F2-n:" -1); [ -n "$H" ] || { echo "F2-n commit not found <<<"; exit 1; }
[ -s $G1/sram/gen_sram_fr.py ] && [ -s $G1/macros.txt ] || { echo "gen_sram_fr.py / macros.txt missing in the round-1 directory <<<"; exit 1; }
FILES="array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v"
rm -rf $G; mkdir -p $G/sram
W=$(mktemp -d); STG=$(mktemp -d)
awk '/^B64EOF$/{f=0} f{print} /base64 -d <<.B64EOF./{f=1}' $NPU/step_f1b_hpc.sh | base64 -d | tar xzf - -C $W || { echo "failed to extract helper scripts <<<"; exit 1; }
tar -C $CH --exclude=./.git --exclude='./sim_build*' --exclude='./syn/out*' --exclude='./syn/gds*' --exclude='./syn/net*' --exclude='*.vcd' --exclude='*.fst' -cf - . | tar -C $STG -xf -
for f in $FILES syn/run_syn.py; do git show $H:$f > $STG/$f || { echo "failed to get $H:$f <<<"; exit 1; }; done
grep -q "F2-f" $STG/gemm_top5.v && grep -q "EN_REP_DEFINED" $STG/tile5.v && grep -q "keep_hierarchy" $STG/syn/run_syn.py && grep -q "u_en_ln" $STG/outfuse3.v && grep -q "u_rst_r" $STG/array_ov3.v && grep -q "ks_last" $STG/gemm_top5.v && grep -q "F2-j" $STG/outfuse3.v && grep -q "F2-k" $STG/outfuse3.v && grep -q "rr \[0:13\]" $STG/tile5.v && grep -q "u_lch" $STG/gemm_top5.v && grep -q "u_i8t" $STG/gemm_top5.v && grep -q "csa41" $STG/outfuse3.v && grep -q "prod_x" $STG/array_ov3.v || { echo "the extracted files do not contain the F2-f ~ F2-n changes <<<"; exit 1; }
(cd $STG && python3 $W/addscale.py > /dev/null && python3 $W/addvw4.py > /dev/null) || { echo "failed to patch the temporary copy <<<"; exit 1; }

echo "== 1) Yosys synthesis ($H)  $(date +%H:%M)"
APPTAINERENV_SYN_PDK=asap7 APPTAINERENV_SYN_CG=1 APPTAINERENV_SYN_OUTD=syn/out_p APPTAINERENV_SYN_NOSTA=1 APPTAINERENV_SYN_TLIM=36000 \
  apptainer exec --cleanenv -B $STG:/work --pwd /work $SIF bash -c "python3 syn/run_syn.py $K" > $G/1_yosys.txt 2>&1
O=$STG/syn/out_p/$K
[ -s $O/netlist.v ] && [ -s $O/macros.txt ] || { tail -20 $G/1_yosys.txt; echo "synthesis failed <<<"; rm -rf $W $STG; exit 1; }
grep "^SYN\[" $G/1_yosys.txt | cut -c1-200
cp $O/netlist.v $O/macros.txt $G/
cp $O/netlist_src.v $G/ 2>/dev/null && echo "   also saved netlist_src.v with source line numbers (critical paths can later be traced to RTL file:line)" || echo "   [note] no netlist_src.v"
echo "   done $(date +%H:%M)  netlist $(du -h $G/netlist.v | cut -f1)"
echo "   flip-flops: F2-m $(grep -c "DFF" $GE/netlist.v)  ->  F2-n $(grep -c "DFF" $G/netlist.v)  (should be equal);  clock gates: F2-m $(grep -c ICGx $GE/netlist.v)  ->  F2-n $(grep -c ICGx $G/netlist.v)  (expected about 4,967 -> 2,919)"
NI=$(grep -c ICGx $G/netlist.v); [ "$NI" -lt 3500 ] || { echo "   clock gates did not decrease ($NI) <<<"; rm -rf $W $STG; exit 1; }
# number of copies (record only): after flattening, each keep_hierarchy instance leaves one .clk alias
for p in "LCH\[[0-9]+\]\.u_lch" "CFS\[[0-9]+\]\.u_i8" "CFS\[[0-9]+\]\.u_p14" "CFR\[[0-9]+\]\.u_i8" "u_i8t" "u_p14t"; do
  echo "   instances $p: $(grep -cE "assign .$p\.clk *=" $G/netlist.v)"; done
if cmp -s $G/macros.txt $G1/macros.txt; then echo "   SRAM macro types / counts same as F2-c"; else echo "   [note] SRAM macros differ from F2-c:"; diff $G1/macros.txt $G/macros.txt | sed 's/^/     /'; fi

echo "== 2) SRAM macros (fakeram format, same generator scripts as rounds 1 ~ 3)"
cp $STG/syn/gen_sram.py $G1/sram/gen_sram_fr.py $G/sram/
python3 $G/sram/gen_sram_fr.py $G/sram $(awk '{print $1, $2, $3}' $G/macros.txt) || { echo "SRAM macro generation failed <<<"; rm -rf $W $STG; exit 1; }
rm -rf $W $STG
echo "== 3) clock-gate fanout: F2-m (reference) / F2-n"
echo "   F2-m:"; python3 $NPU/jobs/icg_fanout.py $GE/netlist.v 10000 | sed "s/^/     /"
echo "   F2-n:"; python3 $NPU/jobs/icg_fanout.py $G/netlist.v 10000 | tee $G/icg_fanout.txt | sed "s/^/     /"
grep -q "^ICGFAN OK" $G/icg_fanout.txt || { echo "maximum clock-gate fanout still >= 10000 (other large gates remain, check with icg_who.py) <<<"; exit 1; }
echo "end $(date)  (results: $G)"
JOBEOF
cat > $NPU/jobs/step_gds_r18.sh << 'JOBEOF'
#!/bin/bash
#SBATCH -J npu_gds18
#SBATCH -p day
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH -t 23:59:00
#SBATCH -o logs/gds18_%j.txt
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
JOBEOF
cat > $NPU/regress_f2n.sh << 'JOBEOF'
#!/bin/bash
#SBATCH -J npu_regr
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 8:00:00
#SBATCH -o logs/regress_f2n_%j.txt
# F2-n regression: same test set as regress_hpc.sh (same functional checks, results must be bit-identical). Cycle rule: must equal the baseline (F2-k / F2-l) one by one (F2-n does not change cycles),
#   and the non-numeric text of every line must be identical. Also: LCH_ERROR (start copies differ from start_q && !busy_r) / CFG_ERROR / ENF_ERROR must occur 0 times;
#   the full simulation text of the 30 prefill configurations is also saved (logs/reg_f2n/prefill_full.txt), so assertion prints cannot be filtered out.
#   Read-only, no code changes, no commit.  Usage: sbatch regress_f2l.sh
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
exec 9>$NPU/logs/regress.lock; flock -n 9 || { echo "a regression job is already running, this job exits"; exit 1; }
cd $(readlink -f $NPU/chip3) || exit 1
export PYTHONPATH=$PWD:$PYTHONPATH
O=$NPU/logs/reg_f2n; mkdir -p $O
echo "start $(date)  node $(hostname)  $(iverilog -V 2>&1 | head -1)  git $(git log --oneline | head -1)"
grep -q "csa41" outfuse3.v && grep -q "F2-n" array_ov3.v || { echo "the work tree does not have the F2-m / F2-n patches <<<"; exit 1; }
ok=1
for f in baseline_times.txt r2_run_ld.txt r2_run_pd.txt r2_top.txt run_n1a.sh; do [ -f $f ] || { echo "missing $f <<<"; ok=0; }; done
# cmpnum <reference file> <new file> <regex> <name>: compare the lines extracted by the regex line by line on both sides; text identical, numbers must be identical
cmpnum() {
  python3 - "$1" "$2" "$3" "$4" <<'PY'
import re, sys
ref, new, pat, nm = sys.argv[1:5]
def rows(f): return [m.group(0) for m in re.finditer(pat, open(f, errors="replace").read())]
a, b = rows(ref), rows(new); bad = 0; ch = 0
if len(a) != len(b) or not a: print(f"   {nm}: line counts differ or no results ({len(a)} vs {len(b)}) <<<"); sys.exit(1)
for x, y in zip(a, b):
    nx = [int(v) for v in re.findall(r"\d+", x)]; ny = [int(v) for v in re.findall(r"\d+", y)]
    if re.sub(r"\d+", "#", x) != re.sub(r"\d+", "#", y) or len(nx) != len(ny): print(f"   {nm}: text differs <<<\n      before {x}\n      now {y}"); bad += 1; continue
    for p, q in zip(nx, ny):
        if q != p:
            ch += 1; d = q - p
            flag = " <<<"; bad += 1   # F2-n: cycle counts must not change
            print(f"   {nm}: {p} -> {q} ({'+' if d >= 0 else ''}{d}, {100.0 * d / max(p, 1):+.3f}%){flag}")
print(f"   {nm}: {len(a)} lines, changed numbers {ch}, non-compliant {bad}")
sys.exit(1 if bad else 0)
PY
}
echo "== 1) N1a new-feature tests (expect 23/23)"
bash run_n1a.sh > $O/n1a_new.txt 2>&1
n=$(grep -a -E "RNCH L=|NQ R=|MLP R=|LC R=" $O/n1a_new.txt | grep -ac "bit-identical")
if [ "$n" = 23 ] && ! grep -aqE "FAIL=[1-9]|no result line" $O/n1a_new.txt; then echo "23/23 bit-identical"; else echo "$n/23 <<<"; ok=0; fi
echo "== 2) R1 / R2 functional tests (expect FAIL=0)"
for t in r2 r1mlp r1blk; do bash run_$t.sh > $O/$t.txt 2>&1; done
n=$(cat $O/r2.txt $O/r1mlp.txt $O/r1blk.txt | grep -ac "bit-identical"); f=$(cat $O/r2.txt $O/r1mlp.txt $O/r1blk.txt | grep -acE "FAIL=[1-9]")
if [ "$f" = 0 ] && [ "$n" -gt 0 ]; then echo "passed (bit-identical $n lines, FAIL 0)"; else echo "bit-identical $n lines, failures $f <<<"; ok=0; fi
chk() {
  ./$1.sh > $O/$1.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" $O/$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" $O/$1.txt | head -4; return; fi
  echo "$1: functionally passed; cycles:"; cmpnum $2 $O/$1.txt "cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $1 || ok=0
}
echo "== 3) decode / full layer"
chk run_ld r2_run_ld.txt; chk run_pd r2_run_pd.txt
./run_top.sh > $O/top.txt 2>&1
n=$(grep -ac "TOP C=" $O/top.txt)
if [ "$n" = 3 ] && ! grep -aqE "FAIL=[1-9]|AXI_ERROR|MEM_SYS_ERROR" $O/top.txt; then echo "run_top: 3/3 functionally passed; cycles:"; cmpnum r2_top.txt $O/top.txt "TOP C=.*" run_top || ok=0; else echo "run_top: $n/3 <<<"; ok=0; fi
bash run_qkn.sh > $O/qkn.txt 2>&1
n=$(grep -ac "QKNORM" $O/qkn.txt)
if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" $O/qkn.txt; then echo "run_qkn: 5/5 passed"; else echo "run_qkn: $n/5 <<<"; ok=0; fi
echo "== 4) prefill regression, 30 configurations (all results must pass; simulation time must not change)"
: > $O/prefill_full.txt
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | tee -a $O/prefill_full.txt | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > $O/new_times.txt
python3 - $O/new_times.txt <<'PY' | tee $O/cmp.txt
import sys
b = [l.split() for l in open("baseline_times.txt") if l.strip()]
n = [l.split() for l in open(sys.argv[1]) if l.strip()]
bad = 0; k = 0; up = 0
if len(b) != len(n): print(f"line counts differ: baseline {len(b)}, now {len(n)}"); bad += 1
for x, y in zip(b, n):
    if x[0] == "==": continue
    k += 1
    if y[1:] != ["PASS=1", "FAIL=0"]: bad += 1; print(f"  #{k} {' '.join(y[1:])} <<< not passed"); continue
    p, q = float(x[0]), float(y[0]); d = q - p   # simulation time has decimals (e.g. 43136.00)
    flag = " <<<" if d != 0 else ""   # F2-n: must not change
    if flag: bad += 1
    if d: up += 1
    print(f"  #{k} simulation time {x[0]} -> {y[0]} ({'+' if d >= 0 else ''}{d:.2f}, {100.0 * d / p:+.3f}%){flag}")
print(f"result: {k} configs, {'all passed' if bad == 0 else f'{bad} non-compliant'}; {up} with cycle changes (rule: must not change)")
PY
grep -q "all passed" $O/cmp.txt && grep -q "^result: 30 configs" $O/cmp.txt || ok=0
echo "== 5) simulation assertions (all logs)"
c=$(cat $O/*.txt | grep -ac "LCH_ERROR"); echo "   LCH_ERROR (all logs, incl. full prefill text): $c times"; [ "$c" = 0 ] || { ok=0; cat $O/*.txt | grep -a "LCH_ERROR" | head -3; }
for e in CFG_ERROR ENF_ERROR; do c=$(ls $O/*.txt | grep -v prefill_full | xargs cat | grep -ac "$e"); echo "   $e (same logs as the F2-k acceptance): $c times"; [ "$c" = 0 ] || { ok=0; ls $O/*.txt | grep -v prefill_full | xargs cat | grep -a "$e" | head -3; }; done
echo "   (record only) full prefill text: CFG_ERROR $(grep -ac CFG_ERROR $O/prefill_full.txt) times, ENF_ERROR $(grep -ac ENF_ERROR $O/prefill_full.txt) times"
echo "end $(date)"
[ $ok = 1 ] && echo "summary: F2-n regression all passed (results bit-identical; cycles identical to F2-m; LCH / CFG / ENF_ERROR 0 times)" || echo "summary: mismatches found <<< send this log to me"
JOBEOF
echo "3d0247d3df4d33a417c5ae5d7a95c894  $NPU/jobs/patch_f2n.py
26465f5af249ad6780b2ee21df1390ae  $NPU/jobs/step_syn_f2n.sh
de09d34edaa0b3688f78da63705563d2  $NPU/jobs/step_gds_r18.sh
732c31eb4abedff8811a8a1260ddeb71  $NPU/regress_f2n.sh
5fe5a5e6db6bbadf45b4b20c80b43904  $NPU/jobs/icg_fanout.py
aa9a1c773a06bd468c3eb06bd75f9b75  $NPU/jobs/step_vl_lc.sh
a697409e92262220489262276dfe5a8a  $NPU/jobs/step_signoff3.sh
2c8862d8f7eb37949500ee7f9a111372  $NPU/jobs/step_mcsta.sh
025e41642bb529897a9d3deb279564ec  $NPU/jobs/macro_gap.py
e4351d2f061e6a3dbaccf7994481cdd0  $NPU/jobs/patch_lef.py
a3e943d910840fa55a0536eef2507b4c  $NPU/jobs/lef_check.py
3db86c5153b48b14f3ffabb192791c60  $NPU/jobs/step_cpath2.sh
bd5b1861a45e24b9eeb2eccaddcda8b2  $NPU/jobs/path_stats.py" | md5sum -c --quiet || fail "the scripts in jobs/ differ from the versions Claude tested"
echo "   all identical to the versions Claude tested"
echo "== 1) apply the F2-n patch"
if grep -q "prod_x" array_ov3.v; then echo "   already applied, skipping"
else
  [ -z "$(git status --short -uno -- '*.v' syn/run_syn.py)" ] || { git status --short -uno -- '*.v' syn/run_syn.py; fail "uncommitted changes present"; }
  git log --oneline | head -1 | grep -q " F2-m:" || fail "the latest commit is not F2-m"
  python3 $NPU/jobs/patch_f2n.py . acc || { git checkout -- $FS; fail "patching (reverted)"; }
fi
git diff HEAD --stat -- '*.v' syn/run_syn.py | sed 's/^/   /'
echo "== 2) iverilog compile: whole chip (current config) + layer_core 16x16x8"
source $NPU/npu_env.sh
iverilog -g2012 -o /tmp/gate_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/gate_$$.txt 2>&1 \
  || { grep -v "warning\|Pruning\|Padding" /tmp/gate_$$.txt | head -15; git checkout -- $FS; fail "iverilog compile of the whole chip (patch reverted)"; }
echo "   whole chip: passed"
SRC=$(grep "^VERILOG_SOURCES" Makefile.lc | sed 's/^VERILOG_SOURCES *= *//; s|\$(PWD)/||g')
iverilog -g2012 -o /tmp/gate_lc_$$.vvp -I. -s layer_core -Player_core.R=16 -Player_core.C=16 -Player_core.S=8 -Player_core.LAT=4 -Player_core.THR=1 -Player_core.NBUF=4 -Player_core.VW=1 $SRC > /tmp/gate_lc_$$.txt 2>&1 \
  || { grep -v "warning\|Pruning\|Padding" /tmp/gate_lc_$$.txt | head -15; git checkout -- $FS; fail "iverilog compile of layer_core 16x16x8 (patch reverted)"; }
echo "   layer_core 16x16x8: passed"
rm -f /tmp/gate_$$.vvp /tmp/gate_$$.txt /tmp/gate_lc_$$.vvp /tmp/gate_lc_$$.txt
echo "== 3) write the acceptance script accept_f2n.sh"
cat > $NPU/accept_f2n.sh << 'ACCEOF'
#!/bin/bash
# F2-n regression acceptance (runs automatically in the job chain): bash accept_f2l.sh <regression job id>
#   checks: F2-n regression "all passed" (results bit-identical; cycles identical to F2-m; LCH / CFG / ENF_ERROR 0 times) / work tree only changes gemm_top5.v.
#   Commits only if all hold (cycle baseline unchanged, no replacement needed).
NPU=${NPU:-$HOME/npu}
cd $NPU/chip3 || exit 1
fail() { echo "<<< stopped: $1 -- nothing was changed, later jobs will be cancelled automatically; paste this log to Claude"; exit 1; }
J=$1; L=$NPU/logs/regress_f2n_$J.txt; O=$NPU/logs/reg_f2n
[ -n "$J" ] && [ -f "$L" ] || fail "regression log $L not found"
grep -q "^end " $L || fail "regression did not end normally"
echo "== 1) repository state"
if git log --oneline | head -3 | grep -q " F2-n:"; then echo "   F2-n already committed, skipping"; exit 0; fi
git log --oneline | head -1 | grep -q " F2-m:" || fail "the latest commit is not F2-m"
[ "$(git diff HEAD --name-only -- '*.v' syn/run_syn.py baseline_times.txt r2_run_ld.txt r2_run_pd.txt r2_top.txt | sort | tr '\n' ' ')" = "array_ov3.v " ] || { git status --short -uno; fail "changed files are not F2-n's array_ov3.v"; }
grep -q "F2-n" array_ov3.v && grep -q "prod_x" array_ov3.v || fail "array_ov3.v does not contain the F2-n change"
[ $O/new_times.txt -nt $NPU/gate_f2n.sh ] && [ -s $O/prefill_full.txt ] || fail "results in logs/reg_f2n are older than gate_f2n.sh / no full prefill text (not from this regression)"
echo "   work tree only changes array_ov3.v; logs/reg_f2n is the output of this regression"
echo "== 2) regression check (results bit-identical; cycles identical to F2-m)"
grep -q "^summary: F2-n regression all passed" $L || { tail -30 $L; fail "regression did not fully pass"; }
c=$(cat $L $O/*.txt | grep -a "LCH_ERROR" | grep -vc "times"); [ "$c" = 0 ] || fail "LCH_ERROR $c times"
c=$(cat $L $(ls $O/*.txt | grep -v prefill_full) | grep -a "CFG_ERROR" | grep -vc "times"); [ "$c" = 0 ] || fail "CFG_ERROR $c times"
c=$(cat $L $(ls $O/*.txt | grep -v prefill_full) | grep -a "ENF_ERROR" | grep -vc "times"); [ "$c" = 0 ] || fail "ENF_ERROR $c times"
grep -E "^23/23|^passed \(|^run_|changed numbers|^result: |_ERROR" $L | sed 's/^/   /'
echo "== 3) commit F2-n"
git add array_ov3.v
git commit -q -F - << MSG || fail "committing F2-n"
F2-n: accumulators of the array PEs are no longer gated per PE (clock power; results and cycle counts bit-identical)

PPA analysis: round 16 (F2-m) active power 214 mW, of which clock 139 mW (8b: 114.5 / 37 mW), energy efficiency about 9.6 TOPS/W (8b about 17.9).
4,967 clock gates (8b 953), 4,096 of them from array_ov3.v:38: the enable of each PE's acc / res (26 bits each) contains pv,
and pv differs per PE -> two clock gates per PE; the clock tree must reach more than 5,000 clock gates.
Just tuning the clockgate threshold does not work (threshold 32: 326 clock gates, but 120,000 flip-flops become ungated).
F2-n (acc mode): acc <= (pv & pf) ? prod : acc + (prod & {pv}); when pv = 0 add 0, value unchanged, so synthesis no longer extracts a per-PE enable;
acc follows the row enable. res keeps per-PE gating (updated only once per block, so gating really saves power).
Synthesis-only comparison: clock gates 4,967 -> 2,919, gated flip-flops unchanged (211,018), area +0.8%; accres mode gives 871 but area +8.6% and res toggles every cycle, not chosen.
Equivalence: 200,000 random value sets bit-identical in Python. Regression $J: results bit-identical, cycles identical to F2-m (details in logs/regress_f2n_$J.txt).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
MSG
echo "   $(git log --oneline | head -1)"
[ -z "$(git status --short -uno -- '*.v' syn/run_syn.py)" ] || { git status --short -uno; fail "uncommitted changes remain"; }
echo "== done: F2-n committed"
ACCEOF
echo "ee9c312c59aa22cbef69bf06b1b502a3  $NPU/accept_f2n.sh" | md5sum -c --quiet || fail "the acceptance script differs from the version Claude tested"
echo "== 4) chained submission"
if squeue -u $USER -h -o "%j" | grep -q "npu_regr\|npu_vl\|npu_f2n\|npu_synf2n\|npu_gds18"; then echo "   regression / Verilator / F2-n jobs already running or queued (Verilator reads the work tree, cannot run alongside the patch), not submitting:"; squeue -u $USER; exit 0; fi
SL=${SCR:-/scratch/$USER}/logs; GD=${SCR:-/scratch/$USER}/gds_F2-n_r18; mkdir -p $SL
R=$(sbatch --parsable $NPU/regress_f2n.sh) || fail "submitting regression"
A=$(sbatch --parsable --dependency=afterok:$R --kill-on-invalid-dep=yes -J npu_f2n_acc -p day -c 1 --mem=4G -t 0:30:00 -o $NPU/logs/f2n_acc_%j.txt --wrap "bash $NPU/accept_f2n.sh $R") || fail "submitting acceptance"
V=$(sbatch --parsable --dependency=afterok:$A --kill-on-invalid-dep=yes $NPU/jobs/step_vl_lc.sh) || fail "submitting Verilator"
Y=$(sbatch --parsable --dependency=afterok:$A --kill-on-invalid-dep=yes $NPU/jobs/step_syn_f2n.sh) || fail "submitting synthesis"
G18=$(sbatch --parsable --dependency=afterok:$Y --kill-on-invalid-dep=yes $NPU/jobs/step_gds_r18.sh) || fail "submitting round 18"
C1=$(sbatch --parsable --dependency=afterany:$G18 --kill-on-invalid-dep=yes -o $SL/cpath2_%j.txt --export=ALL,GDSDIR=$GD,STAGE=cts,CORNERS="SS TT" $NPU/jobs/step_cpath2.sh) || fail "submitting post-CTS critical paths"
S1=$(sbatch --parsable --dependency=afterok:$G18 --kill-on-invalid-dep=yes -o $SL/signoff_%j.txt --export=ALL,GDSDIR=$GD $NPU/jobs/step_signoff3.sh) || fail "submitting signoff"
M1=$(sbatch --parsable --dependency=afterok:$G18 --kill-on-invalid-dep=yes -o $SL/mcsta_%j.txt --export=ALL,GDSDIR=$GD $NPU/jobs/step_mcsta.sh) || fail "submitting multi-corner signoff"
P1=$(sbatch --parsable --dependency=afterok:$G18 --kill-on-invalid-dep=yes -o $SL/cpath2_%j.txt --export=ALL,GDSDIR=$GD,STAGE=final,CORNERS="SS TT" $NPU/jobs/step_cpath2.sh) || fail "submitting final critical paths"
echo "regression $R -> acceptance $A -> Verilator $V | synthesis $Y -> round 18 $G18 -> post-CTS critical paths $C1 | TT signoff $S1 | multi-corner signoff $M1 | final critical paths $P1"
squeue -u $USER | grep npu
