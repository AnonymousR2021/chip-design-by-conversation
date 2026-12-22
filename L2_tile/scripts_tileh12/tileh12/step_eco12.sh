#!/bin/bash
#SBATCH -J npu_eco12
#SBATCH -p day
#SBATCH --requeue
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/npu/eco12_%j.txt
# tile hold ECO, version 2: done on the global-route result, changing only the nets the ECO touches; the global-route paths (guides) of all other nets are kept as they are.
#   Why: eco11 (tilev11f) removed all wiring and redid global routing from scratch -> every long net changed path, setup +97 -> -9.4, 5 / 3 transition violations appeared.
#   Method (the same sequence ORFS global_route.tcl uses for its own timing repair: global_route -start_incremental -> repair -> detailed_placement -> -end_incremental):
#     1) read the source 5_1_grt.odb (with global routing) + the source 6_final.spef (real parasitics written by fin10), SS / FF corners
#     2) report pre-ECO hold (FF must match the source signoff PREBC, showing it was read correctly)
#     3) repair_timing -hold (two corners, margin HM, setup protection SM) -> detailed_placement -> incremental global routing (only changed nets routed)
#     4) compare guides before / after the ECO: guides of untouched nets must be identical (gate c; stop if not, do not continue)
#     5) write a new 5_1_grt.odb; ORFS continues from detailed routing to the end -> stops at LEC -> lec10 + fin10
#   Note: detailed routing still reruns over the whole block, but each net's path is set by its guide, and nets with unchanged guides come out essentially unchanged (eco11's drift came from redoing global routing).
#   OCV=d (percent, default 0): hold repair with a flat on-chip derate (early x (1-d%), late x (1+d%), CRPR on); gate b also judges with the derated numbers;
#     tilev11h (OCV=0) swept with ocv11: at 2% SS hold -33 (30 paths) -> v11j uses OCV=2 so that everything is >= 0 under a 2% derate. Signoff (fin10) stays at 0%, then ocv11 checks 2%.
#   Partition day only: scavenge can be preempted, and afterok dependencies break after requeueing (that is how tilev11h's lec10 got cancelled automatically).
#   PREBC=auto (v12): taken automatically from the source's sta_bc.txt (written by fin10).
#   Usage: SRC=$SCR/tilev11e OUT=$SCR/tilev11h PREBC=-22.8 sbatch step_eco12.sh   (DRY=1: up to gate c, no results written, ORFS not run)
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif; NC=${SLURM_CPUS_PER_TASK:-12}; SCR=${SCR:-/scratch/$USER}
SRC=${SRC:-$SCR/tilev11e}; G=${OUT:-$SCR/tilev11h}
HM=${HM:-20}; MBP=${MBP:-3}; SM=${SM:-50}; PREBC=${PREBC:--22.8}; OCV=${OCV:-0}
D=asap7/npu_tile/base; R=$G/orfs/reports/$D; S=$G/orfs/results/$D; LG=$G/orfs/logs/$D; SS0=$SRC/orfs/results/$D
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
echo "start $(date)  node $(hostname)  CPU $NC  source $SRC -> $G  hold margin $HM ps, buffer limit $MBP%, setup protection $SM ps, derate OCV=$OCV%, DRY=${DRY:-0}"
[ "$(readlink -f $SRC)" != "$(readlink -f $G)" ] || { echo "OUT cannot be the same directory as the source <<<"; exit 1; }
for f in $SRC/config.mk $SS0/5_1_grt.odb $SS0/5_1_grt.sdc $SS0/6_final.spef; do [ -s $f ] || { echo "source has no $f <<<"; exit 1; }; done
# v12: PREBC=auto -> take the FF internal hold (STA int <setup> <hold>) from sta_bc.txt written by fin10 in the source directory, so it can be submitted as one chain with lec10 / fin10
if [ "$PREBC" = auto ]; then PREBC=$(awk '$1=="STA" && $2=="int"{print $4; exit}' $SRC/sta_bc.txt 2>/dev/null)
  awk -v a="${PREBC:-x}" 'BEGIN{exit !(a+0==a)}' || { echo "PREBC=auto: no FF internal hold read from the source $SRC/sta_bc.txt (did fin10 run?) <<<"; exit 1; }
  echo "   PREBC=auto: FF internal hold of the source signoff = $PREBC ps"; fi

echo "== 1) copy the source up to global routing (keeping timestamps) + 6_final.spef"
rm -rf $G; mkdir -p $G
tar -C $SRC --exclude='*/base/5_2*' --exclude='*/base/5_3*' --exclude='*/base/5_route*' --exclude='*/base/6_*' --exclude='*/base/eco_in' \
    --exclude='*.gds' --exclude='./gsta_*' --exclude='./sta_*' -cf - . | tar -C $G -xpf - || { echo "copy failed <<<"; exit 1; }
mkdir -p $S/eco_in && cp -a $SS0/6_final.spef $S/eco_in/ || { echo "copying SPEF failed <<<"; exit 1; }
n56=$(find $G/orfs -name '5_[23]*' -o -name '6_*' | grep -v eco_in | wc -l)
[ -s $S/5_1_grt.odb ] && [ -s $S/5_1_grt.sdc ] && [ "$n56" = 0 ] || { echo "copy is wrong (5_1_grt.odb / .sdc / $n56 files starting with 5_2, 5_3 or 6 remain) <<<"; exit 1; }
mv $S/5_1_grt.odb $S/eco_in/5_1_grt_src.odb; cp -a $S/5_1_grt.sdc $S/eco_in/5_1_grt_src.sdc
echo "   the source 5_1_grt.odb goes into eco_in/; the ECO result is written as a new 5_1_grt.odb"

echo "== 2) make vars"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK vars" > $G/vars.txt 2>&1
VSH=$G/orfs/objects/$D/vars.sh; VS=/gds/orfs/objects/$D/vars.sh
[ -s "$VSH" ] && grep -qE "^export CORNERS=.?wc bc" $VSH || { tail -15 $G/vars.txt; echo "make vars is wrong (no vars.sh or CORNERS is not wc bc) <<<"; exit 1; }

cat > $G/eco.tcl << TCLEOF
utl::set_metrics_stage "globalroute__{}"
source \$::env(SCRIPTS_DIR)/load.tcl
erase_non_stage_variables grt
load_design eco_in/5_1_grt_src.odb eco_in/5_1_grt_src.sdc
source_step_tcl PRE GLOBAL_ROUTE
puts "HAVE_ROUTES [grt::have_routes]"
set_propagated_clock [all_clocks]
if {[catch {set cn {}; foreach c [sta::corners] { lappend cn [\$c name] }}] || [llength \$cn] == 0} { set cn {wc bc} }
puts "CORNERS \$cn"
foreach c \$cn { read_spef -corner \$c \$::env(RESULTS_DIR)/eco_in/6_final.spef }
puts "STEP loaded"
proc ws {dly c} {
  set m none
  foreach p [find_timing_paths -path_delay \$dly -corner \$c -from [get_clocks clk] -to [get_clocks clk] -group_path_count 1 -endpoint_path_count 1] {
    set s [get_property \$p slack]; if {\$m eq "none" || \$s < \$m} { set m \$s }
  }
  return \$m
}
proc nv {c} { return [llength [find_timing_paths -path_delay min -corner \$c -from [get_clocks clk] -to [get_clocks clk] -slack_max 0 -group_path_count 100000 -endpoint_path_count 1]] }
proc rep {tag} {
  global cn
  foreach c \$cn { puts "\$tag \$c hold [ws min \$c] viol [nv \$c] setup [ws max \$c]" }
}
rep PRE
puts "PERIOD [get_property [get_clocks clk] period]"
set OCVD $OCV
if {\$OCVD > 0} {
  set sta_crpr_enabled 1
  set_timing_derate -early [expr {1.0 - \$OCVD / 100.0}]
  set_timing_derate -late [expr {1.0 + \$OCVD / 100.0}]
  puts "STEP derate \$OCVD"
}
rep PREOCV
write_guides \$::env(RESULTS_DIR)/eco_in/before.guide
puts "STEP guides_before"

set res_aware ""
append_env_var res_aware ENABLE_RESISTANCE_AWARE -resistance_aware 0
set allow_congestion ""
if { [lsearch -exact \$::env(GLOBAL_ROUTE_ARGS) -allow_congestion] >= 0 } { set allow_congestion -allow_congestion }
if { [env_var_exists_and_non_empty DONT_USE_CELLS] } { set_dont_use \$::env(DONT_USE_CELLS) }
set_placement_padding -global -left \$::env(CELL_PAD_IN_SITES_DETAIL_PLACEMENT) -right \$::env(CELL_PAD_IN_SITES_DETAIL_PLACEMENT)

if {[catch {global_route -start_incremental {*}\$allow_congestion} e]} { puts "INCRERR start \$e"; exit 1 }
puts "STEP incr_started"
set n0 [llength [get_cells -hier *]]
if {[catch {repair_timing -hold -hold_margin $HM -setup_margin $SM -max_buffer_percent $MBP -verbose} e]} { puts "REPAIRERR \$e" }
set n1 [llength [get_cells -hier *]]
rep POST
puts "ECO cells_added [expr {\$n1 - \$n0}] of \$n0"
detailed_placement_helper -quiet
if {[catch {check_placement -placeable -verbose} e]} { puts "PLACEERR \$e"; exit 1 }
puts "STEP legal"
if {[catch {global_route -end_incremental {*}\$res_aware {*}\$allow_congestion -congestion_report_file \$::env(REPORTS_DIR)/congestion_eco12.rpt} e]} { puts "INCRERR end \$e"; exit 1 }
puts "STEP incr_ended"
rep LEGAL
if {\$OCVD > 0} { set_timing_derate -early 1.0; set_timing_derate -late 1.0; rep LEGAL0 }
write_guides \$::env(RESULTS_DIR)/eco_in/after.guide
puts "STEP guides_after"
if {[info exists ::env(ECO_DRY)] && \$::env(ECO_DRY) == 1} { puts "STEP dry"; exit 0 }
orfs_write_db \$::env(RESULTS_DIR)/5_1_grt.odb
orfs_write_sdc \$::env(RESULTS_DIR)/5_1_grt.sdc
puts "STEP written"
TCLEOF

echo "== 3) OpenROAD ECO (global-route result + SPEF -> internal hold repair -> legalize placement -> incremental global routing)  $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && source $VS > /dev/null && cd /OpenROAD-flow-scripts/flow && export ECO_DRY=${DRY:-0} RESULTS_DIR=/gds/orfs/results/$D REPORTS_DIR=/gds/orfs/reports/$D LOG_DIR=/gds/orfs/logs/$D && openroad -exit -no_init /gds/eco.tcl" > $G/eco.txt 2>&1
rc=$?; echo "   end $(date +%H:%M)  (exit code $rc)"
grep -E "^(STEP|HAVE_ROUTES|CORNERS|PRE|PREOCV|POST|LEGAL|LEGAL0|PERIOD|ECO|REPAIRERR|PLACEERR|INCRERR)|RSZ-00(32|46|60|66)|GRT-0(009|011|012|018)|ERROR" $G/eco.txt | head -40 | sed 's/^/   /'
v() { awk -v t=$1 -v c=$2 -v k=$3 '$1==t && $2==c {for(i=3;i<NF;i++) if($i==k){print $(i+1); exit}}' $G/eco.txt; }
ok=1
echo "== gate (a): does the loaded global routing have paths, and does pre-ECO FF internal hold match the source signoff ($PREBC, +-8 ps)?"
grep -q "^HAVE_ROUTES 1" $G/eco.txt || { echo "   no global-route paths read from 5_1_grt.odb <<<"; ok=0; }
a=$(v PRE bc hold); awk -v a="${a:-x}" -v e=$PREBC 'BEGIN{exit !(a+0==a && a > e-8 && a < e+8)}' || { echo "   bc corner pre-ECO hold ${a:-not read}, expected $PREBC <<<"; ok=0; }
[ $ok = 1 ] || { echo "   failed -- stopping here; last 20 lines:"; tail -20 $G/eco.txt; exit 1; }
echo "   passed (SS corner pre-ECO hold $(v PRE wc hold), setup $(v PRE wc setup))"
echo "== gate (b): after ECO internal hold >= 0 in both corners, SS internal setup >= 0 (all with the $OCV% derate), placement legal, incremental routing ended normally?"
echo "   derated, before ECO: SS hold $(v PREOCV wc hold) (violations $(v PREOCV wc viol)), FF hold $(v PREOCV bc hold) (violations $(v PREOCV bc viol)), SS setup $(v PREOCV wc setup)"
for c in wc bc; do a=$(v POST $c hold); awk -v a="${a:-x}" 'BEGIN{exit !(a+0==a && a >= 0)}' || { echo "   $c corner post-ECO hold ${a:-not read} < 0 <<<"; ok=0; }; done
s=$(v POST wc setup); awk -v s="${s:-x}" 'BEGIN{exit !(s+0==s && s >= 0)}' || { echo "   SS internal setup ${s:-not read} < 0 <<<"; ok=0; }
for k in legal incr_ended guides_after; do grep -q "^STEP $k" $G/eco.txt || { echo "   did not reach STEP $k <<<"; ok=0; }; done
[ "$OCV" != 0 ] && echo "   without derate (0%, signoff basis): SS hold $(v LEGAL0 wc hold), FF hold $(v LEGAL0 bc hold), SS setup $(v LEGAL0 wc setup)"
echo "   SS internal setup after ECO ${s:-?} ps (before $(v PREOCV wc setup)); $(awk '$1=="ECO"{print $3}' $G/eco.txt) cells added"
[ $ok = 1 ] || { echo "   failed -- stopping here; last 20 lines:"; tail -20 $G/eco.txt; exit 1; }

echo "== gate (c): are the global-route paths (guides) of untouched nets identical to before the ECO?"
python3 - $S/eco_in/before.guide $S/eco_in/after.guide > $G/guidediff.txt << 'PY'
import sys
def rd(p):
    g = {}; cur = None; seg = []
    for ln in open(p):
        t = ln.strip()
        if not t: continue
        if t == "(": seg = []; continue
        if t == ")": g[cur] = tuple(sorted(seg)); cur = None; continue
        if cur is None: cur = t
        else: seg.append(t)
    return g
a, b = rd(sys.argv[1]), rd(sys.argv[2])
same = sum(1 for n in a if n in b and a[n] == b[n])
chg = [n for n in a if n in b and a[n] != b[n]]
gone = [n for n in a if n not in b]; new = [n for n in b if n not in a]
print(f"GDIFF before {len(a)} after {len(b)} same {same} changed {len(chg)} removed {len(gone)} new {len(new)}")
for n in chg[:15]: print("GCHG", n)
PY
cat $G/guidediff.txt | head -20 | sed 's/^/   /'
read nb na ns nc nr nn <<< $(awk '$1=="GDIFF"{print $3, $5, $7, $9, $11, $13}' $G/guidediff.txt)
# the ECO should only touch: nets of newly added buffers + nets that were split + nets of cells moved by detailed_placement (about 3 nets per moved cell);
#   limit = added cells x 10 + 200. What we guard against is "everything rerouted" (then tens of thousands would change), so a loose limit is fine.
na_eco=$(awk '$1=="ECO"{print $3}' $G/eco.txt); lim=$(( ${na_eco:-0} * 10 + 200 ))
echo "   nets with changed paths ${nc:-?} (limit $lim = added cells ${na_eco:-?} x 10 + 200), total ${nb:-?}"
awk -v c="${nc:-x}" -v l=$lim 'BEGIN{exit !(c+0==c && c <= l)}' || { echo "   too many nets changed -- incremental routing did not limit itself to nets touched by the ECO; stopping here <<<"; exit 1; }
echo "   passed"
if [ "${DRY:-0}" = 1 ]; then echo "== DRY=1: ECO tried, results not written, ORFS not run  $(date)"; exit 0; fi
grep -q "^STEP written" $G/eco.txt && [ -s $S/5_1_grt.odb ] || { echo "   5_1_grt.odb not written <<<"; exit 1; }

echo "== 4) ORFS: detailed route -> fill -> reports (expected to stop at LEC at the end, then lec10 + fin10)  $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK finish" > $G/2_orfs.txt 2>&1; rc=$?
echo "   ORFS exit code $rc  $(date +%H:%M)"
grep -q "do-5_1_grt\|global_route.tcl" $G/2_orfs.txt && echo "   [note] ORFS ran global routing again (it should not); result invalid <<<"
grep -h "Number of violations" $LG/5_2_route.log 2>/dev/null | tail -1 | sed 's/^/   last detailed-route iteration: /'
if [ -s $R/5_route_drc.rpt ]; then echo "   DRC: $(grep -c "violation type" $R/5_route_drc.rpt)"; else echo "   DRC: 0 (no 5_route_drc.rpt)"; fi
if grep -q "run_lec_test" $G/2_orfs.txt; then echo "   stopped at LEC (expected: copied u_dl) -> next: OUT=$G sbatch lec10.sh, then fin10.sh (SRCDIR=.../tileh11g)"
elif [ $rc -ne 0 ]; then echo "!! ORFS stopped elsewhere, last 40 lines: <<<"; tail -40 $G/2_orfs.txt; exit 1; fi
[ -s $S/5_2_route.odb ] || { echo "   no 5_2_route.odb <<<"; exit 1; }
echo "end $(date)"
