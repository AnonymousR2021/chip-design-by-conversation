#!/bin/bash
#SBATCH -J npu_eco13
#SBATCH -p day
#SBATCH --requeue
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/npu/eco13_%j.txt
# eco13: on the signed-off tile (default tilev11h) only add M9 power stripes (for the level above to connect power); no rerun of placement / CTS / global routing.
#   Why: rerunning the whole tile (tilev12 / v12b) goes through the post-route random variation of about 130 ps every time (grtexp: v12 global-route estimate +54, signoff -75),
#     and paths with small margin take turns going negative. v11h itself came from re-detail-routing v11e's global-route paths (+97 -> +106.6), with little variation.
#   Method (the eco12 recipe with the middle step replaced by adding power):
#     1) copy the source up to global routing, read 5_1_grt.odb (placement / clock tree / global-route paths are all v11h's)
#     2) existing power wires become an "existing grid" (define_pdn_grid -existing); the new grid has only vertical M9 stripes (as in tilev12: one pair every P9P um, width P9W,
#        offset P9O, reaching the top and bottom boundaries, -pins {M9} makes them power pins), M8-M9 vias; pdngen without -reset (existing power wires untouched)
#     3) gate: >= 15 M9 stripes each for VDD / VSS, all reaching the top and bottom edges, all pins; new M8-M9 vias > 0; no existing power wire lost; both nets connected
#     4) write back 5_1_grt.odb; ORFS continues from detailed routing (as in eco12; stops at LEC) -> lec10 -> fin10 (SRCDIR=.../tileh12)
#   DRY=1: only 1) ~ 3), no results written, ORFS not run.
#   Usage: SRC=$SCR/tilev11h OUT=$SCR/tilev13 sbatch step_eco13.sh
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif; NC=${SLURM_CPUS_PER_TASK:-12}; SCR=${SCR:-/scratch/$USER}
SRC=${SRC:-$SCR/tilev11h}; G=${OUT:-$SCR/tilev13}
P9W=${P9W:-0.48}; P9P=${P9P:-43.2}; P9O=${P9O:-10.8}
D=asap7/npu_tile/base; R=$G/orfs/reports/$D; S=$G/orfs/results/$D; LG=$G/orfs/logs/$D; SS0=$SRC/orfs/results/$D
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
echo "start $(date)  node $(hostname)  CPU $NC  source $SRC -> $G  M9 stripes: width $P9W, one pair every $P9P um, offset $P9O, DRY=${DRY:-0}"
[ "$(readlink -f $SRC)" != "$(readlink -f $G)" ] || { echo "OUT cannot be the same directory as the source <<<"; exit 1; }
for f in $SRC/config.mk $SS0/5_1_grt.odb $SS0/5_1_grt.sdc; do [ -s $f ] || { echo "source has no $f <<<"; exit 1; }; done

echo "== 1) copy the source up to global routing (keeping timestamps)"
rm -rf $G; mkdir -p $G
tar -C $SRC --exclude='*/base/5_2*' --exclude='*/base/5_3*' --exclude='*/base/5_route*' --exclude='*/base/6_*' --exclude='*/base/eco_in' \
    --exclude='*.gds' --exclude='./gsta_*' --exclude='./sta_*' -cf - . | tar -C $G -xpf - || { echo "copy failed <<<"; exit 1; }
n56=$(find $G/orfs -name '5_[23]*' -o -name '6_*' | wc -l)
[ -s $S/5_1_grt.odb ] && [ -s $S/5_1_grt.sdc ] && [ "$n56" = 0 ] || { echo "copy is wrong (5_1_grt.odb / .sdc / $n56 files starting with 5_2, 5_3 or 6 remain) <<<"; exit 1; }
mkdir -p $S/eco_in && mv $S/5_1_grt.odb $S/eco_in/5_1_grt_src.odb && cp -a $S/5_1_grt.sdc $S/eco_in/5_1_grt_src.sdc
echo "   the source 5_1_grt.odb goes into eco_in/; the version with power stripes is written as a new 5_1_grt.odb"

echo "== 2) make vars"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK vars" > $G/vars.txt 2>&1
VSH=$G/orfs/objects/$D/vars.sh; VS=/gds/orfs/objects/$D/vars.sh
[ -s "$VSH" ] || { tail -15 $G/vars.txt; echo "make vars failed <<<"; exit 1; }

cat > $G/eco13.tcl << TCLEOF
source \$::env(SCRIPTS_DIR)/load.tcl
load_design eco_in/5_1_grt_src.odb eco_in/5_1_grt_src.sdc
puts "HAVE_ROUTES [grt::have_routes]"
set blk [ord::get_db_block]; set die [\$blk getDieArea]
# power-net statistics: stripes per net per layer (not vias); vias by lower/upper layer
proc pstat {tag} {
  global blk die
  foreach n {VDD VSS} {
    array unset L; array set L {}; array unset V; array set V {}; set full 0
    foreach sw [[\$blk findNet \$n] getSWires] { foreach w [\$sw getWires] {
      if {[\$w isVia]} {
        set k "?"
        catch { set v [\$w getBlockVia]; if {\$v ne "NULL" && \$v ne ""} { set k "[[\$v getBottomLayer] getName]-[[\$v getTopLayer] getName]" } }
        if {\$k eq "?"} { catch { set v [\$w getTechVia]; if {\$v ne "NULL" && \$v ne ""} { set k "[[\$v getBottomLayer] getName]-[[\$v getTopLayer] getName]" } } }
        if {[info exists V(\$k)]} { incr V(\$k) } else { set V(\$k) 1 }
        continue }
      set l [[\$w getTechLayer] getName]; if {[info exists L(\$l)]} { incr L(\$l) } else { set L(\$l) 1 }
      if {\$l eq "M9" && [\$w yMin] <= [\$die yMin] && [\$w yMax] >= [\$die yMax]} { incr full }
    } }
    set pm9 0; foreach bp [[\$blk findBTerm \$n] getBPins] { foreach b [\$bp getBoxes] { if {[[\$b getTechLayer] getName] eq "M9"} { incr pm9 } } }
    puts "PSTAT \$tag \$n stripes [join [lmap k [lsort [array names L]] {format "%s:%d" \$k \$L(\$k)}] { }] | vias [join [lmap k [lsort [array names V]] {format "%s:%d" \$k \$V(\$k)}] { }] | M9 reaching top and bottom edges \$full | pin M9 shapes \$pm9"
  }
}
pstat PRE
# v13: the u_dl copies (u_dlc_*) that cp10 creates during placement are built after the floorplan's global_connect, so their power pins are not connected (DRY: PDN-0189).
#   Redefine the same power-connection rules as the tile and run global_connect once more (no change to positions / wiring, no effect on timing).
proc nsup {} {
  set n 0
  foreach i [[ord::get_db_block] getInsts] { foreach it [\$i getITerms] {
    set t [[\$it getMTerm] getSigType]; if {(\$t eq "POWER" || \$t eq "GROUND") && [\$it getNet] eq "NULL"} { incr n } } }
  return \$n
}
set ns0 [nsup]
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDD\$} -power
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDDPE\$}
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDDCE\$}
add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {^VSS\$} -ground
add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {^VSSE\$}
global_connect
puts "SUPPLY supply pins not connected to a power net: before \$ns0, after [nsup]"
set_voltage_domain -name {CORE} -power {VDD} -ground {VSS}
if {[catch {define_pdn_grid -name {ex} -existing} e]} { puts "PDNERR existing \$e" }
if {[catch {define_pdn_grid -name {m9} -voltage_domains {CORE} -pins {M9}} e]} { puts "PDNERR m9grid \$e" }
if {[catch {add_pdn_stripe -grid {m9} -layer {M9} -width {$P9W} -spacing {0.096} -pitch {$P9P} -offset {$P9O} -extend_to_boundary} e]} { puts "PDNERR stripe \$e" }
if {[catch {add_pdn_connect -grid {m9} -layers {M8 M9}} e]} { puts "PDNERR connect_m9 \$e" }
if {[catch {add_pdn_connect -grid {ex} -layers {M8 M9}} e]} { puts "PDNWARN connect_ex (reported when the existing grid has no M9; not an error) \$e" }
if {[catch {pdngen} e]} { puts "PDNERR pdngen \$e" } else { puts "STEP pdngen" }
pstat POST
foreach n {VDD VSS} { if {[catch {check_power_grid -net \$n} e]} { puts "PGCHECK_FAIL \$n \$e" } else { puts "PGCHECK_OK \$n" } }
if {[info exists ::env(ECO_DRY)] && \$::env(ECO_DRY) == 1} { puts "STEP dry"; exit 0 }
orfs_write_db \$::env(RESULTS_DIR)/5_1_grt.odb
orfs_write_sdc \$::env(RESULTS_DIR)/5_1_grt.sdc
puts "STEP written"
TCLEOF

echo "== 3) OpenROAD: read 5_1_grt -> add M9 power stripes  $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && source $VS > /dev/null && cd /OpenROAD-flow-scripts/flow && export ECO_DRY=${DRY:-0} RESULTS_DIR=/gds/orfs/results/$D REPORTS_DIR=/gds/orfs/reports/$D LOG_DIR=/gds/orfs/logs/$D && openroad -exit -no_init /gds/eco13.tcl" > $G/eco13.txt 2>&1
rc=$?; echo "   end $(date +%H:%M)  (exit code $rc)"
grep -aE "^(STEP|HAVE_ROUTES|PSTAT|PDNERR|PDNWARN|PGCHECK|SUPPLY)|ERROR" $G/eco13.txt | head -30 | sed 's/^/   /'
echo "   PDN-0189 (power pin not connected to a net) warnings $(grep -ac "PDN-0189" $G/eco13.txt) (should be 0)"
echo "== gate: pins not connected to a power net = 0; >= 15 M9 stripes each for VDD / VSS, all reaching the top and bottom edges, all pins; new M8-M9 vias > 0; no existing power wire lost on any layer; both nets connected?"
python3 - $G/eco13.txt << 'PY' || { echo "   failed -- stopping here (details: $G/eco13.txt) <<<"; exit 1; }
import sys, re
t = open(sys.argv[1], errors="replace").read()
st = {}
for tag, n, segs, vias, full, pm9 in re.findall(r"^PSTAT (\w+) (\w+) stripes (.*?) \| vias (.*?) \| M9 reaching top and bottom edges (\d+) \| pin M9 shapes (\d+)$", t, re.M):
    L = {k: int(v) for k, v in (x.split(":") for x in segs.split())}; V = {k: int(v) for k, v in (x.split(":") for x in vias.split())}
    st[(tag, n)] = (L, V, int(full), int(pm9))
bad = 0
if re.search(r"^PDNERR", t, re.M): print("   " + "\n   ".join(re.findall(r"^PDNERR.*$", t, re.M))); bad += 1
for n in ("VDD", "VSS"):
    if ("PRE", n) not in st or ("POST", n) not in st: print(f"   {n}: before/after statistics not read <<<"); bad += 1; continue
    L0, V0, f0, p0 = st[("PRE", n)]; L1, V1, f1, p1 = st[("POST", n)]
    m9 = L1.get("M9", 0) - L0.get("M9", 0); v89 = V1.get("M8-M9", 0) - V0.get("M8-M9", 0)
    lost = [k for k in L0 if L1.get(k, 0) < L0[k]] + [k for k in V0 if V1.get(k, 0) < V0[k]]
    ok = m9 >= 15 and f1 - f0 == m9 and p1 >= 15 and v89 > 0 and not lost and f"PGCHECK_OK {n}" in t
    bad += not ok
    print(f"   {n}: new M9 stripes {m9} (reaching top and bottom edges {f1 - f0}), M9 shapes in power pins {p1}, new M8-M9 vias {v89}, "
          f"layers that lost existing power wires {lost or 'none'}, connected {'yes' if f'PGCHECK_OK {n}' in t else 'no'}" + ("" if ok else "  <<<"))
m = re.search(r"^SUPPLY .*after (\d+)", t, re.M)
if not m or m.group(1) != "0": print(f"   {m.group(1) if m else '?'} power pins still not connected to a power net <<<"); bad += 1
if "PDN-0189" in t: print(f"   {t.count('PDN-0189')} PDN-0189 warnings remain <<<"); bad += 1
sys.exit(1 if bad else 0)
PY
echo "   passed"
if [ "${DRY:-0}" = 1 ]; then echo "== DRY=1: adding power stripes tried, results not written, ORFS not run  $(date)"; exit 0; fi
grep -q "^STEP written" $G/eco13.txt && [ -s $S/5_1_grt.odb ] || { echo "   5_1_grt.odb not written <<<"; exit 1; }

echo "== 4) ORFS: detailed route -> fill -> reports (expected to stop at LEC; then lec10 + fin10)  $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK finish" > $G/2_orfs.txt 2>&1; rc=$?
echo "   ORFS exit code $rc  $(date +%H:%M)"
grep -q "do-5_1_grt\|global_route.tcl" $G/2_orfs.txt && echo "   [note] ORFS ran global routing again (it should not); result invalid <<<"
grep -h "Number of violations" $LG/5_2_route.log 2>/dev/null | tail -1 | sed 's/^/   last detailed-route iteration: /'
if [ -s $R/5_route_drc.rpt ]; then echo "   DRC: $(grep -c "violation type" $R/5_route_drc.rpt)"; else echo "   DRC: 0 (no 5_route_drc.rpt)"; fi
if grep -q "run_lec_test" $G/2_orfs.txt; then echo "   stopped at LEC (expected: copied u_dl) -> next: lec10, then fin10 (SRCDIR=.../tileh12)"
elif [ $rc -ne 0 ]; then echo "!! ORFS stopped elsewhere, last 40 lines: <<<"; tail -40 $G/2_orfs.txt; exit 1; fi
[ -s $S/5_2_route.odb ] || { echo "   no 5_2_route.odb <<<"; exit 1; }
echo "end $(date)"
