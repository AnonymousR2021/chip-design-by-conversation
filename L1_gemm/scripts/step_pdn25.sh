#!/bin/bash
#SBATCH -J npu_pdn25
#SBATCH -p day
#SBATCH -c 16
#SBATCH --mem=180G
#SBATCH -t 23:59:00
#SBATCH -o logs/npu/pdn25_%j.txt
# Round 25: bring the hard-block power up to M7 (the hierarchical tile must connect power from above).
#   v2: starts from round 24 (final version), not round 22. Round-24 abstract: power / ground pins only on M6 (spanning the whole hard block, both ends 1 um from the edge), and M1 ~ M7 are all obstructions in the LEF -> the tile cannot connect from above or from the sides.
#   Industry practice: the hard block brings power to its own top layer (here M7, vertical); the level above (tile) crosses the hard block with M8 horizontal stripes and drops V7 at the crossings.
#   Method: start from the round-24 (final) 4_cts.odb = round-22 placement + clock tree + the 1362 buffers inserted by the round-24 post-route hold repair (placed, wiring removed).
#         Remove the old power grid, rebuild it with the platform PDN script + M7 power stripes (pins moved to M7), save as a new 4_cts.odb;
#         with RUN=1 ORFS continues global route -> detailed route -> GDS (same segment of the flow as round 24). M7 loses a few % of routing, routing will change; check signoff afterwards and repair hold once more if needed.
#   Default (RUN=0) = dry test: only the power grid + checks (connectivity / M7 stripe count / pin layer / trial LEF write), no ORFS, about 20 minutes.
#   Usage: sbatch step_pdn25.sh            (dry test)
#         RUN=1 sbatch step_pdn25.sh      (dry test + run to the end)
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
CH=$(readlink -f $NPU/chip3); SIF=$NPU/images/orfs.sif; NC=${SLURM_CPUS_PER_TASK:-16}; SCR=${SCR:-/scratch/$USER}
SRC=${SRC:-$SCR/eco24}; G=${OUT:-$SCR/pdn25}; GR=$CH/syn/gds_F2-n_$(basename $G)_res; RUN=${RUN:-0}
M7W=${M7W:-0.288}; M7S=${M7S:-0.096}; M7P=${M7P:-21.6}; M7O=${M7O:-1.0}
D=asap7/gemm16x16x8/base; R=$G/orfs/reports/$D; S=$G/orfs/results/$D; LG=$G/orfs/logs/$D
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
echo "start $(date)  node $(hostname)  source $SRC -> $G  RUN=$RUN  M7 stripes: width $M7W spacing $M7S pitch $M7P offset $M7O um"
for f in $SRC/config.mk $SRC/orfs/results/$D/4_cts.odb $SRC/orfs/results/$D/4_cts.sdc; do [ -s $f ] || { echo "source has no $f <<<"; exit 1; }; done
grep -q "^export CORNERS = wc bc" $SRC/config.mk || { echo "source config.mk has no CORNERS = wc bc <<<"; exit 1; }
grep -q "PDN_TCL" $SRC/config.mk && { echo "source config.mk already has PDN_TCL, unlike the expected (platform default) <<<"; exit 1; }

echo "== 1) copy the source up to the clock tree (keeping timestamps; 4_cts.odb is the post-ECO one from round 24)"
rm -rf $G; mkdir -p $G
tar -C $SRC --exclude='./signoff' --exclude='./mcsta' --exclude='./cpath*' --exclude='./iobud*' --exclude='./eco.*' --exclude='*/base/eco_in' --exclude='*/base/5_*' --exclude='*/base/6_*' \
    --exclude='*/route.guide' --exclude='*.gds' -cf - . | tar -C $G -xpf - || { echo "copy failed <<<"; exit 1; }
[ -s $S/4_cts.odb ] && [ -s $S/4_cts.sdc ] && [ -z "$(find $G/orfs -name '[56]_*')" ] || { echo "copy is wrong <<<"; exit 1; }

echo "== 2) make vars, find the platform PDN script"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK vars" > $G/vars.txt 2>&1
VSH=$G/orfs/objects/$D/vars.sh; VS=/gds/orfs/objects/$D/vars.sh
[ -s "$VSH" ] || { tail -15 $G/vars.txt; echo "make vars is wrong <<<"; exit 1; }
PT=$(grep -E "^export PDN_TCL=" $VSH | sed -E "s/^export PDN_TCL=//; s/^['\"]//; s/['\"]$//")
PT=$(echo "$PT" | sed -E 's#\$\{FLOW_HOME\}|\$\(FLOW_HOME\)|\$FLOW_HOME#/OpenROAD-flow-scripts/flow#g')   # vars.sh contains ${FLOW_HOME}/...; inside the container FLOW_HOME = /OpenROAD-flow-scripts/flow
echo "   platform PDN script: $PT"
apptainer exec --cleanenv $SIF cat $PT > $G/pdn_platform.tcl 2>/dev/null; [ -s $G/pdn_platform.tcl ] || { echo "   cannot read $PT <<<"; exit 1; }
echo "== gate p: derive the new PDN script (top-grid pins M6 -> M7, add M7 stripes and M6-M7 connection; SRAM macro grid unchanged)"
python3 - $G/pdn_platform.tcl $G/pdn25.tcl $M7W $M7S $M7P $M7O << 'PY' || { echo "   failed <<<"; sed 's/^/     /' $G/pdn_platform.tcl; exit 1; }
import sys, re
src, dst, w, s, p, o = sys.argv[1:7]; t = open(src).read()
top = re.findall(r"^define_pdn_grid\b.*-name \{?top\}?.*$", t, re.M)
assert len(top) == 1, f"{len(top)} top-grid definition lines (should be 1)"
assert re.search(r"-pins \{?M6\}?", top[0]), f"top-grid pins are not M6: {top[0]}"
m6 = re.findall(r"^add_pdn_stripe\b.*-grid \{?top\}?.*-layer \{?M6\}?.*$", t, re.M)
assert len(m6) == 1, f"{len(m6)} top-level M6 stripe lines (should be 1)"
assert "M7" not in t, "the platform script already has M7"
t = t.replace(top[0], re.sub(r"-pins \{?M6\}?", "-pins {M7}", top[0]))
t = t.replace(m6[0], m6[0] + f"\n# round 25: power brought up to M7 (vertical), for the level above (tile) to connect down from M8\nadd_pdn_stripe -grid {{top}} -layer {{M7}} -width {{{w}}} -spacing {{{s}}} -pitch {{{p}}} -offset {{{o}}}")
cn = re.findall(r"^add_pdn_connect\b.*-grid \{?top\}?.*-layers \{?M5 M6\}?.*$", t, re.M)
assert len(cn) == 1, f"{len(cn)} top-level M5-M6 connection lines (should be 1)"
t = t.replace(cn[0], cn[0] + "\nadd_pdn_connect -grid {top} -layers {M6 M7}")
open(dst, "w").write(t)
print("   done; differences from the platform script:")
PY
diff $G/pdn_platform.tcl $G/pdn25.tcl | sed 's/^/     /'

cat > $G/pdn25_run.tcl << 'TCLEOF'
source $::env(SCRIPTS_DIR)/load.tcl
load_design 4_cts.odb 4_cts.sdc
set blk [ord::get_db_block]
proc lay {tag} {
  global blk
  foreach n {VDD VSS} {
    set net [$blk findNet $n]; set L {}
    foreach sw [$net getSWires] { foreach w [$sw getWires] { if {[$w isVia]} continue; lappend L [[$w getTechLayer] getName] } }
    set c {}; foreach l [lsort -unique $L] { lappend c "$l x[llength [lsearch -all $L $l]]" }
    set P {}; foreach t [$net getBTerms] { foreach bp [$t getBPins] { foreach b [$bp getBoxes] { lappend P [[$b getTechLayer] getName] } } }
    set pc {}; foreach l [lsort -unique $P] { lappend pc "$l x[llength [lsearch -all $P $l]]" }
    puts "$tag $n power stripes: [join $c {, }] | pins: [join $pc {, }]"
  }
}
lay OLD
# remove the old power grid (stripes + pins), then rebuild with the new script
set nsw 0; set nbp 0
foreach n {VDD VSS} {
  set net [$blk findNet $n]
  foreach sw [$net getSWires] { odb::dbSWire_destroy $sw; incr nsw }
  foreach t [$net getBTerms] { foreach bp [$t getBPins] { odb::dbBPin_destroy $bp; incr nbp } }
}
puts "RIPPED swires $nsw bpins $nbp"
source /gds/pdn25.tcl
if {[catch {pdngen} e]} { puts "PDNGEN_FAIL $e"; exit 1 }
puts "PDNGEN_OK"
lay NEW
foreach n {VDD VSS} { if {[catch {check_power_grid -net $n} e]} { puts "PGCHECK_FAIL $n $e" } else { puts "PGCHECK_OK $n" } }
if {[catch {write_abstract_lef /gds/pdn25_test.lef} e]} { puts "LEF_FAIL $e" } else { puts "LEF_OK" }
write_db $::env(RESULTS_DIR)/4_cts_pdn25.odb
puts "STEP written"
TCLEOF
echo "== 3) OpenROAD: round-24 post-CTS (incl. ECO buffers) -> remove old power grid -> new power grid (with M7) -> checks  $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && source $VS > /dev/null && cd /OpenROAD-flow-scripts/flow && export RESULTS_DIR=/gds/orfs/results/$D OBJECTS_DIR=/gds/orfs/objects/$D REPORTS_DIR=/gds/orfs/reports/$D LOG_DIR=/gds/orfs/logs/$D && mkdir -p \$REPORTS_DIR \$LOG_DIR && openroad -no_splash -threads $NC -exit /gds/pdn25_run.tcl" > $G/pdn25.txt 2>&1
echo "   end $(date +%H:%M)"
grep -aE "^(OLD|NEW|RIPPED|PDNGEN|PGCHECK|LEF_|STEP)|PSM-|PDN-0|ERROR" $G/pdn25.txt | head -30 | sed 's/^/   /'
echo "== gate q: does the new power grid have M7 stripes and M7 pins, unchanged M1 / M2 / M5 / M6 stripe counts, both nets connected, and power pins on M7 in the LEF?"
ok=1
for n in VDD VSS; do
  o=$(grep -a "^OLD $n " $G/pdn25.txt); w=$(grep -a "^NEW $n " $G/pdn25.txt)
  for l in M1 M2 M5 M6; do
    a=$(echo "$o" | grep -oE "$l x[0-9]+" | head -1); b=$(echo "$w" | grep -oE "$l x[0-9]+" | head -1)
    [ -n "$a" ] && [ "$a" = "$b" ] || { echo "   $n $l stripe count changed: ${a:-none} -> ${b:-none} <<<"; ok=0; }
  done
  echo "$w" | grep -qE "power stripes: .*M7 x[1-9]" || { echo "   $n has no M7 stripes <<<"; ok=0; }
  echo "$w" | grep -qE "pins: .*M7 x[1-9]" || { echo "   $n pins are not on M7 <<<"; ok=0; }
  grep -aq "^PGCHECK_OK $n" $G/pdn25.txt || { echo "   $n connectivity check failed <<<"; ok=0; }
done
if [ -s $G/pdn25_test.lef ]; then
  echo "   power / ground pins in the trial LEF:"; awk '/^ *PIN /{p=$2} /^ *OBS/{p=""} /^ *END /{if($2==p)p=""} /USE (POWER|GROUND)/{u[p]=$2} /LAYER/ && (p in u){l[p" "$2]++} END{for(k in l) print "     "k" x"l[k]}' $G/pdn25_test.lef | sort
  awk '/^ *PIN /{p=$2} /^ *OBS/{p=""} /^ *END /{if($2==p)p=""} /USE (POWER|GROUND)/{u[p]=1} /LAYER M7/ && (p in u){f=1} END{exit !f}' $G/pdn25_test.lef || { echo "   power pins in the LEF have no M7 <<<"; ok=0; }
else echo "   LEF not written <<<"; ok=0; fi
grep -aq "^STEP written" $G/pdn25.txt && [ -s $S/4_cts_pdn25.odb ] || { echo "   4_cts_pdn25.odb not written <<<"; ok=0; }
[ $ok = 1 ] || { echo "   failed -- stopping here"; exit 1; }
echo "   passed"
if [ "$RUN" != 1 ]; then echo "== dry test done (RUN=0), ORFS not run.  $(date)"; exit 0; fi

echo "== 4) new 4_cts.odb (with M7 power); config records the new PDN script (timestamps kept so ORFS does not redo earlier steps)"
mv $S/4_cts.odb $S/4_cts_eco24.odb && cp -p $S/4_cts_pdn25.odb $S/4_cts.odb && touch $S/4_cts.odb
cp -p $G/config.mk $G/config.mk.orig
printf '# round 25: power grid adds M7 (pins are on M7); the power grid is already built in 4_cts.odb\nexport PDN_TCL = /gds/pdn25.tcl\n' >> $G/config.mk
touch -r $G/config.mk.orig $G/config.mk
T0=$(stat -c %Y $S/4_cts.odb)
echo "== 5) ORFS: global route -> detailed route -> GDS  $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK finish" > $G/2_orfs.txt 2>&1; rc=$?
echo "   ORFS exit code $rc  $(date +%H:%M)"
[ "$(stat -c %Y $S/4_cts.odb)" = "$T0" ] || echo "   [note] 4_cts.odb was regenerated <<<"
grep -h "RSZ-0046\|RSZ-0032" $LG/4_1_cts.log $LG/5_1_grt.log 2>/dev/null | sed 's/^/   hold repair: /'
[ $rc -eq 0 ] || { echo "!! ORFS stopped midway, last 40 lines:"; tail -40 $G/2_orfs.txt; }
echo "== 6) results"
[ -f $S/6_final.gds ] && echo "   GDS: $(ls -la $S/6_final.gds | awk '{printf "%.0f MB", $5/1048576}')  $S/6_final.gds" || echo "   no GDS <<<"
[ -f $R/6_finish.rpt ] && grep "^clk period_min" $R/6_finish.rpt | head -1 | sed 's/^/   final (SS corner, ORFS own report) /'
if [ -s $R/5_route_drc.rpt ]; then echo "   DRC: $(grep -c "violation type" $R/5_route_drc.rpt)"; else echo "   DRC: 0"; fi
grep -h "ANT-000[12]" $LG/5_*.log $LG/6_*.log 2>/dev/null | tail -2 | sed 's/^/   antenna: /'
mkdir -p $GR && cp -r $R $LG $GR/ 2>/dev/null && cp $G/2_orfs.txt $G/pdn25.txt $G/pdn25.tcl $G/config.mk $GR/ 2>/dev/null && echo "   reports copied back to $GR"
[ -f $S/6_final.gds ] || exit 1
echo "end $(date)"
