#!/bin/bash
#SBATCH -J npu_clu
#SBATCH -p day
#SBATCH -c 12
#SBATCH --mem=250G
#SBATCH -t 24:00:00
#SBATCH -o logs/npu/clu_%j.txt
# ORFS flow of the 16-tile cluster (cluster head + NBT frozen tile v13 macros in one row). Generalized from the 2-tile step_pair.sh (v1 signed off, pair_frozen_v1).
#   Plan (12-05): one cluster = one row of 16 tiles, all R0, pitch 950.4 = 22 x 43.2 (one continuous M9 grid); no turns (any flip in a serpentine makes a turn in one direction of dn or up
#     exceed 950 um, requiring repeater registers + a separate clock). Layout (um): | cluster head HX | tile0 | CH | tile1 | ... | tile15 | RX |, bottom channel MYB.
#   Clock (clutrunk.tcl): the tile branch is a symmetric binary tree, equal length to all 16 tiles; the cluster-head / FIFO branches split from tile0's leaf (28 / 38 stages carried over from the 2-tile).
#   PAIR_TDLY default 29 (2-tile is 28): in the cluster the cluster-head branch splits from tile0's leaf, so the trunk is 1 stage shorter than the 2-tile (about 47 ps SS); 1 stage added so the cluster-head clock relative to tile0 is the same as in the 2-tile.
#   12-06 changed to 19: clu1's first run (TDLY 29) after CTS h2t setup -224 / t2h setup +223 (2-tile at the same stage +215 / +269); the gate suggested advancing the cluster head by 223 ps (7 stages);
#     the late cluster head also made CTS insert 3345 hold buffers (BUFx4) on tile0 up_out -> cluster head. Minus 10 stages (about 317 ps SS / 200 ps FF): h2t setup about +90,
#     h2t FF hold +286 -> about +86, t2h hold buffers greatly reduced (with fewer buffers, t2h setup also recovers some).
#   Adjacent-tile skew window (back-calculated from the measured 2-tile margins, SS): dn setup +500 / dn hold FF +140 / up setup +230 / up hold FF +282 -> about -447 ~ +222;
#     the gate uses SKLO / SKHI = -300 / +150 (with margin). All 15 adjacent tile pairs are checked.
#   Everything else (FIFO fixing + clk_F, I/O hold false path, FIRM trunk drivers, SKIP_GATE_CLONING, RESUME=cts/route/grt) is the same as the 2-tile.
#   Usage: OUT=$SCR/clu1 sbatch step_clu.sh   (NBT= tile count, default 16; DRY=1 up to the power grid, DRY=2 up to after CTS)
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
grep() { command grep -a "$@"; }
SIF=$NPU/images/orfs.sif; NC=${SLURM_CPUS_PER_TASK:-12}; SCR=${SCR:-/scratch/$USER}
D=${SRCDIR:-$NPU/jobs/clu1}; TBD=${TBD:-$NPU/jobs/tbpair}; A=${ABS:-$SCR/abs_tile_v13}; G=${OUT:-$SCR/clu1}
PER=${PER:-1429}; HLAT=${HLAT:-1400}; EXTMAX=${EXTMAX:-$((PER / 2))}; HM=${HM:-20}; SSM=${SSM:-100}; SLM=${SLM:-40}; DRY=${DRY:-0}; GATE=${GATE:--300}
HX=${HX:-80}; CH=${CH:-38.88}; RX=${RX:-15}; MYB=${MYB:-40}; MYT=${MYT:-10}; PAIR_TDLY=${PAIR_TDLY:-19}; PAIR_FDLY=${PAIR_FDLY:-38}; FIFO_X0=${FIFO_X0:-300}; FIFO_X1=${FIFO_X1:-360}; FIFO_Y0=${FIFO_Y0:-3}; PDNCHK=${PDNCHK:-1}
P9W=${P9W:-0.48}; P9P=${P9P:-43.2}; FFLO=${FFLO:-3000}; FFHI=${FFHI:-4500}
SKLO=${SKLO:--300}; SKHI=${SKHI:-150}; NBT=${NBT:-16}; HLATS=${HLATS:-5850}; HLATF=${HLATF:-3630}
NICK=npu_clu; R=$G/orfs/reports/asap7/$NICK/base; S=$G/orfs/results/asap7/$NICK/base; LG=$G/orfs/logs/asap7/$NICK/base
echo "start $(date)  node $(hostname)  CPU $NC  tile abstract $A -> $G  period $PER, cluster-head clock latency target $HLAT, cluster head $HX / channel $CH / bottom $MYB / top $MYT um, cluster-head delay $PAIR_TDLY stages, FIFO clock delay $PAIR_FDLY stages, DRY=$DRY"
for f in $A/npu_tile.lef $A/npu_tile_ss.lib $A/npu_tile_ff.lib $TBD/npu_array.v $TBD/npu_tile.v $D/clutrunk.tcl $D/pdn_stitch.tcl $D/fifoplace.tcl $D/supply.tcl $D/rccal.tcl $D/hier_ff.py; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
grep -q "hold_rising" $A/npu_tile_ff.lib && grep -q "setup_rising" $A/npu_tile_ss.lib || { echo "the tile abstract .lib has no setup / hold arcs <<<"; exit 1; }
NM9=$(awk '/^ *PIN VDD/{p=1} /^ *END VDD/{p=0} p && /LAYER/{l=$2} p && l=="M9" && /RECT/{n++} END{print n+0}' $A/npu_tile.lef)
echo "   M9 segments in the tile abstract's VDD pins: $NM9"
[ "$PDNCHK" = 0 ] || [ "$NM9" -gt 0 ] || { echo "the tile abstract's power pins have no M9 (a tile from v12 on is required; to just try the flow use PDNCHK=0) <<<"; exit 1; }
if [ -z "$RESUME" ]; then
rm -rf $G; mkdir -p $G/macro; cp $A/npu_tile.lef $A/npu_tile_ss.lib $A/npu_tile_ff.lib $G/macro/; cp $D/clutrunk.tcl $D/pdn_stitch.tcl $D/fifoplace.tcl $D/supply.tcl $D/rccal.tcl $G/
else
  # RESUME: do not delete the directory and do not rewrite any make input (RTL / config / constraints / libraries), otherwise make redoes everything.
  #   RESUME=route: route + signoff from the existing 4_1_cts.odb.  RESUME=cts: redo the clock tree from the existing 3_place.odb (with new hook scripts) + gate 4 + routing + signoff.
  [ -s $G/config.mk ] && [ -s $G/libs.txt ] && [ -s $G/constraint_sta.sdc ] || { echo "RESUME: no config / constraints in $G <<<"; exit 1; }
  case "$RESUME" in
    route) [ -s $S/4_1_cts.odb ] || { echo "RESUME=route: no 4_1_cts.odb <<<"; exit 1; }
           echo "== RESUME=route: using $S/4_1_cts.odb (time $(date -r $S/4_1_cts.odb +%m-%d_%H:%M)), skipping 1) ~ gate 4"
           rm -f $S/5_* $S/6_* $LG/5_* $LG/6_* ;;
    cts)   [ -s $S/3_place.odb ] || { echo "RESUME=cts: no 3_place.odb <<<"; exit 1; }
           # hook scripts are not make dependencies, so replacing them does not make make redo earlier steps
           cp $D/clutrunk.tcl $D/supply.tcl $D/rccal.tcl $G/
           echo "== RESUME=cts: using $S/3_place.odb (time $(date -r $S/3_place.odb +%m-%d_%H:%M)), skipping 1) ~ gate 3, redoing the clock tree with the new pairtrunk.tcl"
           rm -f $S/4_* $S/5_* $S/6_* $LG/4_* $LG/5_* $LG/6_* ;;
    grt)   # the hold ECO (step_eco_pair.sh) wrote a new 5_1_grt.odb / .sdc: continue from detailed routing (5_1_grt.* must not be deleted)
           [ -s $S/5_1_grt.odb ] && [ -s $S/5_1_grt.sdc ] || { echo "RESUME=grt: no 5_1_grt.odb / .sdc <<<"; exit 1; }
           echo "== RESUME=grt: using $S/5_1_grt.odb (time $(date -r $S/5_1_grt.odb +%m-%d_%H:%M)), skipping 1) ~ global routing"
           rm -f $S/5_2* $S/5_3* $S/5_route* $S/6_* $LG/5_2* $LG/5_3* $LG/6_*
           [ -f $G/2_orfs.txt ] && mv $G/2_orfs.txt $G/2_orfs_before_eco.txt ;;
    place) # continue placement from the existing 2_floorplan.odb (clu1 first run: 3_3 global placement killed at 134 GB; floorplan 18 minutes / power grid 48 GB need not be redone)
           [ -s $S/2_floorplan.odb ] || { echo "RESUME=place: no 2_floorplan.odb <<<"; exit 1; }
           cp $D/clutrunk.tcl $D/fifoplace.tcl $D/supply.tcl $D/rccal.tcl $G/
           echo "== RESUME=place: using $S/2_floorplan.odb (time $(date -r $S/2_floorplan.odb +%m-%d_%H:%M)), skipping 1) ~ gate 2"
           rm -f $S/3_* $S/4_* $S/5_* $S/6_* $LG/3_* $LG/4_* $LG/5_* $LG/6_* ;;
    *)     echo "RESUME supports only place / cts / route / grt <<<"; exit 1 ;;
  esac
fi
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
# clu1: ORFS variables overridden only on the make command line (config.mk unchanged, so with RESUME make does not redo earlier steps)
#   GPL_ROUTABILITY_DRIVEN=0: the first 3_3 global placement peaked at 134 GB (2-tile 7.8 GB; the area ratio is only 7.8x, but this step grew more than 17x).
#   The cluster has only about 9 thousand standard cells scattered in the cluster head and channels; routability-driven placement (inflating cells by congestion) is useless here; timing-driven is kept.
ORFSVARS=${ORFSVARS:-GPL_ROUTABILITY_DRIVEN=0}
# GRTA: global-routing arguments, overriding GLOBAL_ROUTE_ARGS on the make command line (config.mk unchanged). clu1's first 5_1_grt: after the first pass 65 cells overflowed by 1 each
#   (all in the column at tile4's right edge x=4792.8: 94% of these 0.57 um cells are covered by the tile, leaving only 1 M3 track, and all up pins exit through this column),
#   FastRoute went into "extra congestion iterations" and segfaulted with Signal 11 in iteration 2 (grtdiag 35878388). A grid-model problem at pins on the macro edge, not a real shortage of routing:
#   no extra iterations (0), continue with this little overflow, and rely on detailed-route DRC = 0 (checked by the signoff gate).
GRTA=${GRTA:--congestion_iterations 0 -verbose -allow_congestion}
orfs() { apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK $ORFSVARS GLOBAL_ROUTE_ARGS='$GRTA' $1" >> $G/2_orfs.txt 2>&1; }
# peak memory / time of each step (first cluster run, to see the scale)
memrep() { for f in $(ls -tr $LG/*.log 2>/dev/null); do m=$(grep -oE "Peak memory: [0-9]+KB" $f | tail -1 | grep -oE "[0-9]+"); t=$(grep -oE "Elapsed time: [0-9:.]+" $f | tail -1 | awk '{print $3}'); [ -n "$m" ] && printf "   memory %-26s %6.1f GB  %s\n" $(basename $f .log) $(awk -v m=$m 'BEGIN{print m/1048576}') $t; done; }
ortcl() { apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && openroad -no_splash -exit $1" > $2 2>&1; }
stop() { echo "!! $1 did not finish, last 40 lines of ORFS:"; tail -40 $G/2_orfs.txt | sed 's/^/      /'; memrep; exit 1; }

if [ -z "$RESUME" ]; then
echo "== 1) RTL, size, macro placement, pins, config, power grid, constraints"
# RTL: default parameters changed to 1 x 2; #(...) removed from the npu_tile instances (the macro's port widths are fixed in the .lib); pipe_reg in a separate file
python3 - $TBD/npu_array.v $G/npu_clu.v $NBT << 'PY' || { echo "RTL rewrite failed <<<"; exit 1; }
import re, sys
s = open(sys.argv[1]).read()
n0 = len(s)
s, a = re.subn(r"parameter NCL = 8,", "parameter NCL = 1,", s)
s, b = re.subn(r"parameter NBT = NB\b", f"parameter NBT = {int(sys.argv[3])}", s)
s, c = re.subn(r"npu_tile\s*#\(.*?\)\s*u_t\s*\(", "npu_tile u_t (", s, flags=re.S)
assert a == 1 and b == 1 and c == 1, (a, b, c)
open(sys.argv[2], "w").write(s)
print(f"   npu_clu.v: NCL 1, NBT {sys.argv[3]}, parameters removed from npu_tile instances ({n0} -> {len(s)} bytes)")
PY
awk '/^module pipe_reg/,/^endmodule/' $TBD/npu_tile.v > $G/pipe_reg.v
TW=$(grep -m1 -E '^\s*SIZE' $A/npu_tile.lef | awk '{print $2}'); TH=$(grep -m1 -E '^\s*SIZE' $A/npu_tile.lef | awk '{print $4}')
python3 - $TW $TH $HX $CH $RX $MYB $MYT $G $NBT << 'PY' || { echo "size script failed <<<"; exit 1; }
import sys, math
tw, th, hx, ch, rx, myb, myt = map(float, sys.argv[1:8]); g = sys.argv[8]; n = int(sys.argv[9])
SX, SY = 0.054, 0.27
x0 = round(round(hx / SX) * SX, 3); pitch = round(round((tw + ch) / SX) * SX, 3); y0 = round(round(myb / SY) * SY, 3)
x1 = round(x0 + pitch, 3); xl = round(x0 + (n - 1) * pitch, 3)
W = math.ceil((xl + tw + rx) / SY) * SY; H = math.ceil((y0 + th + myt) / SY) * SY
open(f"{g}/area.txt", "w").write(f"{W:.3f} {H:.3f} {x0} {x1} {y0} {pitch} {n}\n")
print(f"   {n}-tile cluster {W:.3f} x {H:.3f} um ({W * H / 1e6:.2f} mm^2); tile0 ({x0}, {y0}) ... tile{n - 1} ({xl}, {y0}); tile pitch {pitch:.3f} (= tile width + channel {pitch - tw:.3f}; / 43.2 = {pitch / 43.2:.4f})")
PY
read W H X0 X1 Y0 PITCH NB_ < $G/area.txt
cat > $G/macro_place.tcl << TCL
# NBT tiles ordered by block number BK[k] (numeric sort, not string: BK[10] would sort before BK[2]); tile k at X0 + k x PITCH, R0, fixed
set T {}
foreach i [[ord::get_db_block] getInsts] { if {[[\$i getMaster] getName] eq "npu_tile"} { regexp {BK\\\\?\\[(\\d+)\\\\?\\]} [\$i getName] -> k; lappend T [list \$k [\$i getName]] } }
set T [lsort -integer -index 0 \$T]
if {[llength \$T] != $NBT} { puts "MACROPLACE_FAIL [llength \$T] tile instances"; error "tile instance count is not $NBT" }
foreach t \$T { lassign \$t k n; place_macro -macro_name \$n -location [list [expr {$X0 + \$k * $PITCH}] $Y0] -orientation R0 }
foreach t \$T { set i [[ord::get_db_block] findInst [lindex \$t 1]]; puts "MACROPLACE [lindex \$t 1] [expr {[[\$i getBBox] xMin] / 1000.0}] [expr {[[\$i getBBox] yMin] / 1000.0}] [\$i getPlacementStatus]" }
TCL
CLKX=$(python3 -c "print(round(round(($X0 + $X0 + ($NBT - 1) * $PITCH) / 2 / 0.054) * 0.054 + 192.3, 3))")
MRPINS=$(python3 -c "
x0, x1 = $FIFO_X0, $FIFO_X1
ns = ['cl_mr_ready[0]', 'cl_mr_v[0]', 'cl_mr_src[0]'] + [f'cl_mr_addr[{k}]' for k in range(32)]
p = (x1 - x0) / len(ns)
print('\\n'.join(f'place_pin -pin_name {{{n}}} -layer M5 -location {{{round(x0 + p * (k + 0.5), 3)} 0}} -force_to_die_boundary' for k, n in enumerate(ns)))")
cat > $G/io_pins.tcl << TCL
# clk at the center of the bottom edge (near the midpoint of the two tile clk pins); all other signal pins on the left edge (cluster-head side)
place_pin -pin_name clk -layer M5 -location {$CLKX 0} -force_to_die_boundary
# v2: DRAM read-request ports (cl_mr_*) on the bottom edge facing the FIFO (x $FIFO_X0 ~ $FIFO_X1)
$(printf "$MRPINS")
set ns {}
foreach t [[ord::get_db_block] getBTerms] { set n [\$t getName]; if {\$n ne "clk" && ![string match "cl_mr_*" \$n] && [\$t getSigType] ne "POWER" && [\$t getSigType] ne "GROUND"} { lappend ns \$n } }
set_io_pin_constraint -pin_names \$ns -region left:*
puts "IOPINS left edge [llength \$ns], clk on the bottom edge x = $CLKX, 35 cl_mr_* on the bottom edge x $FIFO_X0 ~ $FIFO_X1"
TCL
cat > $G/config.mk << CFG
# 2-tile: cluster head + 2 tile macros (abstracts). Multi-corner SS + FF.
export DESIGN_NAME     = npu_array
export DESIGN_NICKNAME = $NICK
export PLATFORM        = asap7
export VERILOG_FILES   = /gds/npu_clu.v /gds/pipe_reg.v
export SDC_FILE        = /gds/constraint.sdc
export ADDITIONAL_LEFS = /gds/macro/npu_tile.lef
export ADDITIONAL_LIBS = /gds/macro/npu_tile_ss.lib
export CORNER  = WC
export CORNERS = wc bc
export WC_LIB_FILES = \$(WC_NLDM_LIB_FILES) /gds/macro/npu_tile_ss.lib
export BC_LIB_FILES = \$(BC_NLDM_LIB_FILES) /gds/macro/npu_tile_ff.lib
export DIE_AREA  = 0 0 $W $H
export CORE_AREA = 2 2 $(python3 -c "print(round($W-2,3), round($H-2,3))")
export MACRO_PLACEMENT_TCL = /gds/macro_place.tcl
export IO_CONSTRAINTS = /gds/io_pins.tcl
export PDN_TCL = /gds/pdn_pair.tcl
export PAIR_TDLY = $PAIR_TDLY
export NTILE = $NBT
export PAIR_FDLY = $PAIR_FDLY
export PRE_GLOBAL_PLACE_TCL = /gds/fifoplace.tcl
export FIFO_X0 = $FIFO_X0
export FIFO_X1 = $FIFO_X1
export FIFO_Y0 = $FIFO_Y0
export PRE_DETAIL_ROUTE_TCL = /gds/supply.tcl
export MAX_ROUTING_LAYER = M9
export PLACE_DENSITY   = 0.50
export TNS_END_PERCENT = 100
export HOLD_SLACK_MARGIN = $HM
export SETUP_SLACK_MARGIN = $SSM
export SLEW_MARGIN = $SLM
export CAP_MARGIN = $SLM
export ROUTING_LAYER_ADJUSTMENT = 0.25
export GDS_ALLOW_EMPTY = npu_tile
export LEC_CHECK = 0
export SKIP_GATE_CLONING = 1
export CTS_ARGS = -sink_clustering_enable -repair_clock_nets -obstruction_aware -clk_nets {clk_H clk_F}
export GLOBAL_ROUTE_ARGS = -congestion_iterations 5 -congestion_report_iter_step 5 -verbose -allow_congestion
$( [ "$DRY" = 2 ] && printf "export SKIP_CTS_REPAIR_TIMING = 1\n" )
CFG
cat > $G/pdn_pair.tcl << 'PDN'
# 2-tile power grid: top-level M1 / M2 along rows, M5 / M6 / M7 / M8 stripes (as in the tile), vertical M9 stripes at the same x as the tile M9 power pins.
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDD$} -power
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDDPE$}
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDDCE$}
add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {^VSS$} -ground
add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {^VSSE$}
global_connect
set_voltage_domain -name {CORE} -power {VDD} -ground {VSS}
# M9 offset: pdngen's offset is from the (snapped) left edge of the core area to the center of the first stripe (VSS) -- measured in pdiag2: offset 4.752 -> VSS center = core 2.052 + 4.752, VDD right of VSS by width + spacing.
#   So it is computed from the center of the tile's VSS M9 pin (pair2 used the left edge of VDD and was off by 0.336 = 0.576 - 0.24 overall; none of the 504 pin ends connected). Misalignment is still caught by pdn_stitch's "misaligned" count and gate 2.
set blk [ord::get_db_block]; set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
set core [$blk getCoreArea]; set P9P P9PV; set xv ""
foreach i [$blk getInsts] {
  if {[[$i getMaster] getName] ne "npu_tile"} continue
  lassign [$i getLocation] lx ly
  foreach mp [[[$i getMaster] findMTerm VSS] getMPins] { foreach g [$mp getGeometry] {
    if {[[$g getTechLayer] getName] ne "M9"} continue
    set x [expr {$lx + ([$g xMin] + [$g xMax]) / 2.0}]; if {$xv eq "" || $x < $xv} { set xv $x } } }
  break
}
if {$xv eq ""} { set OFF9 10.8; puts "PDNPAIR the tile has no M9 power pins, M9 offset uses the default 10.8" } else {
  set OFF9 [format %.3f [expr {fmod(($xv - [$core xMin]) / $u, $P9P)}]]; puts "PDNPAIR leftmost tile VSS M9 pin center x = [expr {$xv / $u}] um, core left [expr {[$core xMin] / $u}] -> top-level M9 offset [format %.3f $OFF9] um (expected 4.416)" }
define_pdn_grid -name {top} -voltage_domains {CORE} -pins {M9}
add_pdn_stripe -grid {top} -layer {M1} -width {0.018} -pitch {0.54} -offset {0} -followpins
add_pdn_stripe -grid {top} -layer {M2} -width {0.018} -pitch {0.54} -offset {0} -followpins
add_pdn_stripe -grid {top} -layer {M5} -width {0.12} -spacing {0.072} -pitch {10.8} -offset {0.300}
add_pdn_stripe -grid {top} -layer {M6} -width {0.288} -spacing {0.096} -pitch {10.8} -offset {0.513}
add_pdn_stripe -grid {top} -layer {M7} -width {0.288} -spacing {0.096} -pitch {21.6} -offset {1.0}
add_pdn_stripe -grid {top} -layer {M8} -width {0.48} -spacing {0.096} -pitch {21.6} -offset {2.0}
add_pdn_stripe -grid {top} -layer {M9} -width {P9WV} -spacing {0.096} -pitch $P9P -offset $OFF9 -extend_to_boundary
add_pdn_connect -grid {top} -layers {M1 M2}
add_pdn_connect -grid {top} -layers {M2 M5}
add_pdn_connect -grid {top} -layers {M5 M6}
add_pdn_connect -grid {top} -layers {M6 M7}
add_pdn_connect -grid {top} -layers {M7 M8}
add_pdn_connect -grid {top} -layers {M8 M9}
PDN
sed -i "s/P9PV/$P9P/; s/{P9WV}/{$P9W}/" $G/pdn_pair.tcl
cat > $G/constraint.sdc << SDC
# 2-tile: period $PER ps. I/O referenced to vclk; vclk latency = clock latency of the cluster-head registers HLAT ($HLAT ps).
current_design npu_array
create_clock -name clk -period $PER [get_ports clk]
create_clock -name vclk -period $PER
set_clock_latency $HLAT [get_clocks vclk]
set_input_delay  -max $EXTMAX -clock vclk [all_inputs -no_clocks]
set_input_delay  -min 0 -clock vclk [all_inputs -no_clocks]
set_output_delay -max $EXTMAX -clock vclk [all_outputs]
set_output_delay -min 0 -clock vclk [all_outputs]
# pair6: I/O hold set as false path (same as tile signoff). The vclk latency is a fixed number ($HLAT, not corner-dependent); once the FIFO clock is advanced, FF hold at the cl_mr_* output ports
#   computes to about -430, and the repair tool would insert a string of hold buffers at the output ports, breaking SS setup (the same over-repair as pair5's mr_*). Real I/O timing is decided at the full chip.
set_false_path -hold -from [all_inputs -no_clocks]
set_false_path -hold -to [all_outputs]
SDC
cp $G/constraint.sdc $G/constraint_sta.sdc
# clu1 (12-06): the SDC used for P&R also sets I/O setup as false path (hold already was). The cluster clock tree spans 15 mm; cluster-head register clock latency SS about 5850 / FF about 3630 ps
#   (measclu 35943198); the two corners differ by 2.2 ns > one period, and vclk can have only one latency -> SS at the output ports and FF at the input ports cannot both be met; with HLAT 1400
#   the output ports were at -3870, CTS repair ran 2900 useless iterations (2 h 23 min), and 5_1 repair was killed at 210 GB. Cluster I/O budgets are set at the full chip from the real clock relation between cluster heads;
#   signoff (constraint_sta.sdc) still reports I/O, using the measured cluster-head latency per corner (HLATS / HLATF), reported only, not counted.
printf '# I/O not repaired by ORFS (setup + hold; cluster I/O is decided at the full chip and reported separately at signoff)\nset_false_path -from [all_inputs -no_clocks]\nset_false_path -to [all_outputs]\n' >> $G/constraint.sdc

echo "== gate 0: does Yosys recognize the tile macro from its .lib, exactly $NBT of them; are the ORFS libraries of both corners = standard cells + the tile's .lib of that corner?"
printf 'read_liberty -lib /gds/macro/npu_tile_ss.lib\nread_verilog /gds/pipe_reg.v\nread_verilog /gds/npu_clu.v\nhierarchy -check -top npu_array\nstat\n' > $G/chk.ys
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && yosys -q -s /gds/chk.ys -l /gds/chk.txt" > /dev/null 2>&1
# Yosys 0.68's stat no longer prints "Number of cells"; it prints "  <count>   <cell name>" directly
NT=$(awk '$2=="npu_tile" && $1 ~ /^[0-9]+$/ {print $1; exit}' $G/chk.txt)
if grep -qiE "^ERROR|error:" $G/chk.txt || [ "${NT:-0}" != $NBT ]; then echo "   Yosys failed (npu_tile ${NT:-0}):"; grep -iE "error" $G/chk.txt | head -5 | sed 's/^/      /'; exit 1; fi
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK print-WC_LIB_FILES print-BC_LIB_FILES print-CORNERS" > $G/libs.txt 2>&1
WCL=$(grep -aE "^WC_LIB_FILES" $G/libs.txt | sed -E 's/^WC_LIB_FILES *[:=]+ *//'); BCL=$(grep -aE "^BC_LIB_FILES" $G/libs.txt | sed -E 's/^BC_LIB_FILES *[:=]+ *//')
echo "$WCL" | grep -q "npu_tile_ss.lib" && echo "$WCL" | grep -q "_SS_" && ! echo "$WCL" | grep -qE "_(FF|TT)_" || { echo "   SS corner libraries wrong: $WCL <<<"; exit 1; }
echo "$BCL" | grep -q "npu_tile_ff.lib" && echo "$BCL" | grep -q "_FF_" && ! echo "$BCL" | grep -qE "_(SS|TT)_" || { echo "   FF corner libraries wrong: $BCL <<<"; exit 1; }
echo "   passed (npu_tile $NBT; SS $(echo $WCL | wc -w) libraries, FF $(echo $BCL | wc -w) libraries)"

echo "== gate 0c: do the ORFS hooks exist (before CTS / after power grid / before global routing)?"
FS=/OpenROAD-flow-scripts/flow/scripts
apptainer exec --cleanenv $SIF bash -c "grep -nE 'source_step_tcl' $FS/cts.tcl $FS/pdn.tcl $FS/global_route.tcl $FS/floorplan.tcl 2>/dev/null" > $G/hooks.txt 2>&1
sed 's/^/   | /' $G/hooks.txt | head -12
ok=1
grep -qE "cts.tcl.*source_step_tcl +PRE +CTS" $G/hooks.txt || { echo "   cts.tcl has no PRE CTS hook <<<"; ok=0; }
PDNHOOK=$(grep -E "pdn.tcl.*source_step_tcl +POST" $G/hooks.txt | grep -oE "POST +[A-Z_]+" | awk '{print $2}' | head -1)
[ -n "$PDNHOOK" ] || { echo "   pdn.tcl has no POST hook (needed to connect the tile M9 pins) <<<"; ok=0; }
GRS=$(grep -E "global_route.tcl.*source_step_tcl +PRE" $G/hooks.txt | grep -oE "PRE +[A-Z_]+" | awk '{print $2}' | head -1)
# pair5: cloning of the clock trunk is prevented with SKIP_GATE_CLONING (not dont_touch, see pairtrunk.tcl). First confirm this ORFS version accepts the variable and repair_timing accepts -skip_gate_cloning
apptainer exec --cleanenv $SIF bash -c "grep -rn 'SKIP_GATE_CLONING' $FS/*.tcl" > $G/gclone.txt 2>&1
sed 's/^/   | /' $G/gclone.txt | head -4
grep -q "skip_gate_cloning" $G/gclone.txt || { echo "   this ORFS does not accept SKIP_GATE_CLONING (the clock trunk may be cloned again) <<<"; ok=0; }
printf 'help repair_timing\n' > $G/rthelp.tcl
apptainer exec --cleanenv -B $G:/gds $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && openroad -no_splash -exit /gds/rthelp.tcl" > $G/rthelp.txt 2>&1
grep -q -- "-skip_gate_cloning" $G/rthelp.txt || { echo "   repair_timing does not accept -skip_gate_cloning <<<"; ok=0; }
[ $ok = 1 ] || exit 1
printf '# 2-tile: wire RC uses the tile calibrated values\nsource /gds/rccal.tcl\n' > $G/sigrc.tcl
printf 'if {[catch {set_dont_use [get_lib_cells {*/BUFx2_ASAP7_75t_R */BUFx3_ASAP7_75t_R */HB1xp67_ASAP7_75t_R */HB2xp67_ASAP7_75t_R */HB3xp67_ASAP7_75t_R */HB4xp67_ASAP7_75t_R}]} e]} { puts "DUSEERR $e" }\n' >> $G/sigrc.tcl
printf 'source /gds/sigrc.tcl\nsource /gds/clutrunk.tcl\n' > $G/clkrc.tcl
{ echo "export PRE_CTS_TCL = /gds/clkrc.tcl"; echo "export POST_${PDNHOOK}_TCL = /gds/pdn_stitch.tcl"; echo "export PRE_RESIZE_TCL = /gds/sigrc.tcl"; echo "export PRE_DETAIL_PLACE_TCL = /gds/sigrc.tcl"
  [ -n "$GRS" ] && echo "export PRE_${GRS}_TCL = /gds/sigrc.tcl"; } >> $G/config.mk
echo "   passed (before CTS: pairtrunk; after power grid POST_${PDNHOOK}_TCL: pdn_stitch; before global routing: ${GRS:-none}; SKIP_GATE_CLONING accepted)"

echo "== 2) ORFS synthesis  $(date +%H:%M)"
orfs synth || stop "synthesis"
NL=$(ls $S/1_synth.v $S/1_2_yosys.v 2>/dev/null | head -1)
python3 $D/hier_ff.py $NL npu_array > $G/ff_count.txt; FF=$(awk '/^FFTOTAL/{print $2}' $G/ff_count.txt); FF=${FF:-0}
echo "== gate 1: flip-flops after synthesis $FF (cluster head + top level; about 3,700 estimated from RTL widths; range $FFLO ~ $FFHI)"
sed 's/^/   /' $G/ff_count.txt | head -5
[ "$FF" -ge $FFLO ] && [ "$FF" -le $FFHI ] || stop "gate 1"
echo "   passed"

echo "== 3) floorplan (macro placement + power grid + tile M9 pin connection)  $(date +%H:%M)"
orfs floorplan || stop "floorplan"
grep -h "^MACROPLACE\|^IOPINS\|^PDNPAIR\|^STITCH" $LG/2_*.log 2>/dev/null | sed 's/^/   /'
cat > $G/pdnchk.tcl << 'TCL'
read_db [lindex [lsort [glob /gds/orfs/results/asap7/npu_clu/base/2_*floorplan*.odb]] end]
set blk [ord::get_db_block]
foreach n {VDD VSS} {
  set net [$blk findNet $n]; set L {}; set V 0
  foreach sw [$net getSWires] { foreach w [$sw getWires] { if {[$w isVia]} { incr V; continue }; lappend L [[$w getTechLayer] getName] } }
  set c {}; foreach l [lsort -unique $L] { lappend c "$l x[llength [lsearch -all $L $l]]" }
  puts "PDN $n power stripes: [join $c {, }]  vias $V"
  # -floorplanning: at floorplan the standard cells are not placed yet; without it every unplaced cell counts as "not connected" (PSM-0069); only fixed things are checked (the two tiles + power grid)
  #   If this OpenROAD version does not accept these two options (reports unknown / invalid or similar), fall back to the check without options and flag it, not treating it as a power-grid problem
  set r [catch {check_power_grid -net $n -floorplanning -error_file /gds/pgerr_fp_$n.rpt} e]
  if {$r && [regexp -nocase {floorplanning|error_file|unknown|invalid|usage} $e]} { puts "PGCHECK_NOTE $n options not accepted ($e), falling back to no options"; set r [catch {check_power_grid -net $n} e] }
  if {$r} { puts "PGCHECK_FAIL $n $e" } else { puts "PGCHECK_OK $n" }
}
foreach i [$blk getInsts] { if {[[$i getMaster] getName] eq "npu_tile"} { set b [$i getBBox]; puts "TILEPOS [$i getName] [expr {[$b xMin] / 1000.0}] [expr {[$b yMin] / 1000.0}] [$i getPlacementStatus] [$i getOrient]" } }
TCL
ortcl /gds/pdnchk.tcl $G/pdnchk.txt
grep -aE "^(PDN|PGCHECK|TILEPOS)|PDN-0|ERROR" $G/pdnchk.txt | head -20 | sed 's/^/   /'
echo "== gate 2: are the $NBT tiles placed at X0 + k x $PITCH (X0 $X0, y $Y0) and fixed, all adjacent pitches $PITCH; VDD / VSS connected; both ends of every tile M9 pin connected to top-level M9 stripes?"
ok=1
# place_macro snaps positions to its own grid (2-tile: 79.974 -> 80.016, 39.96 -> 39.936, difference < 0.1 um); what matters is that the adjacent pitch = PITCH (M9 grid alignment)
python3 - $G/pdnchk.txt $X0 $Y0 $PITCH $NBT << 'PY' || ok=0
import sys, re
t = open(sys.argv[1], errors="replace").read(); x0, y0, p, n = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
pos = {}
for m in re.finditer(r"^TILEPOS (\S+) (\S+) (\S+) (\S+)", t, re.M):
    k = re.search(r"BK\\?\[(\d+)\\?\]", m.group(1)); pos[int(k.group(1))] = (float(m.group(2)), float(m.group(3)), m.group(4))
bad = 0
if sorted(pos) != list(range(n)): print(f"   tile block numbers {sorted(pos)}, should be 0 ~ {n - 1} <<<"); sys.exit(1)
for k in range(n):
    x, y, st = pos[k]
    if (x - (x0 + k * p)) ** 2 > 0.01 or (y - y0) ** 2 > 0.01 or st not in ("FIRM", "LOCKED", "COVER"): print(f"   tile{k} at ({x}, {y}) {st}, should be near ({x0 + k * p:.3f}, {y0}) and fixed <<<"); bad += 1
d = [round(pos[k + 1][0] - pos[k][0], 3) for k in range(n - 1)]
if any(abs(v - p) > 1e-3 for v in d): print(f"   adjacent pitches {sorted(set(d))}, should all be {p} (the M9 grid would be misaligned) <<<"); bad += 1
else: print(f"   {n} tiles placed, all adjacent pitches {p} um")
sys.exit(1 if bad else 0)
PY
for n in VDD VSS; do [ -s $G/pgerr_fp_$n.rpt ] && { echo "   $n power-grid error file (first 8 lines, full text $G/pgerr_fp_$n.rpt):"; head -n 8 $G/pgerr_fp_$n.rpt | cut -c1-200 | sed 's/^/     /'; }; done
for n in VDD VSS; do grep -aq "^PGCHECK_OK $n" $G/pdnchk.txt || { if [ "$PDNCHK" = 0 ]; then echo "   $n connectivity check failed (PDNCHK=0: tile power of the old abstract cannot connect anyway; recorded, not stopping)"; else echo "   $n connectivity check failed <<<"; ok=0; fi; }; done
SS_=$(grep -h "^STITCHSUM" $LG/2_*.log 2>/dev/null | tail -1)
if [ "$PDNCHK" != 0 ]; then
  read sok spat smiss smis <<< "$(echo "$SS_" | grep -oE "[0-9]+" | tr '\n' ' ')"
  EXP=$((NBT * 2 * 2 * NM9))   # NBT tiles x 2 nets x 2 ends x NM9 M9 RECTs per net (2-tile measured 504 = 2 x 4 x 63)
  echo "   tile M9 pin connection: already connected ${sok:-?}, patched ${spat:-?}, not found ${smiss:-?}, misaligned ${smis:-?} (expected connected + patched = about $EXP)"
  [ "${smiss:-1}" = 0 ] && [ $(( ${sok:-0} + ${spat:-0} )) -gt 0 ] || { echo "   some tile M9 pins are not connected <<<"; ok=0; }
else echo "   PDNCHK=0: tile M9 pins not checked ($SS_)"; fi
[ $ok = 1 ] || { echo "   failed -- stopping here (details: $G/pdnchk.txt, $LG/2_*.log)"; exit 1; }
echo "   passed"
if [ "$DRY" = 1 ]; then echo "== DRY=1: dry test done (synthesis / macro placement / power grid), not continuing.  $(date)"; exit 0; fi

fi
if [ -z "$RESUME" ] || [ "$RESUME" = place ]; then
for v in $ORFSVARS; do k=${v%%=*}
  apptainer exec --cleanenv $SIF bash -c "grep -rlq '$k' /OpenROAD-flow-scripts/flow/scripts /OpenROAD-flow-scripts/flow/Makefile /OpenROAD-flow-scripts/flow/scripts/variables.yaml 2>/dev/null" \
    && echo "   ORFS variable $v (the ORFS in the container accepts $k)" || { echo "   the ORFS in the container does not accept $k (override has no effect) <<<"; exit 1; }
done
echo "== 4) placement  $(date +%H:%M)"
orfs place || stop "placement"
grep -ah "^global_placement\|log_cmd global_placement\|routability_driven\|timing_driven" $LG/3_3_place_gp.log 2>/dev/null | head -3 | cut -c1-200 | sed 's/^/   3_3 command: /'
memrep
echo "== gate 3: is the read-request FIFO fixed below tile0?"
grep -h "^FIFOPLACE" $LG/3_*.log 2>/dev/null | tail -1 | sed 's/^/   /'
read fk ft <<< "$(grep -h "^FIFOPLACE" $LG/3_*.log 2>/dev/null | tail -1 | sed -E 's/.*fixed ([0-9]+) \/ ([0-9]+).*/\1 \2/')"
[ -n "$fk" ] && [ "$fk" = "$ft" ] && [ "$fk" -ge 500 ] || stop "gate 3 (FIFO fixed ${fk:-?} / ${ft:-?}, should be all and >= 500)"
echo "   passed"
fi
if [ "$RESUME" != route ] && [ "$RESUME" != grt ]; then
echo "== 5) clock tree  $(date +%H:%M)"
orfs cts || stop "clock tree"
grep -h "^PAIRTRUNK\|CTS-0037\|RSZ-0046\|RSZ-0032\|RSZ-0060" $LG/4_1_cts.log | sed 's/^/   /'
# pair6: the FIFO clock branch clk_F must be built and carry at least 500 clock pins (fq 528 + fcnt / fwp / frp)
NFC=$(grep -h "^PAIRTRUNK" $LG/4_1_cts.log | tail -1 | grep -oE "FIFO [0-9]+ clock pins" | grep -oE "[0-9]+")
[ "${NFC:-0}" -ge 500 ] && echo "   FIFO clock branch: $NFC clock pins" || stop "FIFO clock branch (clk_F carries ${NFC:-0} clock pins, should be >= 500)"
# pair7: ctrunk_H / ctrunk_F must be legalized and then fixed (against TritonCTS clock-gate cloning)
grep -h "^PAIRTRUNK" $LG/4_1_cts.log | tail -1 | grep -q "fixed (FIRM, against CTS clock-gate cloning) 2 buffers" && ! grep -h "^PAIRTRUNK" $LG/4_1_cts.log | tail -1 | grep -q "legalization failed" \
  && echo "   trunk drivers ctrunk_H / ctrunk_F: legalized and fixed" || stop "fixing trunk drivers (PAIRTRUNK lacks 'fixed ... 2 buffers' or legalization failed)"
cat > $G/ckdiag.tcl << 'TCL'
source /gds/rccal.tcl
estimate_parasitics -placement
set_propagated_clock [get_clocks clk]
proc wsc {dly c args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return $m
}
set T {}; foreach i [[ord::get_db_block] getInsts] { if {[[$i getMaster] getName] eq "npu_tile"} { lappend T [$i getName] } }
set T2 {}; foreach n $T { regexp {BK\\?\[(\d+)\\?\]} $n -> k; lappend T2 [list $k $n] }
set T {}; foreach t [lsort -integer -index 0 $T2] { lappend T [lindex $t 1] }   ;# numeric sort by block number (BK[10] must not come before BK[2])
set TC {}; foreach n $T { lappend TC [get_cells $n] }; set t0 [lindex $TC 0]; set NTL [llength $TC]
set H {}; foreach c [all_registers -cells] { if {[get_property $c ref_name] ne "npu_tile"} { lappend H $c } }
# pair6: FIFO registers (fq / fcnt / fwp / frp, on clk_F) form their own group; Hh = other cluster-head registers
set F {}; set Hh {}; foreach c $H { set fn [get_full_name $c]; if {[regexp {\.(fq|fcnt|fwp|frp)\[} $fn] || [regexp {\.k_cr\$} $fn]} { lappend F $c } else { lappend Hh $c } }
# clock arrival: clk pins of the two tiles, cluster-head registers (SS / FF)
foreach c {wc bc} {
  for {set k 0} {$k < $NTL} {incr k} { puts "==ARR $c tile$k=="; catch {report_checks -path_delay min -corner $c -from [lindex $TC $k] -format full_clock_expanded -digits 1} }
}
puts "==LAT=="; catch {report_clock_latency -digits 1}
foreach c {wc bc} {
  puts "GRP $c int [wsc max $c -from [get_clocks clk] -to [get_clocks clk]] [wsc min $c -from [get_clocks clk] -to [get_clocks clk]]"
  # 15 adjacent tile pairs: worst of dn (k -> k+1) / up (k+1 -> k) each, recording which pair
  foreach d {dn up} { set ws none; set wh none; set ks ""; set kh ""
    for {set k 0} {$k < $NTL - 1} {incr k} {
      set a [lindex $TC $k]; set b [lindex $TC [expr {$k + 1}]]; if {$d eq "up"} { set x $a; set a $b; set b $x }
      set s [wsc max $c -from $a -to $b]; set h [wsc min $c -from $a -to $b]
      if {$s ne "none" && ($ws eq "none" || $s < $ws)} { set ws $s; set ks $k }
      if {$h ne "none" && ($wh eq "none" || $h < $wh)} { set wh $h; set kh $k }
    }
    puts "GRP $c $d $ws $wh"; puts "GRPK $c $d $ks $kh" }
  puts "GRP $c h2t [wsc max $c -from $H -to $t0] [wsc min $c -from $H -to $t0]"
  puts "GRP $c t2h [wsc max $c -from $t0 -to $H] [wsc min $c -from $t0 -to $H]"
  puts "GRP $c t2f [wsc max $c -from $t0 -to $F] [wsc min $c -from $t0 -to $F]"
  puts "GRP $c h2f [wsc max $c -from $Hh -to $F] [wsc min $c -from $Hh -to $F]"
  puts "GRP $c f2h [wsc max $c -from $F -to $Hh] [wsc min $c -from $F -to $Hh]"
  puts "GRP $c f2t [wsc max $c -from $F -to $t0] [wsc min $c -from $F -to $t0]"
}
if {[catch {puts "SLEW [sta::max_slew_violation_count] [sta::max_capacitance_violation_count]"}]} { puts "SLEW none none" }
set nc 0; foreach i [[ord::get_db_block] getInsts] { if {[regexp {^clone.*ctrunk} [$i getName]]} { incr nc } }; puts "CLONETRUNK $nc"
puts "==WORST=="
foreach c {wc bc} { catch {report_checks -path_delay [expr {$c eq "wc" ? "max" : "min"}] -corner $c -from [get_clocks clk] -to [get_clocks clk] -format full_clock_expanded -digits 1} }
puts "==END=="
TCL
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/ckdiag.tcl; exit' | $MK open_cts" > $G/ckdiag.txt 2>&1
echo "== gate 4: after CTS (estimated parasitics): tile1 later than tile0 by $SKLO ~ $SKHI ps; internal / per-group SS setup and FF hold >= $GATE ps?"
python3 - $G/ckdiag.txt $GATE $SKLO $SKHI $PAIR_TDLY << 'PY' || { echo "   failed -- worst paths:"; awk '/^==WORST==/{p=1} /^==END==/{p=0} p' $G/ckdiag.txt | grep -aE "^Startpoint|^Endpoint|slack \(" | sed 's/^/     /'; echo "   stopping here (details: $G/ckdiag.txt) <<<"; exit 1; }
import sys, re
t = open(sys.argv[1], errors="replace").read(); g, lo, hi, td = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
def arrs(t):
    out = {}
    for sec in re.split(r"^==ARR ", t, flags=re.M)[1:]:
        hd = sec.split("==", 1)[0].split(); c, k = hd[0], hd[1]
        body = sec.split("data arrival time", 1)[0]
        m = re.findall(r"([-\d.]+)\s+[\^v]\s+\S*u_t/clk\b", body)
        if m: out[(c, k)] = float(m[0])
    return out
num = lambda x: None if x in (None, "none") else float(x)
arr = arrs(t)
grp = {(c, k): (num(a), num(b)) for c, k, a, b in re.findall(r"^GRP (\w+) (\w+) (\S+) (\S+)$", t, re.M)}
bad = 0
for c in ("wc", "bc"):
    ks = sorted(int(k[4:]) for (cc, k) in arr if cc == c)
    if not ks or ks != list(range(len(ks))) or len(ks) < 2: print(f"   {c}: tile clk arrivals not fully read ({ks}) <<<"); bad += 1; continue
    a = [arr[(c, f"tile{k}")] for k in ks]; sk = [a[k + 1] - a[k] for k in range(len(a) - 1)]
    kmin, kmax = min(range(len(sk)), key=lambda i: sk[i]), max(range(len(sk)), key=lambda i: sk[i])
    f = "" if lo <= sk[kmin] and sk[kmax] <= hi else "  <<<"; bad += bool(f)
    print(f"   {c}: tile clk arrival {min(a):.0f} ~ {max(a):.0f} ps (diff {max(a) - min(a):.0f}); adjacent skew (later - earlier) {sk[kmin]:+.0f} (tile{kmin}->{kmin + 1}) ~ {sk[kmax]:+.0f} (tile{kmax}->{kmax + 1}) ps (need {lo:.0f} ~ {hi:.0f}){f}")
name = {"int": "internal (all)", "dn": "tile k -> k+1 (dn)", "up": "tile k+1 -> k (up)", "h2t": "cluster head -> tile0", "t2h": "tile0 -> cluster head", "t2f": "tile0 -> FIFO", "h2f": "cluster head -> FIFO", "f2h": "FIFO -> cluster head", "f2t": "FIFO(k_cr) -> tile0"}
for k in ("int", "dn", "up", "h2t", "t2h", "t2f", "h2f", "f2h", "f2t"):
    s = grp.get(("wc", k), (None, None))[0]; h = grp.get(("bc", k), (None, None))[1]
    f = "" if s is not None and h is not None and s >= g and h >= g else "  <<<"; bad += bool(f)
    fs = lambda x: "none" if x is None else f"{x:8.1f}"
    print(f"   {name[k]:18s} SS setup {fs(s)}  FF hold {fs(h)}{f}")
s_h2t, s_t2h = grp.get(("wc", "h2t"), (None,))[0], grp.get(("wc", "t2h"), (None,))[0]
if s_h2t is not None and s_t2h is not None:
    d = (s_t2h - s_h2t) / 2   # delaying the cluster-head clock by x: cluster head -> tile0 setup -x, tile0 -> cluster head setup +x; d > 0 means advance (before pair5 the direction here was written backwards)
    print(f"   (reference) balancing cluster head <-> tile0 setup: the cluster-head clock should be {'advanced' if d > 0 else 'delayed'} by {abs(d):.0f} ps (SS) = PAIR_TDLY {'minus' if d > 0 else 'plus'} about {abs(d) / 31.7:.0f} BUFx4 stages (measured 31.7 ps / stage at SS; now {td} stages)")
m = re.search(r"^SLEW (\S+) (\S+)$", t, re.M); print(f"   transition / capacitance violations (estimated): {m.group(1) if m else '?'} / {m.group(2) if m else '?'}")
m = re.search(r"^CLONETRUNK (\d+)$", t, re.M); nc = int(m.group(1)) if m else -1
# pair7: back to "stop if there are clones". pair6b relaxed it to "stop only if estimated transition violations > 100" (the estimate showed only 2), and after routing there were 1,526 transition violations --
#   post-CTS estimates cannot reveal the clone problem (same in pair1), so the estimate cannot be used to let it pass.
msl = re.search(r"^SLEW (\d+) (\d+)$", t, re.M); nsl = int(msl.group(1)) + int(msl.group(2)) if msl else -1
f = "" if nc == 0 else "  <<<"; bad += bool(f)
print(f"   clock-trunk clones (clone_*ctrunk*): {nc if nc >= 0 else 'not read'} (should be 0; estimated transition + capacitance violations {nsl}, for reference only){f}")
sys.exit(1 if bad else 0)
PY
echo "   passed"
if [ "$DRY" = 2 ]; then echo "== DRY=2: dry test done (up to the clock tree), no routing.  $(date)"; exit 0; fi
fi
WCL=$(grep -aE "^WC_LIB_FILES" $G/libs.txt | sed -E 's/^WC_LIB_FILES *[:=]+ *//'); BCL=$(grep -aE "^BC_LIB_FILES" $G/libs.txt | sed -E 's/^BC_LIB_FILES *[:=]+ *//')

echo "== 6) routing -> reports  $(date +%H:%M)"
orfs finish; rc=$?
[ "$RESUME" = grt ] && grep -q "do-5_1_grt\|global_route.tcl" $G/2_orfs.txt && echo "   [note] RESUME=grt but ORFS ran global routing again (ECO result overwritten); result invalid <<<"
grep -ah "^global_route" $LG/5_1_grt.log 2>/dev/null | head -1 | cut -c1-220 | sed 's/^/   5_1 command: /'
grep -aq "GRT-0101" $LG/5_1_grt.log 2>/dev/null && echo "   global routing went into extra iterations again (GRTA had no effect) <<<"
awk '/GRT-0096/{p=1} p&&/^Total/{print "   global-route overflow (Max H / Max V / Total): " $(NF-4), $(NF-3), $(NF-2), $(NF-1), $NF; exit}' $LG/5_1_grt.log 2>/dev/null
grep -h "RSZ-0046\|RSZ-0032" $LG/5_1_grt.log 2>/dev/null | sed 's/^/   hold repair after global route: /'
grep -h "Number of violations" $LG/5_2_route.log 2>/dev/null | tail -1 | sed 's/^/   last detailed-route iteration: /'
grep -h "^SUPPLY" $LG/5_2_route.log 2>/dev/null | tail -1 | sed 's/^/   /'
NSUP=$(grep -h "^SUPPLY" $LG/5_2_route.log 2>/dev/null | tail -1 | grep -oE "after [0-9]+" | grep -oE "[0-9]+")
[ "${NSUP:-x}" = 0 ] || { echo "   power pins not connected to a power net: ${NSUP:-not read} (should be 0) <<<"; }
# full post-route power-grid check (without -floorplanning: every standard cell must be connected); run whether make succeeded or not, to get the diagnosis in one go
ODBF=$(ls $S/6_final.odb $S/5_*route*.odb 2>/dev/null | head -1)
if [ -n "$ODBF" ]; then
  cat > $G/pgfull.tcl << TCL
read_db /gds/orfs/results/asap7/npu_clu/base/$(basename $ODBF)
foreach n {VDD VSS} { if {[catch {check_power_grid -net \$n -error_file /gds/pgerr_full_\$n.rpt} e]} { puts "PGFULL_FAIL \$n \$e" } else { puts "PGFULL_OK \$n" } }
TCL
  ortcl /gds/pgfull.tcl $G/pgfull.txt
  echo "   full post-route power-grid check ($(basename $ODBF)): $(grep -aE "^PGFULL" $G/pgfull.txt | tr '\n' ' ')"
  for n in VDD VSS; do [ -s $G/pgerr_full_$n.rpt ] && { echo "   first 8 lines of the $n error file (full text $G/pgerr_full_$n.rpt):"; head -n 8 $G/pgerr_full_$n.rpt | cut -c1-200 | sed 's/^/     /'; }; done
  grep -aq "^PGFULL_OK VDD" $G/pgfull.txt && grep -aq "^PGFULL_OK VSS" $G/pgfull.txt || echo "   post-route power grid not fully connected <<<"
fi
grep -ah "PSM-0" $LG/6_*.log 2>/dev/null | sort | uniq -c | head -5 | sed 's/^/   6_report power analysis: /'
memrep
[ $rc -eq 0 ] || stop "routing / reports"
NDRC=0; [ -s $R/5_route_drc.rpt ] && NDRC=$(grep -c "violation type" $R/5_route_drc.rpt)
echo "   DRC: $NDRC"
[ "$NDRC" = 0 ] || { echo "   DRC locations (first 8, to see whether they are at tile4's right edge x~4793):"; grep -a "bbox" $R/5_route_drc.rpt | head -8 | sed 's/^/     /'; }
grep -h "ANT-000[12]" $LG/5_*.log $LG/6_*.log 2>/dev/null | tail -2 | sed 's/^/   antenna: /'

echo "== 7) signoff STA (post-route SPEF; setup and hold checked at both SS / FF)  $(date +%H:%M)"
[ -s $S/6_final.spef ] || echo "   no 6_final.spef, using estimated parasitics <<<"
for C in wc bc; do
  L=$WCL; [ $C = bc ] && L=$BCL
  { for l in $L; do echo "read_liberty $l"; done
    echo "read_db /gds/orfs/results/asap7/npu_clu/base/6_final.odb"; echo "read_sdc /gds/constraint_sta.sdc"
    HL=$HLATS; [ $C = bc ] && HL=$HLATF; echo "set_clock_latency $HL [get_clocks vclk]; puts \"HLAT_$C $HL\""
    echo 'if {[file exists /gds/orfs/results/asap7/npu_clu/base/6_final.spef]} { read_spef /gds/orfs/results/asap7/npu_clu/base/6_final.spef; puts PARA_SPEF } else { source /gds/rccal.tcl; estimate_parasitics -placement; puts PARA_EST }'
    echo "set_propagated_clock [get_clocks clk]"
    cat << 'TCL'
proc ws {dly args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return $m
}
set T {}; foreach i [[ord::get_db_block] getInsts] { if {[[$i getMaster] getName] eq "npu_tile"} { lappend T [$i getName] } }
set T2 {}; foreach n $T { regexp {BK\\?\[(\d+)\\?\]} $n -> k; lappend T2 [list $k $n] }
set T {}; foreach t [lsort -integer -index 0 $T2] { lappend T [lindex $t 1] }   ;# numeric sort by block number (BK[10] must not come before BK[2])
set TC {}; foreach n $T { lappend TC [get_cells $n] }; set t0 [lindex $TC 0]; set NTL [llength $TC]
set H {}; foreach c [all_registers -cells] { if {[get_property $c ref_name] ne "npu_tile"} { lappend H $c } }
# pair6: FIFO registers (fq / fcnt / fwp / frp, on clk_F) form their own group; Hh = other cluster-head registers
set F {}; set Hh {}; foreach c $H { set fn [get_full_name $c]; if {[regexp {\.(fq|fcnt|fwp|frp)\[} $fn] || [regexp {\.k_cr\$} $fn]} { lappend F $c } else { lappend Hh $c } }
puts "STA int [ws max -from [get_clocks clk] -to [get_clocks clk]] [ws min -from [get_clocks clk] -to [get_clocks clk]]"
foreach d {dn up} { set wsv none; set whv none; set ks ""; set kh ""
  for {set k 0} {$k < $NTL - 1} {incr k} {
    set a [lindex $TC $k]; set b [lindex $TC [expr {$k + 1}]]; if {$d eq "up"} { set x $a; set a $b; set b $x }
    set sv [ws max -from $a -to $b]; set hv [ws min -from $a -to $b]
    if {$sv ne "none" && ($wsv eq "none" || $sv < $wsv)} { set wsv $sv; set ks $k }
    if {$hv ne "none" && ($whv eq "none" || $hv < $whv)} { set whv $hv; set kh $k }
  }
  puts "STA $d $wsv $whv"; puts "STAK $d $ks $kh" }
puts "STA h2t [ws max -from $H -to $t0] [ws min -from $H -to $t0]"
puts "STA t2h [ws max -from $t0 -to $H] [ws min -from $t0 -to $H]"
puts "STA t2f [ws max -from $t0 -to $F] [ws min -from $t0 -to $F]"
puts "STA h2f [ws max -from $Hh -to $F] [ws min -from $Hh -to $F]"
puts "STA f2h [ws max -from $F -to $Hh] [ws min -from $F -to $Hh]"
puts "STA f2t [ws max -from $F -to $t0] [ws min -from $F -to $t0]"
puts "STAIO [ws max -from [all_inputs -no_clocks]] [ws max -to [all_outputs]]"
for {set k 0} {$k < $NTL} {incr k} { puts "==ARR x tile$k=="; catch {report_checks -path_delay min -from [lindex $TC $k] -format full_clock_expanded -digits 1} }
if {[catch {puts "STASLEW [sta::max_slew_violation_count] [sta::max_capacitance_violation_count]"}]} { puts "STASLEW none none" }
puts "==WORST=="; catch {report_checks -path_delay max -from [get_clocks clk] -to [get_clocks clk] -digits 1}; catch {report_checks -path_delay min -from [get_clocks clk] -to [get_clocks clk] -digits 1}
TCL
  } > $G/sta_$C.tcl
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && export PLATFORM_DIR=/OpenROAD-flow-scripts/flow/platforms/asap7 && openroad -no_splash -exit /gds/sta_$C.tcl" > $G/sta_$C.txt 2>&1 &
done
wait
python3 - $G/sta_wc.txt $G/sta_bc.txt $PER $SKLO $SKHI ${NDRC:-x} ${NSUP:-x} << 'PY'
import sys, re
P, lo, hi = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
ndrc, nsup = sys.argv[6], sys.argv[7]
def arrs(t):
    out = {}
    for sec in re.split(r"^==ARR ", t, flags=re.M)[1:]:
        hd = sec.split("==", 1)[0].split(); c, k = hd[0], hd[1]
        body = sec.split("data arrival time", 1)[0]
        m = re.findall(r"([-\d.]+)\s+[\^v]\s+\S*u_t/clk\b", body)
        if m: out[(c, k)] = float(m[0])
    return out
def rd(f):
    t = open(f, errors="replace").read()
    return t, {k: (a, b) for k, a, b in re.findall(r"^STA (\w+) (\S+) (\S+)$", t, re.M)}, {k: v for (c, k), v in arrs(t).items()}
tw, w, aw = rd(sys.argv[1]); tb, b, ab = rd(sys.argv[2])
num = lambda x: None if x in (None, "none") else float(x)
f = lambda x: "none" if x is None else f"{x:9.1f}"
print(f"   period {P:.0f} ps ({1e6 / P:.0f} MHz); every group checks setup and hold at both SS / FF corners (taking the worse)")
print(f"   {'group':18s} {'SS setup':>9s} {'FF setup':>9s} {'SS hold':>9s} {'FF hold':>9s}")
name = {"int": "internal (all)", "dn": "tile k -> k+1 (dn)", "up": "tile k+1 -> k (up)", "h2t": "cluster head -> tile0", "t2h": "tile0 -> cluster head", "t2f": "tile0 -> FIFO", "h2f": "cluster head -> FIFO", "f2h": "FIFO -> cluster head", "f2t": "FIFO(k_cr) -> tile0"}
bad = 0
for k in ("int", "dn", "up", "h2t", "t2h", "t2f", "h2f", "f2h", "f2t"):
    ss, sh = (num(x) for x in w.get(k, (None, None))); fs_, fh = (num(x) for x in b.get(k, (None, None)))
    vals = [v for v in (ss, fs_, sh, fh) if v is not None]
    flag = "" if len(vals) == 4 and min(vals) >= 0 else "  <<<"; bad += bool(flag)
    print(f"   {name[k]:18s} {f(ss):>9s} {f(fs_):>9s} {f(sh):>9s} {f(fh):>9s}{flag}")
for c, a in (("SS", aw), ("FF", ab)):
    ks = sorted(int(k[4:]) for k in a)
    if len(ks) >= 2 and ks == list(range(len(ks))):
        v = [a[f"tile{k}"] for k in ks]; sk = [v[k + 1] - v[k] for k in range(len(v) - 1)]
        kmin, kmax = min(range(len(sk)), key=lambda i: sk[i]), max(range(len(sk)), key=lambda i: sk[i])
        flag = "" if lo <= sk[kmin] and sk[kmax] <= hi else "  <<<"; bad += bool(flag)
        print(f"   {c}: tile clk arrival {min(v):.0f} ~ {max(v):.0f} ps; adjacent skew {sk[kmin]:+.0f} (tile{kmin}->{kmin + 1}) ~ {sk[kmax]:+.0f} (tile{kmax}->{kmax + 1}) ps (need {lo:.0f} ~ {hi:.0f}){flag}")
    else: bad += 1; print(f"   {c}: tile clk arrivals not fully read ({ks}) <<<")
for c, t in (("SS", tw), ("FF", tb)):
    for d, a_, b_ in re.findall(r"^STAK (\w+) (\S*) (\S*)$", t, re.M):
        print(f"   ({c} {d} worst setup in pair tile{a_}/{int(a_) + 1 if a_ else '?'}, hold in pair tile{b_}/{int(b_) + 1 if b_ else '?'})")
for c, t in (("SS", tw), ("FF", tb)):
    m = re.search(r"^STASLEW (\S+) (\S+)$", t, re.M); a_, c_ = (m.group(1), m.group(2)) if m else ("none", "none")
    flag = "" if a_ == "0" and c_ == "0" else "  <<<"; bad += bool(flag)
    print(f"   {c} max transition violations {a_}, max capacitance violations {c_}{flag}")
s = num(w.get("int", (None,))[0])
if s is not None: print(f"   cluster internal (SS) max about {1e6 / (P - s):.0f} MHz")
m = re.search(r"^STAIO (\S+) (\S+)$", tw, re.M)
if m: print(f"   (reported only, not counted) SS setup: input port -> register {m.group(1)}, register -> output port {m.group(2)} (I/O referenced to vclk; vclk latency = measured cluster-head clock latency, different per corner; I/O not repaired during P&R)")
print("   PARA: " + ("SPEF" if "PARA_SPEF" in tw else "estimated"))
flag = "" if ndrc == "0" else "  <<<"; bad += bool(flag); print(f"   detailed-route DRC {ndrc} (should be 0){flag}")
flag = "" if nsup == "0" else "  <<<"; bad += bool(flag); print(f"   power pins not connected to a power net {nsup} (should be 0){flag}")
print("CLU " + ("OK: setup / hold all >= 0 in both corners at 700 MHz, tile skew within budget, no transition / capacitance violations, DRC 0, all power pins connected" if bad == 0 else f"{bad} items failed"))
PY
awk '/==WORST==/{p=1} p' $G/sta_wc.txt | grep -E "^Startpoint|^Endpoint|slack" | head -6 | sed 's/^/   SS worst /'
echo "end $(date)"
