#!/bin/bash
#SBATCH -J npu_chip
#SBATCH -p day
#SBATCH -c 12
#SBATCH --mem=300G
#SBATCH -t 12:00:00
#SBATCH -o logs/npu/chip_%j.txt
# 128-tile chip top level (step 3, first segment: synthesis -> floorplan -> power grid -> gates -> placement). 12-09 plan (confirmed by user):
#   8 frozen 16-tile cores (abs_clu_v1: npu_array.lef + SS / FF .lib, cell name npu_array) stacked vertically on the right; a glue column (GX) on the left for the glue + chip I/O.
#   Placement rule (grtprobe / drtprobe 12-08): core x / y origins and core pitch are all integer multiples of GRID = 8.64 um (common multiple of the track pitches 0.036 / 0.048 / 0.064 / 0.08
#     and the row height 0.27), otherwise the core pins are not on the chip's routing tracks (DRT-0073 No access point).
#   Power grid: the chip top level only has M1 / M2 along rows (standard cells in the glue area and channels) + vertical M9 stripes (same x as the cores' M9 power pins, pitch 43.2), vias straight from M2 to M9;
#     no M5 ~ M8 stripes (the 16-tile power grid step took 46 GB and the chip is 8.5x the area; the glue area uses little power, so M9 at a 43.2 pitch is enough). In the channels between cores chip_stitch.tcl connects the upper and lower cores.
#   Constraints: chip I/O is a false path in the P&R SDC (same as the 16-tile; reported only, not counted).
#   Scale issues to confirm first in this segment (16-tile: detailed placement 3_5 used 49.5 GB, probably building a grid by die area -> the chip about 8.5x): gate 2 prints rows / sites, and per-step memory is printed after placement.
#   Second segment (12-09 clock-tree plan, confirmed by user): chiptrunk.tcl builds the core branch (8 equal paths) + glue branch, gate 4.
#   v2 (12-10, plan A+ confirmed by user; npu_chip v2 repeater chains, tbchip 36780588 PASS): ~24.5k glue flip-flops (gate 1 range 23k ~ 26k);
#     glue_exc.tcl (after floorplan): readback multicycle 4/3 + busy/done synchronizer false paths; s2pre / s2post: each core's u_s2 / u_loc / R / M pinned by name;
#     chiptrunk v2: the whole glue clock is "BUFx24 + 133 um" (serpentine CHIP_GD stages + a glue tree with the same structure as the cores'), gate 4 balances both corners together.
#     CTS_REPAIR=0 (default): skip timing repair inside CTS while balancing (avoids inserting lots of useless hold buffers); run again with CTS_REPAIR=1 once balanced.
#   v3 (12-12, plan B' confirmed by user): npu_chip v3 = glue_s2 plus a falling-edge lockup stage s3 (glue -> core hold + half a cycle); CHIP_GD default 114 (balanced under global-route parasitics, bchk 36923515);
#     gate 1 adds: 6000 ~ 6144 falling-edge flip-flops (6,136 by hand), no cells other than flip-flops / cores / submodules on the clock nets (to prevent falling edge implemented as inverter + rising edge);
#     gate 4's timing numbers (estimated parasitics) are reported only, not judged (GATE4T=0; 12-11 measured the estimate per stage about 70% higher than global route); structural checks (8-core arrival difference / NDR / trunk clones) still judged;
#     timing judgment moved to gate 5 (global-route parasitics). chiptrunk: leg spacing varies with the number of legs, rightmost vertical line not beyond 72 um.
#   v4 (12-12, confirmed by user after ckexp measurements): clock trunk changed to the inverter INVx13 (chiptrunk v4, removes duty-cycle distortion), CHIP_GD default 137 (glue 84 stages more than the cores; even number of inversions);
#     gate 4 adds: CHIPTRUNK_POL OK (inversion count of every branch even).
#     gate 5 adds: glue duty-cycle distortion (clock arrival difference between the falling-edge s3 and the rising-edge s2, minus half a cycle, per group) <= DCDMAX (150);
#       glue -> core uses its own limits: setup >= GATE5IS (-250), hold >= GATE5IH (500). Reason: ckexp measured global route 15 ~ 20% slower than RCX signoff,
#       so under global route setup looks tight (predicted about 0) and hold looks wide (about +840); RCX signoff predicts setup about +600 / hold about +340. The real judgment is RCX timing after detailed routing.
#   v5 (12-12 late, chip1o): root cause of 37063218 CTS-0056 = ORFS cts.tcl calls repair_clock_inverters after the PRE_CTS hook, which clones every inverter in the clock network
#     (regardless of fanout, skipping only dont_touch) to its loads and deletes the original -> the inverter trunk was dismantled and the clk_G* nets deleted. chiptrunk v5 replaces it with a no-op at the end of the hook.
#     The smoke test (RESUME=cts SMOKE=1) now follows the same order as cts.tcl: hook -> repair_clock_inverters -> clock_tree_synthesis (same arguments), checking that the trunk was not cloned,
#     clk_G* / clk_T* all exist and CTS finished. Post-CTS checks add: CHIPTRUNK states the no-op replacement + CHIPTRUNK_RCI appears in the log (the no-op really got called).
#   v6 (12-13, chip1p, confirmed by user): the four numbers of 37081383 gate 5 glue s3 -> core (SS setup -349 / SS hold -283 / FF setup -287 / FF hold +295) cannot be explained
#     by the per-pin setup / hold of the core .lib -> CHIP_DIAG=1: the gate-5 hook also runs gdiag.tcl (read-only): worst per core per pin per corner, per-core clock arrival (G / C),
#     duty-cycle distortion (found by flip-flop kind, not by name), a few full clock reports; the summary goes to the log, details in $G/gdiag_lines.txt / gdiag_rep.txt.
#     RESUME=grt no longer deletes the old 5_1 results: they are moved to $G/keep_5_1_<time>/.
#   v7 (12-13 late, chip1q, confirmed by user): chiptrunk v6 trunk = BUFx24 + one INVx13 every CKPER (default 8) stages (37116155 diagnosis + ckexp 37144509 /
#     ckexp2 37155740 measurements: the wide input-capacitance range of INVx13 -> late-early difference 4.7 ps per stage, new trunk 1.76 ps). CHIP_GD default 128 (computed from per-core clocks + measured per-stage values,
#     keeping margin for SS / FF setup and hold under RCX signoff; predicted under global route SS setup about -470, FF setup -140, SS hold +770, FF hold +790).
#     Gate 5 now judges 4 numbers for every group (SS / FF setup and hold; the SS hold -283 of 37116155 was not judged before); the 4 glue -> core limits are separate:
#     GATE5IS (SS setup, -650) / GATE5ISF (FF setup, -350) / GATE5IH (SS hold, 550) / GATE5IHF (FF hold, 550) -- global route is slower than RCX,
#     so glue -> core setup negative and hold positive under global route is expected (both turn positive under RCX); internal (all) is reported only, not judged (it is the union of the other groups).
#     Duty-cycle distortion now parsed from gdiag.tcl reports (the old method looking for /CLK along path points could not read it; both 37081383 / 37116155 gave "none"); gdiag.tcl is copied every time.
#     The step-6 title is printed according to whether repair actually ran.
#   Usage: OUT=$SCR/chip1 sbatch chip1/step_chip.sh   (DRY=1 up to gate 2; DRY=3 up to placement; DRY=4 (default) up to the clock tree + gate 4)
#         RESUME=cts: clock tree + gate 4 from the existing 3_place.odb (clock-tree settings are passed on the make command line, config.mk unchanged, so make does not redo earlier steps)
#   Third segment (12-11 routing plan, confirmed by user; ORFS source orfs_route_src.txt read): DRY=5 up to global routing + gate 5; DRY=6 up to detailed routing + gate 6; DRY=7 up to fill.
#         RESUME=grt / drt / fill: continue from 4_cts.odb / 5_1_grt.odb / 5_2_route.odb (with these three RESUME values DRY defaults to 7).
#     5_1 global routing: CUGR (GLOBAL_ROUTE_USE_CUGR=1; probe of 8 cores ~100 GB, FastRoute ~420 GB), without -allow_congestion (fails if congestion remains instead of carrying it forward);
#       ORFS's own post-route repairs (design / timing / antenna, each re-legalizing ~400 GB) run as usual; if the local reroute segfaults (seen once in a 12-0x probe),
#       it automatically reruns once with SKIP_INCREMENTAL_REPAIR=1 SKIP_ANTENNA_REPAIR=1. Gate 5 runs in the same 5_1 session (POST_GLOBAL_ROUTE_TCL hook grtchk.tcl)
#       and measures both corners with global-route parasitics (re-reading the odb and estimating afterwards rebuilds the FastRoute structures, 150 GB already for 2 cores; not feasible for the chip).
#     5_2 detailed routing: ORFS detail_route.tcl taken out with grt::have_routes removed (those 4 lines rebuild the global-route structures after reading the odb, +115 ~ 140 GB), mounted back at the original path;
#       SKIP_ANTENNA_REPAIR_POST_DRT=1 (antennas only counted first; if few, a separate small ECO); gate 6: 0 DRC violations, no unrouted nets, antenna count reported.
#     5_3 fill: ORFS fillcell (check_placement ~400 GB). Signoff / hold ECO / finishing written separately afterwards.
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
grep() { command grep -a "$@"; }
SIF=$NPU/images/orfs.sif; NC=${SLURM_CPUS_PER_TASK:-12}; SCR=${SCR:-/scratch/$USER}
D=${SRCDIR:-$NPU/jobs/chip1}; TBD=${TBD:-$NPU/jobs/tbpair}; A=${ABS:-$SCR/abs_clu_v1}; G=${OUT:-$SCR/chip1}
PER=${PER:-1429}; case "$RESUME" in grt|drt|fill) DRY=${DRY:-7} ;; *) DRY=${DRY:-4} ;; esac
# where to start (segment order: 0 from scratch, 1 placement, 2 clock tree, 3 global routing, 4 detailed routing, 5 fill); each run stops at DRY
case "$RESUME" in place) RS=1 ;; cts) RS=2 ;; grt) RS=3 ;; drt) RS=4 ;; fill) RS=5 ;; *) RS=0 ;; esac; GATE5=${GATE5:--100}; GATE5IS=${GATE5IS:--650}; GATE5IH=${GATE5IH:-550}; GATE5ISF=${GATE5ISF:--350}; GATE5IHF=${GATE5IHF:-550}; DCDMAX=${DCDMAX:-150}; NCL=8; GATE=${GATE:--300}; SKEWMAX=${SKEWMAX:-100}
CHIP_GD=${CHIP_GD:-128}; CKPER=${CKPER:-8}; CTS_REPAIR=${CTS_REPAIR:-0}   # v2 (12-10): glue serpentine delay stages (BUFx24 + 133 um); CTS_REPAIR=0: skip timing repair inside CTS while balancing
GRID=${GRID:-8.64}; GX=${GX:-302.4}; Y0=${Y0:-43.2}; CHY=${CHY:-40}; RX=${RX:-10}; MYT=${MYT:-10}
P9W=${P9W:-0.48}; P9P=${P9P:-43.2}; FFLO=${FFLO:-29500}; FFHI=${FFHI:-32000}; NEGLO=${NEGLO:-6000}; NEGHI=${NEGHI:-6144}; GATE4T=${GATE4T:-0}
NICK=npu_chip; R=$G/orfs/reports/asap7/$NICK/base; S=$G/orfs/results/asap7/$NICK/base; LG=$G/orfs/logs/asap7/$NICK/base
echo "start $(date)  node $(hostname)  CPU $NC  core abstract $A -> $G  period $PER  glue area $GX / first core y $Y0 / channel >= $CHY um (grid $GRID)  DRY=$DRY"
for f in $A/npu_array.lef $A/npu_array_ss.lib $A/npu_array_ff.lib $A/npu_array_tt.lib $TBD/npu_chip.v $D/chip_stitch.tcl $D/chiptrunk.tcl $D/s2pre.tcl $D/s2post.tcl $D/glue_exc.tcl $NPU/jobs/clu1/hier_ff.py; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
grep -q "hold_rising" $A/npu_array_ff.lib && grep -q "setup_rising" $A/npu_array_ss.lib || { echo "the core abstract .lib has no setup / hold arcs <<<"; exit 1; }
if [ -z "$RESUME" ]; then
rm -rf $G; mkdir -p $G/macro; cp $A/npu_array.lef $A/npu_array_ss.lib $A/npu_array_ff.lib $A/npu_array_tt.lib $G/macro/; cp $D/chip_stitch.tcl $G/
else
  [ -s $G/config.mk ] && [ -s $G/area.txt ] && [ -s $G/libs.txt ] || { echo "RESUME: no config in $G <<<"; exit 1; }
  case "$RESUME" in
    place) [ -s $S/2_floorplan.odb ] && [ -s $G/pdnchk.txt ] || { echo "RESUME=place: no 2_floorplan.odb / pdnchk.txt <<<"; exit 1; }
         echo "== RESUME=place: using $S/2_floorplan.odb (time $(date -r $S/2_floorplan.odb +%m-%d_%H:%M)), skipping 1) ~ gate 2 (checked in 36528482: core positions / power connectivity / 11328 stitches)"
         if [ "$SMOKE" = 1 ]; then
           [ -s $S/3_2_place_iop.odb ] || { echo "SMOKE: no 3_2_place_iop.odb <<<"; exit 1; }
           echo "== SMOKE=1: rerun only 3_3 global placement (with the s2pre / s2post hooks), check the positions of each u_s2 group, not continuing"
           rm -f $S/3_3_* $LG/3_3_*
         else
           rm -f $S/3_* $S/4_* $S/5_* $S/6_* $LG/3_* $LG/4_* $LG/5_* $LG/6_*
         fi ;;
    cts) [ -s $S/3_place.odb ] || { echo "RESUME=cts: no 3_place.odb <<<"; exit 1; }
         echo "== RESUME=cts: using $S/3_place.odb (time $(date -r $S/3_place.odb +%m-%d_%H:%M)), skipping 1) ~ placement"
         rm -f $S/4_* $S/5_* $S/6_* $LG/4_* $LG/5_* $LG/6_* ;;
    grt) [ -s $S/4_cts.odb ] || { echo "RESUME=grt: no 4_cts.odb <<<"; exit 1; }
         echo "== RESUME=grt: using $S/4_cts.odb (time $(date -r $S/4_cts.odb +%m-%d_%H:%M)), skipping 1) ~ clock tree"
         if [ -s $S/5_1_grt.odb ]; then KP=$G/keep_5_1_$(date +%m%d_%H%M); mkdir -p $KP; mv $S/5_1_grt.* $KP/ 2>/dev/null; mv $LG/5_1_grt*.log $KP/ 2>/dev/null; echo "   old 5_1 results moved to $KP (not deleted)"; fi
         rm -f $S/5_* $S/6_* $LG/5_* $LG/6_* ;;
    drt) [ -s $S/5_1_grt.odb ] || { echo "RESUME=drt: no 5_1_grt.odb <<<"; exit 1; }
         echo "== RESUME=drt: using $S/5_1_grt.odb (time $(date -r $S/5_1_grt.odb +%m-%d_%H:%M)), skipping 1) ~ global routing"
         rm -f $S/5_2_* $S/5_3_* $S/5_route* $S/6_* $LG/5_2_* $LG/5_3_* $LG/6_* ;;
    fill) [ -s $S/5_2_route.odb ] || { echo "RESUME=fill: no 5_2_route.odb <<<"; exit 1; }
         echo "== RESUME=fill: using $S/5_2_route.odb (time $(date -r $S/5_2_route.odb +%m-%d_%H:%M)), skipping 1) ~ detailed routing"
         rm -f $S/5_3_* $S/5_route* $S/6_* $LG/5_3_* $LG/6_* ;;
    *)   echo "RESUME supports only place / cts / grt / drt / fill <<<"; exit 1 ;;
  esac
fi
cp $D/chiptrunk.tcl $D/s2pre.tcl $D/s2post.tcl $D/glue_exc.tcl $G/
[ -s $D/gdiag.tcl ] || { echo "no $D/gdiag.tcl (needed for the duty-cycle distortion of gate 5) <<<"; exit 1; }; cp $D/gdiag.tcl $G/
if [ "$CHIP_DIAG" = 1 ]; then [ -s $D/gdsum.py ] || { echo "CHIP_DIAG=1 but no $D/gdsum.py <<<"; exit 1; }; cp $D/gdsum.py $G/; echo "   CHIP_DIAG=1: diagnosis added to the gate-5 hook (gdiag.tcl, read-only)"; fi
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
# 16-tile experience: GPL routability-driven placement blows up memory on a large die (134 GB); turned off for designs with few standard cells; passed on the make command line, config.mk unchanged
ORFSVARS=${ORFSVARS:-GPL_ROUTABILITY_DRIVEN=0}
orfs() { apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK $ORFSVARS $1" >> $G/2_orfs.txt 2>&1; }
memrep() { for f in $(ls -tr $LG/*.log 2>/dev/null); do m=$(grep -oE "Peak memory: [0-9]+KB" $f | tail -1 | grep -oE "[0-9]+"); t=$(grep -oE "Elapsed time: [0-9:.]+" $f | tail -1 | awk '{print $3}'); [ -n "$m" ] && printf "   memory %-26s %6.1f GB  %s\n" $(basename $f .log) $(awk -v m=$m 'BEGIN{print m/1048576}') $t; done; }
ortcl() { apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && openroad -no_splash -exit $1" > $2 2>&1; }
stop() { echo "!! $1 did not finish, last 40 lines of ORFS:"; tail -40 $G/2_orfs.txt | sed 's/^/      /'; memrep; exit 1; }

if [ -z "$RESUME" ]; then
echo "== 1) RTL, size, core placement, pins, config, power grid, constraints"
# RTL: #(...) removed from the core instances in npu_chip.v (tbpair, TBCHIP OK 36042757) (the core's port widths are fixed in the .lib, like npu_tile in the 16-tile)
python3 - $TBD/npu_chip.v $G/npu_chip.v << 'PY' || { echo "RTL rewrite failed <<<"; exit 1; }
import re, sys
s = open(sys.argv[1]).read(); n0 = len(s)
s, c = re.subn(r"npu_array\s*#\(.*?\)\s*u_core\s*\(", "npu_array u_core (", s, flags=re.S)
assert c == 1, c
assert "module npu_array" not in s
open(sys.argv[2], "w").write(s)
print(f"   npu_chip.v: parameters removed from core instances ({n0} -> {len(s)} bytes)")
PY
CW=$(grep -m1 -E '^\s*SIZE' $A/npu_array.lef | awk '{print $2}'); CH=$(grep -m1 -E '^\s*SIZE' $A/npu_array.lef | awk '{print $4}')
python3 - $CW $CH $GX $Y0 $CHY $RX $MYT $GRID $NCL $G << 'PY' || { echo "size script failed (origin / pitch not an integer multiple of the grid?) <<<"; exit 1; }
import sys, math
cw, ch, gx, y0, chy, rx, myt, g = map(float, sys.argv[1:9]); n = int(sys.argv[9]); out = sys.argv[10]
cp = math.ceil((ch + chy) / g - 1e-9) * g
for nm, v in (("glue area width GX", gx), ("first core y Y0", y0), ("core pitch", cp)): assert abs(v / g - round(v / g)) < 1e-6, f"{nm} {v} is not an integer multiple of {g}"
W = math.ceil((gx + cw + rx) / g - 1e-9) * g; H = math.ceil((y0 + (n - 1) * cp + ch + myt) / g - 1e-9) * g
open(f"{out}/area.txt", "w").write(f"{W:.3f} {H:.3f} {gx:.3f} {y0:.3f} {cp:.3f} {n} {cw} {ch}\n")
print(f"   chip {W:.3f} x {H:.3f} um ({W * H / 1e6:.2f} mm^2); core {cw} x {ch}; core k at ({gx}, {y0} + k x {cp:.3f}); channel {cp - ch:.3f} um; glue area {gx} um")
PY
read W H X0 Y0 CP NC_ CW CH < $G/area.txt
cat > $G/macro_place.tcl << TCL
# the 8 cores ordered by K[k] (numeric sort); core k at ($X0, $Y0 + k x $CP), R0, fixed. All coordinates are integer multiples of $GRID (and of 0.048, so place_macro will not move them)
set T {}
foreach i [[ord::get_db_block] getInsts] { if {[[\$i getMaster] getName] eq "npu_array"} { regexp {K\\\\?\\[(\\d+)\\\\?\\]} [\$i getName] -> k; lappend T [list \$k [\$i getName]] } }
set T [lsort -integer -index 0 \$T]
if {[llength \$T] != $NCL} { puts "MACROPLACE_FAIL [llength \$T] core instances"; error "core instance count is not $NCL" }
foreach t \$T { lassign \$t k n; place_macro -macro_name \$n -location [list $X0 [expr {$Y0 + \$k * $CP}]] -orientation R0 }
foreach t \$T { set i [[ord::get_db_block] findInst [lindex \$t 1]]; puts "MACROPLACE [lindex \$t 1] [expr {[[\$i getBBox] xMin] / 1000.0}] [expr {[[\$i getBBox] yMin] / 1000.0}] [\$i getPlacementStatus]" }
TCL
# chip I/O: all on the left edge. Each core's DRAM ports (829 bits) go within that core's y range (right next to the core, shortest wires off chip); the rest (host port / config / start / readback / clk / rst) in the middle (cores 3 ~ 4)
python3 - $NCL $Y0 $CP $CH $G << 'PY' || { echo "pin script failed <<<"; exit 1; }
import sys
n, y0, cp, ch = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); out = sys.argv[5]
WW, OW = 512, 256
L = ["# chip I/O (left edge). Core k's DRAM ports are placed within core k's y range; the rest in the middle"]
allk = []
for k in range(n):
    ns = [f"cl_mr_v[{k}]", f"cl_mr_src[{k}]", f"cl_mr_ready[{k}]", f"cl_ms_rv[{k}]", f"cl_ow_we[{k}]"]
    ns += [f"cl_mr_addr[{k * 32 + i}]" for i in range(32)] + [f"cl_ms_rd[{k * WW + i}]" for i in range(WW)]
    ns += [f"ow_blk[{k * 4 + i}]" for i in range(4)] + [f"cl_ow_wa[{k * 20 + i}]" for i in range(20)] + [f"cl_ow_wd[{k * OW + i}]" for i in range(OW)]
    allk += ns
    lo, hi = y0 + k * cp + 2, y0 + k * cp + ch - 2
    L.append(f"set_io_pin_constraint -pin_names {{{' '.join('{' + x + '}' for x in ns)}}} -region left:{lo:.3f}-{hi:.3f}")
    L.append(f'puts "IOPINS core {k} DRAM ports {len(ns)}, left edge y {lo:.1f} ~ {hi:.1f}"')
lo, hi = y0 + 3 * cp, y0 + 4 * cp + ch
L.append("set skip [dict create]; foreach x {" + " ".join('{' + x + '}' for x in allk) + "} { dict set skip $x 1 }")
L.append("set ns {}; foreach t [[ord::get_db_block] getBTerms] { set nm [$t getName]; if {![dict exists $skip $nm] && [$t getSigType] ne \"POWER\" && [$t getSigType] ne \"GROUND\"} { lappend ns $nm } }")
L.append(f"set_io_pin_constraint -pin_names $ns -region left:{lo:.3f}-{hi:.3f}")
L.append(f'puts "IOPINS others [llength $ns] (host / config / readback / clk / rst), left edge y {lo:.1f} ~ {hi:.1f}"')
open(f"{out}/io_pins.tcl", "w").write("\n".join(L) + "\n")
print(f"   io_pins.tcl: DRAM ports per core {len(allk) // n} x {n}, the rest at y {lo:.0f} ~ {hi:.0f}")
PY
cat > $G/config.mk << CFG
# chip: 8 16-tile cores (abstracts) + top-level glue. Multi-corner SS + FF.
export DESIGN_NAME     = npu_chip
export DESIGN_NICKNAME = $NICK
export PLATFORM        = asap7
export VERILOG_FILES   = /gds/npu_chip.v
export SDC_FILE        = /gds/constraint.sdc
# v2 (12-10): glue timing exceptions (readback multicycle / synchronizer false paths), added after floorplan and carried forward in 2_1_floorplan.sdc
export POST_FLOORPLAN_TCL = /gds/glue_exc.tcl
export ADDITIONAL_LEFS = /gds/macro/npu_array.lef
export ADDITIONAL_LIBS = /gds/macro/npu_array_ss.lib
export CORNER  = WC
export CORNERS = wc bc
export WC_LIB_FILES = \$(WC_NLDM_LIB_FILES) /gds/macro/npu_array_ss.lib
export BC_LIB_FILES = \$(BC_NLDM_LIB_FILES) /gds/macro/npu_array_ff.lib
export DIE_AREA  = 0 0 $W $H
export CORE_AREA = 2.16 2.16 $(python3 -c "print(round($W - 2.16, 3), round($H - 2.16, 3))")
export MACRO_PLACEMENT_TCL = /gds/macro_place.tcl
export IO_CONSTRAINTS = /gds/io_pins.tcl
export PDN_TCL = /gds/pdn_chip.tcl
export MAX_ROUTING_LAYER = M9
export PLACE_DENSITY   = 0.50
export TNS_END_PERCENT = 100
export ROUTING_LAYER_ADJUSTMENT = 0.25
export GDS_ALLOW_EMPTY = npu_array
export LEC_CHECK = 0
export SKIP_GATE_CLONING = 1
CFG
cat > $G/pdn_chip.tcl << 'PDN'
# chip power grid: M1 / M2 along rows (standard cells in the glue area and channels) + vertical M9 stripes (same x as the cores' M9 power pins), vias straight from M2 to M9. No M5 ~ M8.
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDD$} -power
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDDPE$}
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDDCE$}
add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {^VSS$} -ground
add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {^VSSE$}
global_connect
set_voltage_domain -name {CORE} -power {VDD} -ground {VSS}
# M9 offset as in the 16-tile: pdngen's offset = (snapped) left edge of the core area to the center of the first stripe (VSS); computed from the leftmost center of the cores' VSS M9 pins
set blk [ord::get_db_block]; set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
set core [$blk getCoreArea]; set P9P P9PV; set xv ""
foreach i [$blk getInsts] {
  if {[[$i getMaster] getName] ne "npu_array"} continue
  lassign [$i getLocation] lx ly
  foreach mp [[[$i getMaster] findMTerm VSS] getMPins] { foreach g [$mp getGeometry] {
    if {[[$g getTechLayer] getName] ne "M9"} continue
    set x [expr {$lx + ([$g xMin] + [$g xMax]) / 2.0}]; if {$xv eq "" || $x < $xv} { set xv $x } } }
  break
}
if {$xv eq ""} { puts "PDNCHIP the cores have no M9 power pins"; error "cores have no M9 power pins" }
set OFF9 [format %.3f [expr {fmod(($xv - [$core xMin]) / $u, $P9P)}]]
puts "PDNCHIP leftmost core VSS M9 pin center x = [expr {$xv / $u}] um, core-area left [expr {[$core xMin] / $u}] -> top-level M9 offset $OFF9 um"
define_pdn_grid -name {top} -voltage_domains {CORE} -pins {M9}
add_pdn_stripe -grid {top} -layer {M1} -width {0.018} -pitch {0.54} -offset {0} -followpins
add_pdn_stripe -grid {top} -layer {M2} -width {0.018} -pitch {0.54} -offset {0} -followpins
add_pdn_stripe -grid {top} -layer {M9} -width {P9WV} -spacing {0.096} -pitch $P9P -offset $OFF9 -extend_to_boundary
add_pdn_connect -grid {top} -layers {M1 M2}
add_pdn_connect -grid {top} -layers {M2 M9}
PDN
sed -i "s/P9PV/$P9P/; s/{P9WV}/{$P9W}/" $G/pdn_chip.tcl
cat > $G/constraint.sdc << SDC
# chip: period $PER ps. Chip I/O is a false path during P&R (reported only, not counted, as in the 16-tile); signoff reports it separately.
current_design npu_chip
create_clock -name clk -period $PER [get_ports clk]
set_false_path -from [all_inputs -no_clocks]
set_false_path -to [all_outputs]
SDC
cp $G/constraint.sdc $G/constraint_sta.sdc

echo "== gate 0: does Yosys recognize the core macro from its .lib, exactly $NCL of them; are the ORFS libraries of both corners = standard cells + the core's .lib of that corner; does ORFS have a post-power-grid hook?"
printf 'read_liberty -lib /gds/macro/npu_array_ss.lib\nread_verilog /gds/npu_chip.v\nhierarchy -check -top npu_chip\nstat\n' > $G/chk.ys
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && yosys -q -s /gds/chk.ys -l /gds/chk.txt" > /dev/null 2>&1
NT=$(awk '$2=="npu_array" && $1 ~ /^[0-9]+$/ {print $1; exit}' $G/chk.txt)
if grep -qiE "^ERROR|error:" $G/chk.txt || [ "${NT:-0}" != $NCL ]; then echo "   Yosys failed (npu_array ${NT:-0}):"; grep -iE "error" $G/chk.txt | head -5 | sed 's/^/      /'; exit 1; fi
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK print-WC_LIB_FILES print-BC_LIB_FILES" > $G/libs.txt 2>&1
WCL=$(grep -aE "^WC_LIB_FILES" $G/libs.txt | sed -E 's/^WC_LIB_FILES *[:=]+ *//'); BCL=$(grep -aE "^BC_LIB_FILES" $G/libs.txt | sed -E 's/^BC_LIB_FILES *[:=]+ *//')
echo "$WCL" | grep -q "npu_array_ss.lib" && echo "$WCL" | grep -q "_SS_" && ! echo "$WCL" | grep -qE "_(FF|TT)_" || { echo "   SS corner libraries wrong: $WCL <<<"; exit 1; }
echo "$BCL" | grep -q "npu_array_ff.lib" && echo "$BCL" | grep -q "_FF_" && ! echo "$BCL" | grep -qE "_(SS|TT)_" || { echo "   FF corner libraries wrong: $BCL <<<"; exit 1; }
FS=/OpenROAD-flow-scripts/flow/scripts
apptainer exec --cleanenv $SIF bash -c "grep -nE 'source_step_tcl' $FS/pdn.tcl; grep -n 'cut_rows' $FS/*.tcl" > $G/hooks.txt 2>&1
PDNHOOK=$(grep -E "source_step_tcl +POST" $G/hooks.txt | grep -oE "POST +[A-Z_]+" | awk '{print $2}' | head -1)
[ -n "$PDNHOOK" ] || { echo "   pdn.tcl has no POST hook (needed to connect the cores' M9 pins) <<<"; exit 1; }
echo "export POST_${PDNHOOK}_TCL = /gds/chip_stitch.tcl" >> $G/config.mk
echo "   cut_rows in ORFS (standard-cell rows cut under macros): $(grep -c cut_rows $G/hooks.txt) places $(grep cut_rows $G/hooks.txt | head -2 | sed 's#.*/scripts/##' | tr '\n' ' ')"
echo "   passed (npu_array $NCL; SS $(echo $WCL | wc -w) libraries, FF $(echo $BCL | wc -w) libraries; post-power-grid hook POST_${PDNHOOK}_TCL)"

echo "== 2) ORFS synthesis  $(date +%H:%M)"
orfs synth || stop "synthesis"
NL=$(ls $S/1_synth.v $S/1_2_yosys.v 2>/dev/null | head -1)
python3 $NPU/jobs/clu1/hier_ff.py $NL npu_chip > $G/ff_count.txt; FF=$(awk '/^FFTOTAL/{print $2}' $G/ff_count.txt); FF=${FF:-0}
echo "== gate 1: glue flip-flops after synthesis $FF (npu_chip v3 by hand 30,633: s1 886 + broadcast repeaters 14 x 822 + s2 8 x 768 + s3 falling edge 8 x 767 + collect next to cores 8 x 260 + collect chain 14 x 258 + center 267; range $FFLO ~ $FFHI)"
# chip1d (36427862): the first time there were only 2,054 -- the 8 copies of the stage-2 registers had identical inputs and were merged by opt_merge after flattening; changed to a glue_s2 module with keep_hierarchy
sed 's/^/   /' $G/ff_count.txt | head -4
[ "$FF" -ge $FFLO ] && [ "$FF" -le $FFHI ] || stop "gate 1"
# v3: count of falling-edge flip-flops (per hierarchy times instance count) + cells on the clock nets (instances connected to clk in each module may only be DFF* / npu_array / submodules)
python3 - $NL npu_chip $NEGLO $NEGHI << 'PY' || stop "gate 1 (falling edge / clock nets)"
import re, sys
txt = open(sys.argv[1], errors="replace").read(); top, lo, hi = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
mods = {m.group(1): m.group(2) for m in re.finditer(r"^\s*module\s+(\\\S+|\w+)\s*[(#;](.*?)^\s*endmodule", txt, re.S | re.M)}
inst = lambda body: re.findall(r"^\s*(\\\S+|[\w$]+)\s+(\\\S+|[\w$\[\].]+)\s*\((.*?)\);", body, re.S | re.M)
neg, sub, bad = {}, {}, {}
for n, b in mods.items():
    il = inst(b); neg[n] = sum(1 for c, _, _ in il if c.startswith("DFFLQN"))
    sub[n] = {}; bad[n] = []
    for c, i, conn in il:
        if c in mods: sub[n][c] = sub[n].get(c, 0) + 1; continue
        if re.search(r"\(\s*clk\s*\)", conn) and not (c.startswith("DFF") or c == "npu_array"): bad[n].append(f"{c} {i}")
memo = {}
def tot(n):
    if n not in memo: memo[n] = neg[n] + sum(k * tot(c) for c, k in sub[n].items())
    return memo[n]
if top not in mods: print(f"   no {top} in the netlist <<<"); sys.exit(1)
N = tot(top); nb = sum(len(v) for v in bad.values())
print(f"   falling-edge flip-flops (DFFLQN) {N} (6,136 by hand; range {lo} ~ {hi}){'' if lo <= N <= hi else '  <<<'}")
print(f"   non-flip-flop cells on clock nets {nb} (should be 0){'' if nb == 0 else '  <<<'}")
for n, v in bad.items():
    for x in v[:3]: print(f"      {n}: {x}")
sys.exit(0 if lo <= N <= hi and nb == 0 else 1)
PY
echo "   passed"

echo "== 3) floorplan (core placement + power grid + core M9 pin connection)  $(date +%H:%M)"
orfs floorplan || stop "floorplan"
grep -h "^MACROPLACE\|^IOPINS\|^PDNCHIP\|^STITCHSUM\|^GLUEEXC" $LG/2_*.log 2>/dev/null | sed 's/^/   /'
grep -hq "^GLUEEXC multicycle $((NCL * 256)) sync $((NCL * 2))$" $LG/2_1_floorplan.log || { echo "   glue timing exceptions not added correctly (should be GLUEEXC multicycle $((NCL * 256)) sync $((NCL * 2))) <<<"; exit 1; }
memrep
cat > $G/pdnchk.tcl << 'TCL'
read_db [lindex [lsort [glob /gds/orfs/results/asap7/npu_chip/base/2_*floorplan*.odb]] end]
set blk [ord::get_db_block]; set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
foreach n {VDD VSS} {
  set net [$blk findNet $n]; set L {}; set V 0
  foreach sw [$net getSWires] { foreach w [$sw getWires] { if {[$w isVia]} { incr V; continue }; lappend L [[$w getTechLayer] getName] } }
  set c {}; foreach l [lsort -unique $L] { lappend c "$l x[llength [lsearch -all $L $l]]" }
  puts "PDN $n power stripes: [join $c {, }]  vias $V"
  set r [catch {check_power_grid -net $n -floorplanning -error_file /gds/pgerr_fp_$n.rpt} e]
  if {$r && [regexp -nocase {floorplanning|error_file|unknown|invalid|usage} $e]} { puts "PGCHECK_NOTE $n options not accepted ($e), falling back to no options"; set r [catch {check_power_grid -net $n} e] }
  if {$r} { puts "PGCHECK_FAIL $n $e" } else { puts "PGCHECK_OK $n" }
}
foreach i [$blk getInsts] { if {[[$i getMaster] getName] eq "npu_array"} { set b [$i getBBox]; puts "COREPOS [$i getName] [expr {[$b xMin] / $u}] [expr {[$b yMin] / $u}] [$i getPlacementStatus] [$i getOrient]" } }
# standard-cell rows / sites (the detailed-placement grid is built from these; the 16-tile 3_5 used 49.5 GB)
set nr 0; set ns 0; foreach r [$blk getRows] { incr nr; incr ns [$r getSiteCount] }
puts "ROWS $nr rows, sites $ns ([format %.2f [expr {$ns * 0.054 * 0.27 / 1e6}]] mm^2)"
# chip I/O pins: layer / whether all on the left edge
# (36528482: after floorplan the pins have no shapes yet -- ORFS places them per IO_CONSTRAINTS only at 3_2 place_pins; so only counted here, the real check is in placechk after placement)
set nl 0; set no 0; set nu 0
set d [$blk getDieArea]
foreach t [$blk getBTerms] { if {[$t getSigType] eq "POWER" || [$t getSigType] eq "GROUND"} continue
  set bp [lindex [$t getBPins] 0]; if {$bp eq "" || [llength [$bp getBoxes]] == 0} { incr nu; continue }; set b [lindex [$bp getBoxes] 0]
  if {[$b xMin] <= [$d xMin] + 1000} { incr nl } else { incr no } }
puts "IOCHK left $nl, not left $no, not placed yet $nu"
TCL
ortcl /gds/pdnchk.tcl $G/pdnchk.txt
grep -aE "^(PDN|PGCHECK|COREPOS|ROWS|IOCHK)|PDN-0|ERROR" $G/pdnchk.txt | head -24 | sed 's/^/   /'
echo "== gate 2: are the $NCL cores placed at ($X0, $Y0 + k x $CP), fixed and grid-aligned; VDD / VSS connected; all edge-touching M9 pin ends of each core connected? (chip I/O is placed only at placement 3_2, checked after placement)"
ok=1
python3 - $G/pdnchk.txt $X0 $Y0 $CP $NCL $GRID << 'PY' || ok=0
import sys, re
t = open(sys.argv[1], errors="replace").read(); x0, y0, cp, n, g = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
pos = {}
for m in re.finditer(r"^COREPOS (\S+) (\S+) (\S+) (\S+)", t, re.M):
    k = re.search(r"K\\?\[(\d+)\\?\]", m.group(1)); pos[int(k.group(1))] = (float(m.group(2)), float(m.group(3)), m.group(4))
if sorted(pos) != list(range(n)): print(f"   core numbers {sorted(pos)}, should be 0 ~ {n - 1} <<<"); sys.exit(1)
bad = 0
for k in range(n):
    x, y, st = pos[k]; ex, ey = x0, y0 + k * cp
    if abs(x - ex) > 1e-3 or abs(y - ey) > 1e-3 or st not in ("FIRM", "LOCKED", "COVER"): print(f"   core {k} at ({x}, {y}) {st}, should be at ({ex:.3f}, {ey:.3f}) and fixed <<<"); bad += 1
    for v in (x, y):
        if abs(v / g - round(v / g)) > 1e-6: print(f"   core {k} origin {v} is not an integer multiple of {g} (pins would be off track) <<<"); bad += 1
if not bad: print(f"   {n} cores placed: x {x0}, y {y0} + k x {cp} (all integer multiples of {g}), fixed")
m = re.search(r"^IOCHK left (\d+), not left (\d+)", t, re.M)
if not m or m.group(2) != "0": print(f"   chip I/O already placed is not all on the left edge ({m.group(0) if m else 'not read'}) <<<"); bad += 1
sys.exit(1 if bad else 0)
PY
for n in VDD VSS; do [ -s $G/pgerr_fp_$n.rpt ] && { echo "   $n power-grid error file (first 8 lines, full text $G/pgerr_fp_$n.rpt):"; head -n 8 $G/pgerr_fp_$n.rpt | cut -c1-200 | sed 's/^/     /'; }; done
for n in VDD VSS; do grep -aq "^PGCHECK_OK $n" $G/pdnchk.txt || { echo "   $n connectivity check failed <<<"; ok=0; }; done
SS_=$(grep -h "^STITCHSUM" $LG/2_*.log 2>/dev/null | tail -1)
read sn sends sok spat smiss smis <<< "$(echo "$SS_" | grep -oE "[0-9]+" | tr '\n' ' ')"
EXP=$((NCL * 2 * 2 * 354))   # 8 cores x 2 nets x 2 ends x 354 M9 stripes per net (abs_clu_v1: PWRM9 354 stripes each for VDD / VSS, all spanning y 0 to 961.74)
echo "   core M9 pin ends: ${sends:-?} (expected $EXP): already connected ${sok:-?}, patched ${spat:-?}, not found ${smiss:-?}, misaligned ${smis:-?}"
[ "${smiss:-1}" = 0 ] && [ "${sends:-0}" = $EXP ] && [ $(( ${sok:-0} + ${spat:-0} )) = $EXP ] || { echo "   not all core M9 pins connected <<<"; ok=0; }
NSITE=$(grep -aoE "^ROWS [0-9]+ rows, sites [0-9]+" $G/pdnchk.txt | awk '{print $4}')
echo "   standard-cell sites ${NSITE:-?} (chip die size $(awk -v w=$W -v h=$H 'BEGIN{printf "%.0f", w*h/0.054/0.27}') sites; 16-tile detailed placement took 49.5 GB, if it scales by sites this would be about $(awk -v s=${NSITE:-0} 'BEGIN{printf "%.0f", s/1.0e9*49.5}') GB, a rough estimate only)"
[ $ok = 1 ] || { echo "   failed -- stopping here (details: $G/pdnchk.txt, $LG/2_*.log)"; exit 1; }
echo "   passed"
if [ "$DRY" = 1 ]; then echo "== DRY=1: up to gate 2, not continuing.  $(date)"; exit 0; fi
fi
if [ -z "$RESUME" ] || [ "$RESUME" = place ]; then
read W H X0 Y0 CP NC_ CW CH < $G/area.txt

for v in $ORFSVARS; do k=${v%%=*}
  apptainer exec --cleanenv $SIF bash -c "grep -rlq '$k' /OpenROAD-flow-scripts/flow/scripts /OpenROAD-flow-scripts/flow/Makefile /OpenROAD-flow-scripts/flow/scripts/variables.yaml 2>/dev/null" \
    && echo "   ORFS variable $v (the ORFS in the container accepts $k)" || { echo "   the ORFS in the container does not accept $k (override has no effect) <<<"; exit 1; }
done
# 36694643: global placement squeezed all 8 u_s2 groups into the center; s2pre.tcl fixes them next to their cores before 3_3, and s2post.tcl releases them after 3_3
PLACEV="PRE_GLOBAL_PLACE_TCL=/gds/s2pre.tcl POST_GLOBAL_PLACE_TCL=/gds/s2post.tcl"
if [ "$SMOKE" = 1 ]; then
  echo "== 4s) only 3_3 global placement (smoke)  $(date +%H:%M)"
  orfs "$PLACEV do-3_3_place_gp" || stop "3_3 global placement (smoke)"
  grep -h "^S2PRE\|^S2POST\|GPL-0\(00[2-9]\|1\)\|Took\|RSZ-002[678]\|RSZ-0038" $LG/3_3_place_gp.log | sed 's/^/   /'
  memrep
  echo "== smoke check: did the hooks really run (S2PRE_DONE / S2POST_DONE); each core's u_s2 / u_loc within the core's y range, R within target y +-100, M within +-150 of the midpoint of two R (only cells originally fixed)?"
  python3 - $LG/3_3_place_gp.log $NCL $Y0 $CP $CH << 'PY' || { echo "   failed (details: $LG/3_3_place_gp.log) <<<"; exit 1; }
import sys, re
t = open(sys.argv[1], errors="replace").read(); n, y0, cp, ch = int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
bad = 0
if "S2PRE_DONE" not in t: print("   s2pre.tcl did not run (PRE_GLOBAL_PLACE_TCL had no effect) <<<"); bad += 1
if "S2POST_DONE" not in t: print("   s2post.tcl did not run (POST_GLOBAL_PLACE_TCL had no effect) <<<"); bad += 1
P = {(int(k), g): (float(a), float(b), float(c)) for k, g, a, b, c in re.findall(r"^S2POST core (\d+) (\w+): \d+, y (\S+) ~ (\S+), mean (\S+) um", t, re.M)}
yr = lambda k: y0 + k * cp + 340
for k in range(n):
    lo, hi = y0 + k * cp, y0 + k * cp + ch
    kn = k + 1 if k < n // 2 else k - 1
    for g in ("u_s2", "u_loc", "u_r", "u_cr", "u_m", "u_cm"):
        near = k in (n // 2 - 1, n // 2)
        if g in ("u_m", "u_cm") and near: continue
        if (k, g) not in P: print(f"   core {k} {g}: S2POST not read <<<"); bad += 1; continue
        a, b, m = P[(k, g)]
        if g in ("u_s2", "u_loc"): f = lo <= m <= hi and a >= lo - 50 and b <= hi + 50; tgt = f"core {lo:.0f} ~ {hi:.0f}"
        elif g in ("u_r", "u_cr"): f = abs(m - yr(k)) <= 100; tgt = f"target {yr(k):.0f}"
        else: ym = (yr(k) + yr(kn)) / 2; f = abs(m - ym) <= 150; tgt = f"target {ym:.0f}"
        bad += not f
        print(f"   core {k} {g:5s}: y {a:.0f} ~ {b:.0f}, mean {m:.0f} ({tgt}){'' if f else '  <<<'}")
sys.exit(1 if bad else 0)
PY
  echo "   passed -- smoke test ends here; real run: RESUME=place DRY=3 (without SMOKE)  $(date)"; exit 0
fi
echo "== 4) placement  $(date +%H:%M)"
orfs "$PLACEV place" || stop "placement"
grep -h "^S2PRE\|^S2POST" $LG/3_3_place_gp.log | sed 's/^/   /'
grep -q "S2PRE_DONE" $LG/3_3_place_gp.log && grep -q "S2POST_DONE" $LG/3_3_place_gp.log || stop "placement (s2pre / s2post hooks did not run)"
memrep
# glue positions: each core's stage-2 registers (in K[k].u_s2; glue_s2 keeps hierarchy) should be next to core k (glue area, y near core k's range); stage 1 (s1_*) in the middle
cat > $G/placechk.tcl << 'TCL'
read_db /gds/orfs/results/asap7/npu_chip/base/3_place.odb
set blk [ord::get_db_block]; set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
array set N {}; array set SY {}; array set MX {}; array set YN {}; array set YX {}
foreach i [$blk getInsts] {
  set m [$i getMaster]; if {[$m getType] ne "CORE"} continue
  set n [$i getName]
  if {[regexp {K\\?\[(\d+)\\?\]\.(?:[A-Z]+\.)*u_(s2|loc|r|cr|m|cm)/} $n -> k gg]} { set g "${gg}_$k" } elseif {[regexp {^s1_} $n]} { set g s1 } else { continue }
  if {![string match *DFF* [$m getName]]} continue
  lassign [$i getLocation] x y
  if {[info exists N($g)]} { incr N($g); set SY($g) [expr {$SY($g) + $y}]; set MX($g) [expr {max($MX($g), $x)}]; set YN($g) [expr {min($YN($g), $y)}]; set YX($g) [expr {max($YX($g), $y)}] } else { set N($g) 1; set SY($g) $y; set MX($g) $x; set YN($g) $y; set YX($g) $y }
}
foreach g [lsort [array names N]] { puts "GLUEPOS $g $N($g) flip-flops, mean y [format %.1f [expr {$SY($g) / $N($g) / $u}]] um, y [format %.1f [expr {$YN($g) / $u}]] ~ [format %.1f [expr {$YX($g) / $u}]], max x [format %.1f [expr {$MX($g) / $u}]] um" }
# chip I/O (placed by 3_2 place_pins per io_pins.tcl): x / y / layer of each pin
set d [$blk getDieArea]
foreach t [$blk getBTerms] { if {[$t getSigType] eq "POWER" || [$t getSigType] eq "GROUND"} continue
  set bp [lindex [$t getBPins] 0]
  if {$bp eq "" || [llength [$bp getBoxes]] == 0} { puts "IOP [$t getName] NONE"; continue }
  set b [lindex [$bp getBoxes] 0]
  puts "IOP [$t getName] [expr {([$b xMin] - [$d xMin]) / $u}] [expr {([$b yMin] + [$b yMax]) / 2.0 / $u}] [[$b getTechLayer] getName]" }
TCL
ortcl /gds/placechk.tcl $G/placechk.txt
grep -aE "^GLUEPOS|ERROR" $G/placechk.txt | sed 's/^/   /'
echo "   (y range of core k: $Y0 + k x $CP ~ + $CH; glue area x < $X0)"
python3 - $G/placechk.txt $NCL $Y0 $CP $CH << 'PY' || { echo "   glue of some core is not where it should be -- stopping here <<<"; exit 1; }
import sys, re
t = open(sys.argv[1], errors="replace").read(); n, y0, cp, ch = int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
P = {(g, int(k)): (float(m), float(a), float(b)) for g, k, m, a, b in re.findall(r"^GLUEPOS (\w+)_(\d+) \d+ flip-flops, mean y (\S+) um, y (\S+) ~ (\S+),", t, re.M)}
yr = lambda k: y0 + k * cp + 340
bad = 0
for k in range(n):
    lo, hi = y0 + k * cp, y0 + k * cp + ch
    kn = k + 1 if k < n // 2 else k - 1
    for g in ("s2", "loc", "r", "cr", "m", "cm"):
        if g in ("m", "cm") and k in (n // 2 - 1, n // 2): continue
        if (g, k) not in P: print(f"   {g}_{k} not read <<<"); bad += 1; continue
        m, a, b = P[(g, k)]
        if g in ("s2", "loc"): f = lo <= m <= hi and a >= lo - 50 and b <= hi + 50
        elif g in ("r", "cr"): f = abs(m - yr(k)) <= 100
        else: f = abs(m - (yr(k) + yr(kn)) / 2) <= 150
        bad += not f
        if not f: print(f"   {g}_{k} flip-flops y {a:.0f} ~ {b:.0f} mean {m:.0f}, core {lo:.0f} ~ {hi:.0f} <<<")
m = re.search(r"^GLUEPOS s1 \d+ flip-flops, mean y (\S+) um, y (\S+) ~ (\S+),", t, re.M)
ymid = y0 + (n // 2 - 1) * cp + 340 + cp / 2
if not m: print("   s1 not read <<<"); bad += 1
else:
    sm, sa, sb = map(float, m.groups()); f = abs(sm - ymid) <= 150 and sb - sa <= 300; bad += not f
    print(f"   s1 (center) flip-flops y {sa:.0f} ~ {sb:.0f} mean {sm:.0f} (target {ymid:.0f} +-150, span <= 300){'' if f else '  <<<'}")
if not bad: print("   s2 / loc of all 8 cores within their cores' y ranges (+-50 um), R within target y +-100, M within +-150 of the midpoint, s1 at the center")
sys.exit(1 if bad else 0)
PY
grep -h "^IOPINS" $LG/3_*.log 2>/dev/null | sed 's/^/   /'
echo "== gate 3: is all chip I/O placed and on the left edge; core k's DRAM ports within core k's y range, the rest in the middle?"
python3 - $G/placechk.txt $NCL $Y0 $CP $CH << 'PY' || { echo "   failed -- stopping here (details: $G/placechk.txt, $LG/3_2*.log) <<<"; exit 1; }
import sys, re
t = open(sys.argv[1], errors="replace").read(); n, y0, cp, ch = int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
WW, OW = 512, 256
rng = {}
for k in range(n):
    ns = [f"cl_mr_v[{k}]", f"cl_mr_src[{k}]", f"cl_mr_ready[{k}]", f"cl_ms_rv[{k}]", f"cl_ow_we[{k}]"]
    ns += [f"cl_mr_addr[{k * 32 + i}]" for i in range(32)] + [f"cl_ms_rd[{k * WW + i}]" for i in range(WW)]
    ns += [f"ow_blk[{k * 4 + i}]" for i in range(4)] + [f"cl_ow_wa[{k * 20 + i}]" for i in range(20)] + [f"cl_ow_wd[{k * OW + i}]" for i in range(OW)]
    for x in ns: rng[x] = (k, y0 + k * cp + 2, y0 + k * cp + ch - 2)
rest = (None, y0 + 3 * cp, y0 + 4 * cp + ch)
P = re.findall(r"^IOP (\S+) (.+)$", t, re.M)
if not P: print("   IOP not read <<<"); sys.exit(1)
bad = {"unplaced": [], "not on left edge": [], "wrong y": []}; LY = {}; seen = set(); tol = 0.5
for nm, rest_ in P:
    nm = nm.replace("\\", ""); seen.add(nm); f = rest_.split()
    if f[0] == "NONE": bad["unplaced"].append(nm); continue
    x, y, l = float(f[0]), float(f[1]), f[2]; LY[l] = LY.get(l, 0) + 1
    if x > 1.0: bad["not on left edge"].append(f"{nm} x={x:.1f}")
    k, lo, hi = rng.get(nm, rest)
    if not (lo - tol <= y <= hi + tol): bad["wrong y"].append(f"{nm} y={y:.1f} should be {lo:.0f}~{hi:.0f}")
miss = [x for x in rng if x not in seen]
print(f"   {len(P)} pins (DRAM ports per core {len(rng) // n} x {n} + others {len(P) - len(rng) + len(miss)}); layers: {', '.join(f'{a} {b}' for a, b in sorted(LY.items()))}")
nb = len(miss) + sum(len(v) for v in bad.values())
if miss: print(f"   {len(miss)} DRAM port names not found in the chip, e.g. {miss[:3]} <<<")
for a, v in bad.items():
    if v: print(f"   {a} {len(v)}, e.g. {v[:3]} <<<")
if nb: sys.exit(1)
print("   all on the left edge, each core's DRAM ports within its own core's y range, the rest in the middle")
PY
echo "   passed"
[ "$DRY" = 3 ] && { echo "== DRY=3: placement done, stopping here.  $(date)"; exit 0; }
fi
read W H X0 Y0 CP NC_ CW CH < $G/area.txt
if [ $RS -le 2 ]; then
echo "== 5) clock tree (chiptrunk v6: trunk BUFx24 + INVx13 every $CKPER stages; core branch 8 equal paths + glue serpentine $CHIP_GD stages + same-structure glue tree with 8 leaves + center branch; CTS timing repair $([ "$CTS_REPAIR" = 1 ] && echo on || echo skipped))  $(date +%H:%M)"
CKN="clk_G0 clk_G1 clk_G2 clk_G3 clk_G4 clk_G5 clk_G6 clk_G7 clk_GM"
CTSV="PRE_CTS_TCL=/gds/chiptrunk.tcl CTS_ARGS='-sink_clustering_enable -repair_clock_nets -obstruction_aware -apply_ndr half -clk_nets {$CKN}' CHIP_GX=$X0 CHIP_GD=$CHIP_GD CKPER=$CKPER SKIP_CTS_REPAIR_TIMING=$([ "$CTS_REPAIR" = 1 ] && echo 0 || echo 1)"
if [ "$SMOKE" = 1 ]; then
  # smoke v5 (chip1o): same order as ORFS cts.tcl (lines 6 / 10 / 34 / 36) -- hook chiptrunk (no legalization) -> repair_clock_inverters
  #   -> set_dont_use -> clock_tree_synthesis (same CTS_ARGS); no legalization, nothing written. The v4 smoke test only ran the hook and never reached repair_clock_inverters, so it did not catch CTS-0056.
  cat > $G/cttest.tcl << 'TCL'
set ::env(CHIPTRUNK_NODPL) 1
source /gds/chiptrunk.tcl
# output net names of the trunk cells should still be the ones chiptrunk gave (those cloned by repair_clock_inverters get new nets)
proc trunkchk {tag} {
  set blk [ord::get_db_block]; set n 0; set bad 0; set ex {}
  foreach i [$blk getInsts] {
    set nm [$i getName]
    if {![regexp {^[cg]trunk} $nm]} continue
    incr n
    set o ""; foreach it [$i getITerms] { if {[$it isOutputSignal]} { set o [$it getNet]; break } }
    if {$o eq "" || $o eq "NULL"} { incr bad; if {[llength $ex] < 5} { lappend ex "$nm:no_output_net" }; continue }
    set on [$o getName]
    if {[regexp {^gtrunk_L(\d|M)$} $nm -> g]} { set want "clk_G$g" } elseif {[regexp {^ctrunk_t(\d+)$} $nm -> k]} { set want "clk_T$k" } else { set want "${nm}_n" }
    if {$on ne $want} { incr bad; if {[llength $ex] < 5} { lappend ex "$nm->$on" } }
  }
  puts "TRUNKCHK $tag: trunk cells $n, wrong output net names $bad [join $ex { }]"
}
set blk [ord::get_db_block]
set n0 [llength [$blk getInsts]]
repair_clock_inverters
set n1 [llength [$blk getInsts]]
puts "CTTEST_RCI cell count $n0 -> $n1"
trunkchk after_RCI
set miss {}
foreach g {0 1 2 3 4 5 6 7 M} { if {[$blk findNet clk_G$g] eq "NULL"} { lappend miss clk_G$g } }
for {set k 0} {$k < 8} {incr k} { if {[$blk findNet clk_T$k] eq "NULL"} { lappend miss clk_T$k } }
puts "CTTEST_NETS missing [llength $miss] [join $miss { }]"
catch {set_dont_use $::env(DONT_USE_CELLS)}
if {[catch {clock_tree_synthesis {*}$::env(CTS_ARGS)} e]} { puts "CTTEST_CTS_FAIL $e" } else { puts "CTTEST_CTS_DONE cell count $n1 -> [llength [$blk getInsts]]" }
trunkchk after_CTS_report_only
exit
TCL
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/cttest.tcl' | $MK $ORFSVARS $CTSV open_place" > $G/cttest.txt 2>&1
  grep -a "^CHIPTRUNK\|^CTTEST\|^TRUNKCHK\|Error\|ERROR\|bad \|invalid\|can't" $G/cttest.txt | head -30 | sed 's/^/   /'
  T=$(grep -a "^CHIPTRUNK " $G/cttest.txt | tail -1)
  echo "== smoke check: core branch 8 equal paths + glue tree all 8 equal, 9 leaf drivers FIRM, NDR attached, polarity all even; repair_clock_inverters replaced by a no-op and called (CHIPTRUNK_RCI),"
  echo "   cell count unchanged across it, 0 wrong trunk output net names, clk_G0~7 / GM / clk_T0~7 all present; clock_tree_synthesis (same arguments) finished?"
  RCI=$(grep -a "^CTTEST_RCI" $G/cttest.txt | tail -1)
  echo "$T" | grep -q "all 8 equal.*all 8 equal" && ! grep -aq "<<<\|CHIPTRUNK_FAIL\|CTTEST_CTS_FAIL" $G/cttest.txt && echo "$T" | grep -q "fixed (FIRM) 9 buffers" && grep -aq "^CHIPTRUNK_POL OK" $G/cttest.txt \
    && echo "$T" | grep -q "NDR CLK2S (2x spacing)" && echo "$T" | grep -q "clock transition limit 100 ps" && echo "$T" | grep -q "repair_clock_inverters replaced by a no-op" \
    && grep -aq "^CHIPTRUNK_RCI" $G/cttest.txt && echo "$RCI" | awk '{exit !($3 == $5 && $3 > 0)}' \
    && grep -aq "^TRUNKCHK after_RCI: .*wrong output net names 0 " $G/cttest.txt && grep -aq "^CTTEST_NETS missing 0 " $G/cttest.txt && grep -aq "^CTTEST_CTS_DONE" $G/cttest.txt \
    || { echo "   failed (details: $G/cttest.txt) <<<"; tail -15 $G/cttest.txt | sed 's/^/      /'; exit 1; }
  echo "   passed -- smoke test ends here; real run: RESUME=cts (without SMOKE)  $(date)"; exit 0
fi
orfs "$CTSV cts" || stop "clock tree"
grep -h "^CHIPTRUNK\|CTS-0037\|RSZ-0046\|RSZ-0032\|RSZ-0060" $LG/4_1_cts.log | sed 's/^/   /'
memrep
grep -h "^CHIPTRUNK " $LG/4_1_cts.log | tail -1 | grep -q "all 8 equal.*all 8 equal" && ! grep -h "^CHIPTRUNK" $LG/4_1_cts.log | grep -q "<<<\|CHIPTRUNK_FAIL" \
  && grep -h "^CHIPTRUNK " $LG/4_1_cts.log | tail -1 | grep -q "fixed (FIRM) 9 buffers" \
  && grep -h "^CHIPTRUNK " $LG/4_1_cts.log | tail -1 | grep -q "NDR CLK2S (2x spacing)" \
  && grep -h "^CHIPTRUNK " $LG/4_1_cts.log | tail -1 | grep -q "repair_clock_inverters replaced by a no-op" \
  && grep -hq "^CHIPTRUNK_RCI" $LG/4_1_cts.log \
  && grep -hq "^CHIPTRUNK_POL OK" $LG/4_1_cts.log || stop "clock trunk (in CHIPTRUNK the core branch / glue tree are unequal, a glue group is missing, the 9 glue leaf drivers are not fixed, NDR not attached, polarity not all even, or repair_clock_inverters not replaced by a no-op / not called)"
cat > $G/ckdiag.tcl << 'TCL'
estimate_parasitics -placement
set_propagated_clock [get_clocks clk]
proc wsc {dly c args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return $m
}
proc wmin {a b} { if {$a eq "none"} { return $b }; if {$b eq "none"} { return $a }; return [expr {min($a, $b)}] }
set CO {}; foreach i [[ord::get_db_block] getInsts] { if {[[$i getMaster] getName] eq "npu_array"} { regexp {K\\?\[(\d+)\\?\]} [$i getName] -> k; lappend CO [list $k [$i getName]] } }
set CC {}; foreach c [lsort -integer -index 0 $CO] { lappend CC [get_cells [lindex $c 1]] }
# v2 grouping: G(k) = glue registers with K[k]. in the name (u_s2 / u_loc / u_r / u_m / u_cr / u_cm), GM = the rest (s1 / center). S2(k) = the u_s2 driving the core.
array set G {}; array set S2 {}; set GM {}; set ALLG {}
foreach c [all_registers -cells] {
  if {[get_property $c ref_name] eq "npu_array"} continue
  set fn [get_full_name $c]; lappend ALLG $c
  if {[regexp {K\\?\[(\d+)\\?\]\.} $fn -> k]} { lappend G($k) $c; if {[regexp {\.u_s2/} $fn]} { lappend S2($k) $c } } else { lappend GM $c }
}
puts "NGRP cores [llength $CC] glue [llength $ALLG] ([join [lmap k [lsort -integer [array names G]] {set x "G$k [llength $G($k)]"}] {, }], GM [llength $GM])"
foreach c {wc bc} { for {set k 0} {$k < [llength $CC]} {incr k} { puts "==ARR $c core$k=="; catch {report_checks -path_delay min -corner $c -from [lindex $CC $k] -format full_clock_expanded -digits 1} } }
foreach c {wc bc} {
  puts "GRP $c int [wsc max $c -from [get_clocks clk] -to [get_clocks clk]] [wsc min $c -from [get_clocks clk] -to [get_clocks clk]]"
  puts "GRP $c g2g [wsc max $c -from $ALLG -to $ALLG] [wsc min $c -from $ALLG -to $ALLG]"
  set s none; set h none; set s2 none; set h2 none
  for {set k 0} {$k < [llength $CC]} {incr k} {
    set a [wsc max $c -from $S2($k) -to [lindex $CC $k]]; set b [wsc min $c -from $S2($k) -to [lindex $CC $k]]
    puts "GRPK $c i2c $k $a $b"
    set s [wmin $s $a]; set h [wmin $h $b]
    set s2 [wmin $s2 [wsc max $c -from [lindex $CC $k] -to $G($k)]]; set h2 [wmin $h2 [wsc min $c -from [lindex $CC $k] -to $G($k)]]
  }
  puts "GRP $c i2c $s $h"; puts "GRP $c c2o $s2 $h2"
}
if {[catch {puts "SLEW [sta::max_slew_violation_count] [sta::max_capacitance_violation_count]"}]} { puts "SLEW none none" }
set nc 0; foreach i [[ord::get_db_block] getInsts] { if {[regexp {^clone.*(ctrunk|gtrunk)} [$i getName]]} { incr nc } }; puts "CLONETRUNK $nc"
set nd 0; set ndc 0; foreach n [[ord::get_db_block] getNets] { set r [$n getNonDefaultRule]; if {$r ne "NULL" && $r ne ""} { incr nd; if {[$n getSigType] eq "CLOCK"} { incr ndc } } }; puts "NDRNETS $nd $ndc"
puts "==CELLUSE=="; catch {report_cell_usage}; puts "==CELLEND=="
puts "==WORST=="
foreach c {wc bc} { catch {report_checks -path_delay [expr {$c eq "wc" ? "max" : "min"}] -corner $c -from [get_clocks clk] -to [get_clocks clk] -format full_clock_expanded -digits 1} }
puts "==END=="
TCL
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/ckdiag.tcl; exit' | $MK open_cts" > $G/ckdiag.txt 2>&1
grep -aE "^NGRP" $G/ckdiag.txt | sed 's/^/   /'
echo "== gate 4: after CTS (estimated parasitics; timing $([ "$GATE4T" = 1 ] && echo judged || echo reported only)): 8 core clk arrivals differ by <= $SKEWMAX ps; glue -> core / glue <-> glue / core -> glue (after multicycle / synchronizer exceptions) / internal: SS setup, FF hold >= $GATE ps?"
python3 - $G/ckdiag.txt $GATE $SKEWMAX $CHIP_GD $GATE4T << 'PY' || { echo "   failed -- worst paths:"; awk '/^==WORST==/{p=1} /^==END==/{p=0} p' $G/ckdiag.txt | grep -aE "^Startpoint|^Endpoint|slack \(" | sed 's/^/     /'; echo "   stopping here (details: $G/ckdiag.txt) <<<"; exit 1; }
import sys, re
t = open(sys.argv[1], errors="replace").read(); g, smax, gd = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); judge = sys.argv[5] == "1"
if not judge: print("   (timing numbers are estimated parasitics, reported only, not judged -- 12-11 measured the estimate per stage about 70% higher than global route; timing is judged at gate 5; structural checks still judged)")
# 36757018 measured per stage of "BUFx24 + 133 um": SS 84.9 ps, FF 58.4 ps (glue clock v2 uses this stage everywhere; one more serpentine GD stage = SS +84.9, FF +58.4)
DSS, DFF = 84.9, 58.4
arr = {}
for sec in re.split(r"^==ARR ", t, flags=re.M)[1:]:
    hd = sec.split("==", 1)[0].split(); c, k = hd[0], hd[1]
    m = re.findall(r"([-\d.]+)\s+[\^v]\s+\S*u_core/clk\b", sec.split("data arrival time", 1)[0])
    if m: arr[(c, k)] = float(m[0])
num = lambda x: None if x in (None, "none") else float(x)
grp = {(c, k): (num(a), num(b)) for c, k, a, b in re.findall(r"^GRP (\w+) (\w+) (\S+) (\S+)$", t, re.M)}
gk = {(c, int(k)): (num(a), num(b)) for c, k, a, b in re.findall(r"^GRPK (\w+) i2c (\d+) (\S+) (\S+)$", t, re.M)}
bad = 0
for c in ("wc", "bc"):
    a = [arr.get((c, f"core{k}")) for k in range(8)]
    if None in a: print(f"   {c}: core clk arrivals not fully read {a} <<<"); bad += 1; continue
    f = "" if max(a) - min(a) <= smax else "  <<<"; bad += bool(f)
    print(f"   {c}: core clk arrival {min(a):.0f} ~ {max(a):.0f} ps (diff {max(a) - min(a):.0f}, need <= {smax:.0f}){f}")
name = {"int": "internal (all)", "g2g": "glue <-> glue", "i2c": "glue s2 -> core", "c2o": "core -> glue (after exceptions)"}
fs = lambda x: "none" if x is None else f"{x:8.1f}"
for k in ("int", "g2g", "i2c", "c2o"):
    s = grp.get(("wc", k), (None, None))[0]; h = grp.get(("bc", k), (None, None))[1]
    f = "" if s is not None and h is not None and s >= g and h >= g else ("  <<<" if judge else "  (estimated, reported only)")
    bad += bool(f) and judge
    print(f"   {name[k]:16s} SS setup {fs(s)}  FF hold {fs(h)}{f}")
print("   glue s2 -> core, per core (SS setup / FF hold): " + "; ".join(f"{k} {fs(gk.get(('wc', k), (None,))[0]).strip()} / {fs(gk.get(('bc', k), (None, None))[1]).strip()}" for k in range(8)))
# balance computed for both corners together (v1's single-corner hint pointed the wrong way in 36757018): n more serpentine stages -> SS setup - 84.9 n, FF hold + 58.4 n
si, hi_ = grp.get(("wc", "i2c"), (None,))[0], grp.get(("bc", "i2c"), (None, None))[1]
if si is not None and hi_ is not None:
    n = round((si - hi_) / (DSS + DFF)); lo, hi = -hi_ / DFF, si / DSS
    print(f"   (two-corner balance) serpentine delay {n:+d} stages (CHIP_GD {gd} -> {gd + n}): expected SS setup {si - DSS * n:.0f}, FF hold {hi_ + DFF * n:.0f} ps;"
          f" range where both are >= 0: {lo:+.1f} ~ {hi:+.1f} stages{'' if lo <= hi else ' (none, window too small <<<)'}")
m = re.search(r"^SLEW (\S+) (\S+)$", t, re.M); print(f"   transition / capacitance violations (estimated): {m.group(1) if m else '?'} / {m.group(2) if m else '?'}")
m = re.search(r"^NDRNETS (\d+) (\d+)$", t, re.M); print(f"   nets with NDR: {m.group(1) if m else '?'} (of which clock {m.group(2) if m else '?'}; trunk + CTS -apply_ndr half)")
if not m or int(m.group(2)) < 20: print("   too few clock nets with NDR <<<"); bad += 1
cu = t.split("==CELLUSE==", 1)[-1].split("==CELLEND==", 1)[0] if "==CELLUSE==" in t else ""
for ln in cu.splitlines():
    if re.search(r"^\s*(Cell type report|Macro|Pad|Timing Repair Buffer|Buffer|Clock buffer|Clock inverter|Inverter|Sequential|Multi-Input|Tap cell|Endcap|Tie|Total|Clock gate)", ln): print("   " + ln.strip())
m = re.search(r"^CLONETRUNK (\d+)$", t, re.M); nc = int(m.group(1)) if m else -1
f = "" if nc == 0 else "  <<<"; bad += bool(f)
print(f"   clock-trunk clones (clone_*trunk*): {nc if nc >= 0 else 'not read'} (should be 0){f}")
sys.exit(1 if bad else 0)
PY
echo "   passed"
[ "$DRY" = 4 ] && { echo "== DRY=4 / RESUME=${RESUME:-none}: clock tree + gate 4 done, stopping here.  $(date)"; exit 0; }
fi

# ===================== third segment: routing (12-11) =====================
# timing measurement used by gates 5 / 6 (same grouping as gate 4): sourced in the caller's session
cat > $G/tchk.tcl << 'TCL'
if {[catch {source /gds/gdiag.tcl} e]} { puts "TCHK_ERR gdiag.tcl: $e" }
proc wsc {dly c args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return $m
}
proc wmin {a b} { if {$a eq "none"} { return $b }; if {$b eq "none"} { return $a }; return [expr {min($a, $b)}] }
proc tchk {tag} {
  set CO {}; foreach i [[ord::get_db_block] getInsts] { if {[[$i getMaster] getName] eq "npu_array"} { regexp {K\\?\[(\d+)\\?\]} [$i getName] -> k; lappend CO [list $k [$i getName]] } }
  set CC {}; foreach c [lsort -integer -index 0 $CO] { lappend CC [get_cells [lindex $c 1]] }
  array set G {}; array set S2 {}; set ALLG {}
  foreach c [all_registers -cells] {
    if {[get_property $c ref_name] eq "npu_array"} continue
    set fn [get_full_name $c]; lappend ALLG $c
    if {[regexp {K\\?\[(\d+)\\?\]\.} $fn -> k]} { lappend G($k) $c; if {[regexp {\.u_s2/} $fn]} { lappend S2($k) $c } }
  }
  foreach c {wc bc} {
    puts "$tag $c int [wsc max $c -from [get_clocks clk] -to [get_clocks clk]] [wsc min $c -from [get_clocks clk] -to [get_clocks clk]]"
    puts "$tag $c g2g [wsc max $c -from $ALLG -to $ALLG] [wsc min $c -from $ALLG -to $ALLG]"
    set s none; set h none; set s2 none; set h2 none
    for {set k 0} {$k < [llength $CC]} {incr k} {
      set s [wmin $s [wsc max $c -from $S2($k) -to [lindex $CC $k]]]; set h [wmin $h [wsc min $c -from $S2($k) -to [lindex $CC $k]]]
      set s2 [wmin $s2 [wsc max $c -from [lindex $CC $k] -to $G($k)]]; set h2 [wmin $h2 [wsc min $c -from [lindex $CC $k] -to $G($k)]]
    }
    puts "$tag $c i2c $s $h"; puts "$tag $c c2o $s2 $h2"
  }
  # v4: glue duty-cycle distortion (per group): clock arrival of the falling-edge s3 (DFFLQN) - half a cycle - clock arrival of the rising-edge s2 (p_*) in the same group
  foreach c {wc bc} {
    set out {}
    for {set k 0} {$k < [llength $CC]} {incr k} {
      set pr ""; set nr ""
      foreach r $S2($k) { set rn [get_property $r ref_name]; set fn [get_full_name $r]
        if {$pr eq "" && [string match "DFFH*" $rn] && [regexp {/p_} $fn]} { set pr $r }
        if {$nr eq "" && [string match "DFFL*" $rn]} { set nr $r } }
      if {$pr eq "" || $nr eq ""} { lappend out "$k none"; continue }
      # v7: read the launch clock-pin arrival from the full clock report (gd_rep / gd_parse of gdiag.tcl; measured readable in 37116155)
      set ar ""; set af ""
      catch {
        lassign [gd_parse [gd_rep -path_delay max -corner $c -from $pr -format full_clock_expanded -digits 1]] - - le1 - la1
        lassign [gd_parse [gd_rep -path_delay max -corner $c -from $nr -format full_clock_expanded -digits 1]] - - le2 - la2
        if {"none" ni [list $le1 $la1 $le2 $la2]} { set ar [expr {$la1 - $le1}]; set af [expr {$la2 - $le2}] }
      }
      if {$ar eq "" || $af eq ""} { lappend out "$k none"; continue }
      lappend out "$k [format %.1f [expr {$af - $ar}]]"
    }
    puts "$tag $c dcd [join $out {;}]"
  }
  puts "${tag}_WORST"
  foreach c {wc bc} { catch {report_checks -path_delay [expr {$c eq "wc" ? "max" : "min"}] -corner $c -from [get_clocks clk] -to [get_clocks clk] -format full_clock_expanded -digits 1} }
  puts "${tag}_END"
}
TCL
# judgment of gates 5 / 6 (SS setup, FF hold >= limit); arguments: file label limit
tgate() {
python3 - $1 $2 $3 ${4:-x} ${5:-x} ${6:-x} ${7:-x} ${8:-x} << 'PY'
import sys, re
t = open(sys.argv[1], errors="replace").read(); tag, g = sys.argv[2], float(sys.argv[3])
gis = g if sys.argv[4] == "x" else float(sys.argv[4]); gih = g if sys.argv[5] == "x" else float(sys.argv[5]); dmax = None if sys.argv[6] == "x" else float(sys.argv[6])
num = lambda x: None if x in (None, "none") else float(x)
grp = {(c, k): (num(a), num(b)) for c, k, a, b in re.findall(rf"^{tag} (\w+) (\w+) (\S+) (\S+)$", t, re.M)}
name = {"int": "internal (all)", "g2g": "glue <-> glue", "i2c": "glue s2 -> core", "c2o": "core -> glue (after exceptions)"}
fs = lambda x: "none" if x is None else f"{x:8.1f}"
bad = 0
gisf = g if len(sys.argv) <= 7 or sys.argv[7] == "x" else float(sys.argv[7]); gihf = g if len(sys.argv) <= 8 or sys.argv[8] == "x" else float(sys.argv[8])
for k in ("int", "g2g", "i2c", "c2o"):   # v7: 4 numbers per group (SS setup / SS hold / FF setup / FF hold)
    ss, sh = grp.get(("wc", k), (None, None)); fs_, fh = grp.get(("bc", k), (None, None))
    th = (gis, gih, gisf, gihf) if k == "i2c" else (g, g, g, g)
    vals = (ss, sh, fs_, fh)
    if k == "int":   # internal (all) = union of the other groups, reported only, not judged
        print(f"   {name[k]:16s} SS setup {fs(ss)}  SS hold {fs(sh)}  FF setup {fs(fs_)}  FF hold {fs(fh)}   (reported only)"); continue
    ok = all(v is not None and v >= t for v, t in zip(vals, th)); f = "" if ok else "  <<<"; bad += (not ok)
    print(f"   {name[k]:16s} SS setup {fs(ss)}  SS hold {fs(sh)}  FF setup {fs(fs_)}  FF hold {fs(fh)}{f}" + (f"   (limits {th[0]:.0f} / {th[1]:.0f} / {th[2]:.0f} / {th[3]:.0f})" if k == "i2c" else ""))
if dmax is not None:
    for c in ("wc", "bc"):
        m = re.search(rf"^{tag} {c} dcd (.*)$", t, re.M)
        if not m: print(f"   glue duty-cycle distortion {c}: not measured  <<<"); bad += 1; continue
        vals = [x.split() for x in m.group(1).split(";")]
        nums = [float(v[1]) for v in vals if len(v) == 2 and v[1] != "none"]
        worst = max(nums, key=abs) if nums else None
        f = "" if worst is not None and abs(worst) <= dmax and len(nums) == len(vals) else "  <<<"; bad += bool(f)
        print(f"   glue duty-cycle distortion {c} (falling-edge s3 - half cycle - rising-edge s2, per group): {m.group(1)}  max {fs(worst)} (need |x| <= {dmax:.0f}){f}")
w = t.split(f"{tag}_WORST", 1)[-1].split(f"{tag}_END", 1)[0] if f"{tag}_WORST" in t else ""
for ln in w.splitlines():
    if re.match(r"^(Startpoint|Endpoint|Corner):", ln) or "slack (" in ln: print("      " + ln.strip())
sys.exit(1 if bad else 0)
PY
}
if [ $RS -le 3 ]; then
echo "== 6) global routing (CUGR, $(echo "$ORFSVARS" | grep -q "SKIP_INCREMENTAL_REPAIR=1" && echo "without repair (ORFSVARS)" || echo "with ORFS post-route repair"))  $(date +%H:%M)"
echo 'source /gds/tchk.tcl; tchk GRTCHK; puts GRTCHK_DONE' > $G/grtchk.tcl
[ "$CHIP_DIAG" = 1 ] && echo 'source /gds/tchk.tcl; tchk GRTCHK; if {[catch {source /gds/gdiag.tcl; gdiag GDIAG} e]} { puts "GDIAG_ERR top level: $e" }; puts GRTCHK_DONE' > $G/grtchk.tcl
gdsum() { [ "$CHIP_DIAG" = 1 ] || return 0; echo "== gate 5 diagnosis (gdiag)"; python3 $G/gdsum.py $LG/5_1_grt.log $G || echo "   diagnosis summary script failed <<<"; }
GRTV="GLOBAL_ROUTE_USE_CUGR=1 GLOBAL_ROUTE_ARGS=-verbose POST_GLOBAL_ROUTE_TCL=/gds/grtchk.tcl"
GRTMODE="with repair"; echo "$ORFSVARS" | grep -q "SKIP_INCREMENTAL_REPAIR=1" && GRTMODE="without repair (ORFSVARS)"
if ! orfs "$GRTV grt"; then
  if grep -aqE "Signal 11|Segmentation fault|SIGSEGV|core dumped" $LG/5_1_grt*.log $G/2_orfs.txt 2>/dev/null; then
    echo "   5_1 segfault (local reroute) -> rerunning once with SKIP_INCREMENTAL_REPAIR=1 SKIP_ANTENNA_REPAIR=1  $(date +%H:%M)"
    grep -aE "Signal 11|Segmentation|end_incremental|start_incremental" $LG/5_1_grt*.log 2>/dev/null | tail -3 | sed 's/^/      /'
    rm -f $S/5_* $LG/5_*
    GRTMODE="without repair (after segfault)"
    orfs "$GRTV SKIP_INCREMENTAL_REPAIR=1 SKIP_ANTENNA_REPAIR=1 grt" || stop "global routing (failed even without repair)"
  else
    grep -aE "GRT-0|congestion|overflow|Error|ERROR" $LG/5_1_grt*.log 2>/dev/null | tail -12 | sed 's/^/      /'
    stop "global routing"
  fi
fi
grep -aE "GRT-0(096|097|018|116|119|228)|Total.*[Oo]verflow|Final congestion|RSZ-0032|RSZ-0038|RSZ-0039|ANT-" $LG/5_1_grt.log | tail -14 | sed 's/^/   /'
memrep
grep -aq "^GRTCHK_DONE" $LG/5_1_grt.log || stop "global routing (gate-5 hook grtchk.tcl did not run)"
echo "== gate 5: after global routing ($GRTMODE, global-route parasitics): internal / glue <-> glue / core -> glue >= $GATE5 ps; glue -> core setup SS >= $GATE5IS / FF >= $GATE5ISF, hold SS >= $GATE5IH / FF >= $GATE5IHF (all 4 numbers judged); glue duty-cycle distortion <= $DCDMAX?"
tgate $LG/5_1_grt.log GRTCHK $GATE5 $GATE5IS $GATE5IH $DCDMAX $GATE5ISF $GATE5IHF || { gdsum; echo "   stopping here -- look at timing before detailed routing (details: $LG/5_1_grt.log) <<<"; exit 1; }
echo "   passed"; gdsum
[ "$DRY" = 5 ] && { echo "== DRY=5: global routing + gate 5 done, stopping here.  $(date)"; exit 0; }
fi
if [ $RS -le 4 ]; then
echo "== 7) detailed routing (ORFS detail_route.tcl without have_routes; antennas only counted first)  $(date +%H:%M)"
apptainer exec --cleanenv $SIF cat /OpenROAD-flow-scripts/flow/scripts/detail_route.tcl > $G/detail_route_orig.tcl
python3 - $G/detail_route_orig.tcl $G/detail_route_nohr.tcl << 'PY' || { echo "   the have_routes block was not found in detail_route.tcl (ORFS version changed?) <<<"; exit 1; }
import sys, re
s = open(sys.argv[1]).read()
s2, n = re.subn(r"if \{ !\[grt::have_routes\] \} \{.*?\n\}\n", "# (npu chip 12-11) removed grt::have_routes: after reading the odb it rebuilds the global-route structures, +115 ~ 140 GB for the chip\n", s, count=1, flags=re.S)
if n != 1 or "have_routes" in s2.replace("removed grt::have_routes", ""): sys.exit(1)
open(sys.argv[2], "w").write(s2)
print(f"   detail_route.tcl: have_routes check removed ({len(s.splitlines())} -> {len(s2.splitlines())} lines)")
PY
DRTV="SKIP_ANTENNA_REPAIR_POST_DRT=1"
apptainer exec --cleanenv -B $G:/gds -B $G/detail_route_nohr.tcl:/OpenROAD-flow-scripts/flow/scripts/detail_route.tcl --pwd /gds $SIF bash -c "$ORFS0 && grep -c have_routes flow/scripts/detail_route.tcl; $MK $ORFSVARS $DRTV do-5_2_route" >> $G/2_orfs.txt 2>&1 || stop "detailed routing"
grep -aE "DRT-0199|Number of violations|unrouted|Found .* net violations|Found .* pin violations|antenna" $LG/5_2_route.log | tail -8 | sed 's/^/   /'
memrep
echo "== gate 6: after detailed routing 0 DRC violations, no unrouted nets; antenna violation count (reported only for now)?"
NV=$(grep -aoE "Number of violations = [0-9]+" $LG/5_2_route.log | tail -1 | grep -oE "[0-9]+$")
NA=$(grep -aoE "Found [0-9]+ net violations" $G/orfs/reports/asap7/$NICK/base/drt_antennas.log $LG/5_2_route.log 2>/dev/null | tail -1 | grep -oE "[0-9]+")
echo "   DRC violations ${NV:-not read}; antenna violations (nets) ${NA:-not read}"
[ "${NV:-x}" = 0 ] && ! grep -aq "Design has unrouted nets" $LG/5_2_route.log || { echo "   stopping here (details: $LG/5_2_route.log, $G/orfs/reports/asap7/$NICK/base/5_route_drc.rpt) <<<"; exit 1; }
echo "   passed"
[ "$DRY" = 6 ] && { echo "== DRY=6: detailed routing + gate 6 done, stopping here.  $(date)"; exit 0; }
fi
echo "== 8) fill (ORFS fillcell)  $(date +%H:%M)"
orfs "do-5_3_fillcell do-5_route do-5_route.sdc" || stop "fill"
grep -aE "DPL-|FLW-|Placement violations|filler" $LG/5_3_fillcell.log | tail -5 | sed 's/^/   /'
memrep
[ -s $S/5_route.odb ] || { echo "   no 5_route.odb <<<"; exit 1; }
echo "== DRY=$DRY: routing + fill done (5_route.odb), stopping here (signoff / hold ECO / finishing are next).  $(date)"
