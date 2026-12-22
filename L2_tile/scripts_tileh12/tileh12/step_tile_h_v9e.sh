#!/bin/bash
#SBATCH -J npu_tileh
#SBATCH -p day
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 23:59:00
#SBATCH -o logs/npu/tileh_%j.txt
# hierarchical tile: npu_tile (v5 RTL) = final hard block gemm_top5 (abstract: LEF + SS / FF .lib, as a fixed macro) + chain registers / local copies / decode / credits (about 4966 bits).
#   Industry practice: the final hard block is reused as is; the level above only implements the logic outside it. The hard block sits at the center of the tile with channels (MX / MY um) around it for registers and buffers.
#   Clock: the hard-block .lib has min / max_clock_tree_path (internal clock tree 1.2 ~ 1.6 ns); the tile clock tree is balanced against it, so the chain registers' clocks are also about 1.4 ns late.
#     Round-24 port checks: with a chain-register clock latency of about 1400 ps, hard-block inputs / outputs have margin at both 700 and 800 MHz.
#   Power: the hard block (round 25) has its power pins on M7 (vertical), and M1 ~ M7 are obstructions in the abstract -> the tile crosses the hard block with M8 horizontal stripes and a macro grid drops vias at the M7 / M8 crossings;
#     the channels follow the platform (M1 / M2 along rows, M5 / M6 stripes) + M7 / M8. Tile power pins are on M8 (for the whole chip).
#   Constraints: period PER (default 1429 = 700 MHz); I/O referenced to vclk, vclk latency = TLAT (default 1400 = chain-register clock latency);
#     adjacent tiles split the budget: external setup EXTMAX (default PER / 2), external hold EXTMIN (default 0) -> >= 0 on each side means >= 0 between tiles.
#   Multi-corner: optimize / repair at SS (wc) + FF (bc), hold repair margin HM ps (default 20). Finally our own signoff STA: setup at SS, hold at FF, plus margin at 800 MHz.
#   Gates: 0 Yosys recognizes the hard block / libraries are SS + FF  1 about 4966 flip-flops after synthesis  2 power grid connected after floorplan (incl. hard block)  3 pins aligned in pairs  4 DRC / antenna / STA
#   h2 (h1 after CTS chain-register clock 5.7 ns, should be about 1.4 ~ 1.7 ns): root cause = clock nets must cross / go around the hard block (no buffers over it), estimated and routed with the default clock-wire RC
#     (about M3, 21 ohm/um), so an 800 um unbuffered segment is about 1 ns; the first stages of the clock tree are 0.9 ~ 1.1 ns each.
#     Industry practice: clock trunks crossing macros use top-level thick metal. Here: clock-wire RC estimated on layer CLKL (default M8, 8.4 ohm/um, about 1/3.5), and global routing puts clocks only on CLKL and above.
#     Gate 4 (after CTS): clock skew including the hard block's internal latency <= CKSKEW (default 600 ps), latest chain register <= 3000 ps; otherwise stop, no routing.
#   h3 (h2 clock skew 1.7 ns): diagnosis = placement scattered the chain registers all around the hard block (hundreds in each of the top and bottom channels), so the clock tree wraps around and the chains detour.
#     Change: before global placement (PRE_GLOBAL_PLACE_TCL = chainplace.tcl), u_dq / uq and u_dm / u_um are fixed in the left/right channels (by direction), crossing the hard block once per cycle.
#     Gate 3b: bits placed on the dn / up chains.
#   h4 (h3 after fixing chain registers in the left/right channels skew still 1.6 ns): inferred that the clock-tree root is set at the center of all sinks = the center of the hard block, gets moved to one side, left/right asymmetric.
#     Change: before CTS (PRE_CTS_TCL, clktrunk.tcl) a symmetric trunk is built by hand: clk -> [TDLY delay stages] -> root (center of the top channel) -> left / right trunks (top channel corners)
#     -> clk_L / clk_R each serve half of the registers, CTS builds the subtrees. Gate 4 also prints clock arrival for a few registers each on the left / right / top / bottom and for the hard-block clk.
#   h5 (h4 left/right now symmetric: left / right channel 1350 ~ 1384 ps; but top channel 2292 ps): trunk split into four groups (one clock net each for the left / right / top / bottom channel).
#   h6 (h5 after routing: register clocks overall about 0.7 ~ 0.8 ns later than after CTS, the hard block did not follow -> tile internal 379 MHz): 76% of the clock wiring is already on M8 / M9,
#     so it is not a layer problem. Inferred: to match the hard block's internal latency, CTS chained about 29 delay buffers on the register side + about 10 trunk stages, each needing vias from M1 to M9;
#     this part (vias + pins) is missing from the estimate, each stage gains about 20 ps after routing, and the longer the chain the larger the error. Change: CTSA="... -no_insertion_delay" so CTS no longer
#     chains delay automatically; a few large hand-placed TDLY delay stages do the balancing, and TDLY is adjusted after routing from measurements.
#   h6 (h5 after routing: chain registers 2.15 ns later than the hard-block clk pin, window about 1.4 ~ 1.9 ns; the excess is mainly in two long clock segments, because the tile clk is at the center of the top edge
#     and the hard-block clk pin is on the bottom edge at x = 122): the tile clk pin moved to the bottom edge, facing the hard-block clk pin (CLKPOS=macro); the trunk root sits next to it.
#     Gate 4 changed to per-path: after CTS (estimated parasitics) internal SS setup / FF hold and cross-tile pairs all >= GATE (default -300 ps).
#   h7: tile RTL v6 (dn_in only into u_dq; local decode / copies from dq). When gate 4 fails, prints start / end / slack of the worst path of each group.
#   v7: RTL v7 (u_dq duplicated as u_dql; upstream select registered once first); signal-wire RC also estimated as M8 (SIGRC=1); DERATE=x controls how much delay CTS adds to match the hard block.
#   v9e: top / bottom channels widened (MY, 70 um this round): v9d cut across the middle of the tile, each 30 um channel had ~1400 horizontal wires, while only ~500 top-level (M6 / M8) horizontal tracks
#     were usable and the rest were pushed to M2 / M4 -> slow crossing chains + poor transitions; the congested global-route cells are all at y ~ 819 / 4 ~ 35 um. plan.tcl spreads the top / bottom channel lanes over the channel height.
#   v9d: global routing assigns layers by resistance (GRRA, default -resistance_aware -res_aware_nets_percentage 100; smoke16: before repair internal -1031 -> -114, no overflow);
#     repeater spacing PLNS 200 -> 150 um (v9c after routing had 1740 transition violations on planned chains, ~60% of these wires on M2 ~ M5;
#     with M2 / M3 resistance ~32 ohm/um, BUFx12f driving 200 um is about 350 ps, over the limit; 150 um is about 205 ps).
#   v9c: repair keeps a setup margin SETUP_SLACK_MARGIN = SSM (default 100 ps): v9b after CTS internal +0.2 / into+out of the hard block +2, repair stopped at 0;
#     a 5 ~ 10% shift of the post-route register clock (~1.7 ns SS) makes one side into / out of the hard block negative. One-sided I/O setup is all positive (dn_in +41 smallest), so no false violations are chased.
#     After CTS the transition gate passes with SLEWGATE=20 (the 11 in v9b appear after CTS and are repaired by repair_design after global routing; signoff still requires 0).
#   v9b: legalize before planning (v9 planned only 1767 / prototype 4596); the whole clock trunk is built by hand in the bottom channel (clktrunk.tcl), CTS builds leaves only (-clk_nets);
#     registers driving the hard block's top-edge pins are moved to the top-left / top-right corners (chainplace), so the top channel no longer has a clock branch; register clocks are aligned to the hard-block window by the shared delay TDLY, MDN default 0;
#     the global-routing step also uses calibrated RC (via the PRE hook found).
#   v9: (A) long connections crossing / going around the hard block get repeaters planned along the channels before buffering (plan.tcl, PRE_RESIZE_TCL; BUFx12f / 200 um, wires between repeaters dont_touch);
#     (B) sel_ro / sel_ow fixed in the right channel; (C) MDN stages of BUFx2 chained on the hard-block clk branch (mdly.tcl) so the register clocks fall within the hard-block port window.
#     Gate 4 prints setup / hold into / out of the hard block and the suggested MDN; ckdiag measures the hard-block clk pin from paths starting at u (the old method counted one extra period).
#   v8: parasitic estimation calibrated against the measured post-route SPEF of tilev7f (rccal.tcl; the platform's M8 / M9 capacitance is only half of measured -> clock ~1 ns late, 3053 transition violations);
#     buffering / CTS keep a transition / capacitance margin of SLM %; gate 4 adds transition / capacitance and shows pair hold; signoff adds transition / capacitance.
#   v7b: tile I/O hold set as false_path (in v7 false I/O hold violations blew the hold-repair buffer limit); signoff STA reads constraint_sta.sdc without it to compute pairs.
#   With DRY=2, SKIP_CTS_REPAIR_TIMING=1 is set: the dry test only looks at raw post-CTS clocks / paths without timing repair (repair happens in the full job).
#   Usage: DRY=1 sbatch step_tile_h.sh   (dry test: up to floorplan + power check, about 15 minutes)
#         DRY=2 sbatch step_tile_h.sh   (dry test: up to the clock tree + clock checks, about 30 minutes)
#         sbatch step_tile_h.sh         (everything)        optional ABS=<abstract dir> PER= TLAT= EXTMAX= EXTMIN= MX= MY= HM= OUT=
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif; NC=${SLURM_CPUS_PER_TASK:-16}; SCR=${SCR:-/scratch/$USER}; CH=$(readlink -f $NPU/chip3)
D=${SRCDIR:-$NPU/jobs/tileh}; A=${ABS:-$SCR/abs_pdn25}; G=${OUT:-$SCR/tileh}; GR=$CH/syn/$(basename $G)_res
PER=${PER:-1429}; TLAT=${TLAT:-1400}; EXTMAX=${EXTMAX:-$((PER / 2))}; EXTMIN=${EXTMIN:-0}; MX=${MX:-30}; MY=${MY:-30}; HM=${HM:-20}; DRY=${DRY:-0}; CLKL=${CLKL:-M8}; CKSKEW=${CKSKEW:-600}; GATE=${GATE:--300}; CLKPOS=${CLKPOS:-macro}; TDLY=${TDLY:-18}; SPLIT=${SPLIT:-1}; CTSA=${CTSA:-}; DERATE=${DERATE:-}; SIGRC=${SIGRC:-1}; FFEXP=${FFEXP:-6233}; RCCAL=${RCCAL:-1}; SLM=${SLM:-20}; SLEWGATE=${SLEWGATE:-0}; PLAN=${PLAN:-1}; PLNS=${PLNS:-150}; GRRA=${GRRA:--resistance_aware -res_aware_nets_percentage 100}; PLNMIN=${PLNMIN:-300}; PLNBUF=${PLNBUF:-BUFx12f_ASAP7_75t_R}; MDN=${MDN:-0}; SSM=${SSM:-100}; PLNEXP=${PLNEXP:-2500}; MDC=${MDC:-BUFx2_ASAP7_75t_R}
NICK=npu_tile; R=$G/orfs/reports/asap7/$NICK/base; S=$G/orfs/results/asap7/$NICK/base; LG=$G/orfs/logs/asap7/$NICK/base
echo "start $(date)  node $(hostname)  CPU $NC  abstract $A -> $G  period $PER ps, TLAT $TLAT, external setup $EXTMAX / hold $EXTMIN, channels $MX x $MY um, hold margin $HM, DRY=$DRY"
for f in $A/gemm_top5.lef $A/gemm_top5_ss.lib $A/gemm_top5_ff.lib $D/npu_tile.v $D/tile_pins.py $D/hier_ff.py $D/chainplace.tcl $D/clktrunk.tcl $D/rccal.tcl $D/plan.tcl $D/mdly.tcl; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
grep -q "hold_rising" $A/gemm_top5_ff.lib && grep -q "max_clock_tree_path" $A/gemm_top5_ss.lib || { echo "the abstract .lib has no hold arcs / clock-tree latency <<<"; exit 1; }
awk '/^ *PIN /{p=$2} /^ *OBS/{p=""} /^ *END /{if($2==p)p=""} /USE (POWER|GROUND)/{u[p]=1} /LAYER M7/ && (p in u){f=1} END{exit !f}' $A/gemm_top5.lef || { echo "power pins in the abstract LEF are not on M7 (the round-25 abstract must be used) <<<"; exit 1; }
rm -rf $G; mkdir -p $G/macro; cp $D/npu_tile.v $G/; sed "s/15\.0 \* \$u/$(python3 -c "print($MX/2)") * \$u/g" $D/chainplace.tcl > $G/chainplace.tcl; cp $A/gemm_top5.lef $A/gemm_top5_ss.lib $A/gemm_top5_ff.lib $G/macro/; cp $D/rccal.tcl $D/plan.tcl $D/mdly.tcl $G/
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
orfs() { apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK $1" >> $G/2_orfs.txt 2>&1; }
ortcl() { apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && openroad -no_splash -exit $1" > $2 2>&1; }
stop() { echo "!! $1 did not finish, last 40 lines of ORFS:"; tail -40 $G/2_orfs.txt | sed 's/^/      /'; exit 1; }

echo "== 1) size, hard-block placement, pins, config, power grid, constraints"
BW=$(grep -m1 -E '^\s*SIZE' $G/macro/gemm_top5.lef | awk '{print $2}'); BH=$(grep -m1 -E '^\s*SIZE' $G/macro/gemm_top5.lef | awk '{print $4}')
CX=$(python3 - $G/macro/gemm_top5.lef $CLKPOS << 'PY'
import sys, re
if sys.argv[2] != "macro": sys.exit(0)
t = open(sys.argv[1]).read(); m = re.search(r"^\s*PIN clk\b.*?RECT\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", t, re.M | re.S)
print((float(m.group(1)) + float(m.group(3))) / 2 if m and float(m.group(2)) < 5 else "")
PY
)
echo "   hard-block clk pin x = ${CX:-not on the bottom edge, tile clk at the center of the top edge}"
python3 $D/tile_pins.py "$BW" "$BH" "$MX" "$MY" "$G" $CX || { echo "pin / size script failed <<<"; exit 1; }
read W H < $G/area.txt
cat > $G/config.mk << CFG
# hierarchical tile: final hard block (abstract) + logic outside the block. Multi-corner SS + FF.
export DESIGN_NAME     = npu_tile
export DESIGN_NICKNAME = $NICK
export PLATFORM        = asap7
export VERILOG_FILES   = /gds/npu_tile.v
export SDC_FILE        = /gds/constraint.sdc
export ADDITIONAL_LEFS = /gds/macro/gemm_top5.lef
export ADDITIONAL_LIBS = /gds/macro/gemm_top5_ss.lib
export CORNER  = WC
export CORNERS = wc bc
export WC_LIB_FILES = \$(WC_NLDM_LIB_FILES) /gds/macro/gemm_top5_ss.lib
export BC_LIB_FILES = \$(BC_NLDM_LIB_FILES) /gds/macro/gemm_top5_ff.lib
export DIE_AREA  = 0 0 $W $H
export CORE_AREA = 2 2 $(python3 -c "print(round($W-2,3), round($H-2,3))")
export MACRO_PLACEMENT_TCL = /gds/macro_place.tcl
export IO_CONSTRAINTS = /gds/io_pins.tcl
export PDN_TCL = /gds/pdn_tile.tcl
export PRE_GLOBAL_PLACE_TCL = /gds/chainplace.tcl
$( [ "$SIGRC" = 1 ] && printf "export PRE_RESIZE_TCL = /gds/%s\nexport PRE_DETAIL_PLACE_TCL = /gds/sigrc.tcl\n" $( [ "$PLAN" = 1 ] && echo resize_hook.tcl || echo sigrc.tcl ) )
export MAX_ROUTING_LAYER = M9
export PLACE_DENSITY   = 0.50
export TNS_END_PERCENT = 100
export HOLD_SLACK_MARGIN = $HM
export SETUP_SLACK_MARGIN = $SSM
export SLEW_MARGIN = $SLM
export CAP_MARGIN = $SLM
$( [ "$DRY" = 2 ] && printf "# DRY=2 (clock tree only): no timing repair after CTS, to see the raw clock and paths; avoids hold repair hitting the buffer limit and stopping midway with no numbers\nexport SKIP_CTS_REPAIR_TIMING = 1\n" )
export ROUTING_LAYER_ADJUSTMENT = 0.25
export GDS_ALLOW_EMPTY = gemm_top5
export GLOBAL_ROUTE_ARGS = -congestion_iterations 5 -congestion_report_iter_step 5 -verbose -allow_congestion $GRRA
CFG
cat > $G/pdn_tile.tcl << 'PDN'
# tile power grid: the platform's standard-cell part (M1 / M2 along rows, M5 / M6 stripes) + M7 / M8 stripes; the hard block (power pins on M7) gets vias at the M7 / M8 crossings via a macro grid.
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDD$} -power
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDDPE$}
add_global_connection -net {VDD} -inst_pattern {.*} -pin_pattern {^VDDCE$}
add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {^VSS$} -ground
add_global_connection -net {VSS} -inst_pattern {.*} -pin_pattern {^VSSE$}
global_connect
set_voltage_domain -name {CORE} -power {VDD} -ground {VSS}
define_pdn_grid -name {top} -voltage_domains {CORE} -pins {M8}
add_pdn_stripe -grid {top} -layer {M1} -width {0.018} -pitch {0.54} -offset {0} -followpins
add_pdn_stripe -grid {top} -layer {M2} -width {0.018} -pitch {0.54} -offset {0} -followpins
add_pdn_stripe -grid {top} -layer {M5} -width {0.12} -spacing {0.072} -pitch {10.8} -offset {0.300}
add_pdn_stripe -grid {top} -layer {M6} -width {0.288} -spacing {0.096} -pitch {10.8} -offset {0.513}
add_pdn_stripe -grid {top} -layer {M7} -width {0.288} -spacing {0.096} -pitch {21.6} -offset {1.0}
add_pdn_stripe -grid {top} -layer {M8} -width {0.48} -spacing {0.096} -pitch {21.6} -offset {2.0}
add_pdn_connect -grid {top} -layers {M1 M2}
add_pdn_connect -grid {top} -layers {M2 M5}
add_pdn_connect -grid {top} -layers {M5 M6}
add_pdn_connect -grid {top} -layers {M6 M7}
add_pdn_connect -grid {top} -layers {M7 M8}
define_pdn_grid -macro -name {blk} -instances {u} -voltage_domains {CORE} -halo {2.0 2.0 2.0 2.0}
add_pdn_connect -grid {blk} -layers {M7 M8}
PDN
cat > $G/constraint.sdc << SDC
# hierarchical tile: period $PER ps. I/O referenced to vclk; vclk latency = clock latency of the chain registers (TLAT = $TLAT ps; about this much after the clock tree is balanced to the hard-block insertion delay).
#   Adjacent tiles are the same design, so the budget is split between the two sides: external setup $EXTMAX ps, external hold $EXTMIN ps (>= 0 on each side means >= 0 between tiles).
current_design npu_tile
create_clock -name clk -period $PER [get_ports clk]
create_clock -name vclk -period $PER
set_clock_latency $TLAT [get_clocks vclk]
set_clock_latency $TLAT [get_clocks clk]
set_input_delay  -max $EXTMAX -clock vclk [all_inputs -no_clocks]
set_input_delay  -min $EXTMIN -clock vclk [all_inputs -no_clocks]
set_output_delay -max $EXTMAX -clock vclk [all_outputs]
set_output_delay -min $EXTMIN -clock vclk [all_outputs]
set_false_path -from [get_ports {tile_id[*]}]
SDC
# v7b: tile I/O hold is not repaired by ORFS (same as the hard block). The external clock latency is fixed at TLAT, while the real clock of the tile registers varies by corner (FF about 1.8 / SS about 2.7 ns),
#   so I/O hold is bound to be a false violation in some corner; in v7, once signal wires were estimated as M8, ORFS treated them as repairable, inserted 9581 buffers, hit the limit (RSZ-0060) and stopped.
#   Cross-tile hold is checked by signoff STA as an "output + input" pair (adjacent tiles, same corner, independent of TLAT): signoff STA reads constraint_sta.sdc (without these two lines).
cp $G/constraint.sdc $G/constraint_sta.sdc
printf '# v7b: I/O hold is not repaired by ORFS (cross-tile hold is checked as pairs in signoff STA)\nset_false_path -hold -from [all_inputs -no_clocks]\nset_false_path -hold -to [all_outputs]\n' >> $G/constraint.sdc

echo "== gate 0: can Yosys recognize the hard block from its .lib and match npu_tile's connections; are the ORFS libraries of both corners = standard cells + the hard block's .lib of that corner?"
printf 'read_liberty -lib /gds/macro/gemm_top5_ss.lib\nread_verilog /gds/npu_tile.v\nhierarchy -check -top npu_tile\nstat\n' > $G/chk.ys
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && yosys -q -s /gds/chk.ys -l /gds/chk.txt" > /dev/null 2>&1
if grep -qiE "^ERROR|error:" $G/chk.txt || ! grep -q "gemm_top5" $G/chk.txt; then echo "   Yosys failed:"; grep -iE "error" $G/chk.txt | head -5 | sed 's/^/      /'; exit 1; fi
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK print-WC_LIB_FILES print-BC_LIB_FILES print-CORNERS" > $G/libs.txt 2>&1
WCL=$(grep -E "^WC_LIB_FILES" $G/libs.txt | sed -E 's/^WC_LIB_FILES *[:=]+ *//'); BCL=$(grep -E "^BC_LIB_FILES" $G/libs.txt | sed -E 's/^BC_LIB_FILES *[:=]+ *//')
echo "$WCL" | grep -q "gemm_top5_ss.lib" && echo "$WCL" | grep -q "_SS_" && ! echo "$WCL" | grep -qE "_(FF|TT)_" || { echo "   SS corner libraries wrong: $WCL <<<"; exit 1; }
echo "$BCL" | grep -q "gemm_top5_ff.lib" && echo "$BCL" | grep -q "_FF_" && ! echo "$BCL" | grep -qE "_(SS|TT)_" || { echo "   FF corner libraries wrong: $BCL <<<"; exit 1; }
echo "   passed (SS $(echo $WCL | wc -w) libraries, FF $(echo $BCL | wc -w) libraries)"

echo "== gate 0c: clock nets moved to layer $CLKL (RC estimation + global routing layers). This ORFS version has no SET_RC_TCL, so a pre-CTS hook + routing-layer settings are used"
FS=/OpenROAD-flow-scripts/flow/scripts
apptainer exec --cleanenv $SIF bash -c "grep -nE 'source_step_tcl|setRC|set_wire_rc' $FS/cts.tcl $FS/load.tcl 2>/dev/null; echo ---; grep -rlE 'MIN_CLK_ROUTING_LAYER' $FS 2>/dev/null; echo ---; grep -rnE 'FASTROUTE_TCL' $FS /OpenROAD-flow-scripts/flow/Makefile /OpenROAD-flow-scripts/flow/platforms/asap7/config.mk 2>/dev/null | head -5" > $G/hooks.txt 2>&1
sed 's/^/   | /' $G/hooks.txt | head -20
ok=1
# (1) clock-net RC: cts.tcl has "source_step_tcl PRE CTS" -> the file named by environment variable PRE_CTS_TCL runs before CTS
if grep -qE "cts.tcl.*source_step_tcl +PRE +CTS" $G/hooks.txt; then
  if [ "$RCCAL" = 1 ]; then
    # v8: clock / signal wire RC and per-layer RC of M6 ~ M9 all use measured calibrated values (rccal.tcl)
    printf '# tile v8: clock wire RC uses calibrated values\nsource /gds/rccal.tcl\n' > $G/clkrc.tcl
    printf '# tile v8: signal wire RC uses calibrated values\nsource /gds/rccal.tcl\nputs "SIGRC rccal"\n' > $G/sigrc.tcl
  else
  printf '# tile h2: the clock trunk crosses the hard block on top-level thick metal; clock wire RC estimated as %s (used by CTS and later estimates)\nset_wire_rc -clock -layer %s\nputs "CLKRC set_wire_rc -clock -layer %s"\n' $CLKL $CLKL $CLKL > $G/clkrc.tcl
  # v7: signal wires are also estimated on layer CLKL (wires crossing the hard block can only use M8 / M9; the default lower-layer estimate makes placement buffering insert buffers for them haphazardly). The global-routing step recomputes with the real layers.
  printf '# tile v7: signal wire RC estimated as %s (placement / buffering / detailed placement / CTS)\nset_wire_rc -signal -layer %s\nputs "SIGRC set_wire_rc -signal -layer %s"\n' $CLKL $CLKL $CLKL > $G/sigrc.tcl
  fi
  if [ "$SIGRC" = 1 ] && [ "$RCCAL" != 1 ]; then cat $G/sigrc.tcl >> $G/clkrc.tcl; fi
  if [ "$SIGRC" = 1 ]; then sed -i "1i source /gds/sigrc.tcl" $G/chainplace.tcl; echo "   signal wire RC: in the placement / buffering / detailed-placement / CTS hooks -> set_wire_rc -signal -layer $CLKL"; fi
  if [ "$SPLIT" = 1 ]; then sed "s/set TDLY 0 /set TDLY $TDLY /; s/15\.0 \* \$u/$(python3 -c "print($MX/2)") * \$u/g" $D/clktrunk.tcl > $G/clktrunk.tcl; echo "source /gds/clktrunk.tcl" >> $G/clkrc.tcl; printf 'source /gds/mdly.tcl\nmacro_clk_delay %s %s\n' $MDN $MDC >> $G/clkrc.tcl; echo "   hard-block clk branch: $MDN stages $MDC"; fi
  printf 'source /gds/sigrc.tcl\nsource /gds/plan.tcl\nplan_run %s %s %s\n' $PLNS $PLNMIN $PLNBUF > $G/resize_hook.tcl
  [ "$PLAN" = 1 ] && echo "   repeater planning: before buffering (PRE_RESIZE_TCL) plan_run $PLNS um / minimum $PLNMIN um / $PLNBUF"
  echo "export PRE_CTS_TCL = /gds/clkrc.tcl" >> $G/config.mk; echo "   clock wire RC: pre-CTS hook PRE_CTS_TCL -> set_wire_rc -clock -layer $CLKL"
else echo "   cts.tcl has no PRE CTS hook <<<"; ok=0; fi
# (2) clock routing layers: prefer MIN_CLK_ROUTING_LAYER; otherwise our own FASTROUTE_TCL (the platform's + set_routing_layers -clock)
if awk '/^---/{n++} n==1 && /\.tcl/' $G/hooks.txt | grep -q .; then
  echo "export MIN_CLK_ROUTING_LAYER = $CLKL" >> $G/config.mk; echo "   clock routing layers: MIN_CLK_ROUTING_LAYER = $CLKL"
elif grep -q "FASTROUTE_TCL" $G/hooks.txt; then
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && $MK print-FASTROUTE_TCL" > $G/frt.txt 2>&1
  FT=$(grep -E "^FASTROUTE_TCL" $G/frt.txt | sed -E 's/^FASTROUTE_TCL *[:=]+ *//; s#\$\{FLOW_HOME\}|\$\(FLOW_HOME\)#/OpenROAD-flow-scripts/flow#g')
  apptainer exec --cleanenv $SIF cat "$FT" > $G/fastroute_platform.tcl 2>/dev/null
  if [ -s $G/fastroute_platform.tcl ]; then
    { cat $G/fastroute_platform.tcl; printf '\n# tile h2: clock nets only on %s and above (crossing the hard block)\nset_routing_layers -clock %s-M9\n' $CLKL $CLKL
      [ "$RCCAL" = 1 ] && printf '# tile v8: estimates after global routing (with real layers) also use the calibrated per-layer RC\nsource /gds/rccal.tcl\n'; } > $G/fastroute_tile.tcl
    echo "export FASTROUTE_TCL = /gds/fastroute_tile.tcl" >> $G/config.mk; echo "   clock routing layers: our own FASTROUTE_TCL (platform $FT + set_routing_layers -clock $CLKL-M9)"
  else echo "   cannot read the platform FASTROUTE_TCL ($FT) <<<"; ok=0; fi
else echo "   ORFS has neither MIN_CLK_ROUTING_LAYER nor FASTROUTE_TCL <<<"; ok=0; fi
# (2b) v9b: the PRE hook of the global-routing step (if any) also sets the calibrated RC; v9 assumed FASTROUTE_TCL runs at global routing, but it actually runs in floorplan (floorplan.tcl)
GRS=$(apptainer exec --cleanenv $SIF bash -c "grep -oE 'source_step_tcl +PRE +[A-Z_]+' $FS/global_route.tcl 2>/dev/null | head -1" | awk '{print $3}')
if [ -n "$GRS" ] && [ "$RCCAL" = 1 ]; then echo "export PRE_${GRS}_TCL = /gds/sigrc.tcl" >> $G/config.mk; echo "   global routing: PRE_${GRS}_TCL -> calibrated RC"; else echo "   no PRE hook for global routing (${GRS:-none}); estimates after global routing use the platform RC <<<"; fi
# v7: DERATE = fraction of the delay buffers CTS adds to match the hard block's internal latency (1 = full, 0 = none). ORFS default arguments are -sink_clustering_enable -repair_clock_nets
[ -n "$DERATE" ] && CTSA="-sink_clustering_enable -repair_clock_nets -delay_buffer_derate $DERATE"
# v9b: the trunk is hand-built; CTS builds trees only under the three leaf nets, avoiding the hard block
[ -z "$CTSA" ] && [ "$SPLIT" = 1 ] && CTSA="-sink_clustering_enable -repair_clock_nets -obstruction_aware -clk_nets {clk_L clk_R}"
# (3) h6: CTS arguments CTSA (replace ORFS's default arguments entirely). First confirm this OpenROAD accepts every argument, then write to the config
apptainer exec --cleanenv $SIF bash -c "grep -nE 'CTS_ARGS|clock_tree_synthesis' $FS/cts.tcl" | sed 's/^/   | /'
if [ -n "$CTSA" ]; then
  printf 'help clock_tree_synthesis\n' > $G/ctshelp.tcl
  apptainer exec --cleanenv -B $G:/gds $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && openroad -no_splash -exit /gds/ctshelp.tcl" > $G/ctshelp.txt 2>&1
  for a in $CTSA; do case "$a" in -*) grep -q -- "$a\b" $G/ctshelp.txt || { echo "   clock_tree_synthesis does not accept argument $a <<<"; ok=0; };; esac; done
  echo "export CTS_ARGS = $CTSA" >> $G/config.mk; echo "   CTS arguments: $CTSA"
fi
[ $ok = 1 ] || { echo "   failed (lines starting with | above are the related lines found in the ORFS scripts; CTS argument help: $G/ctshelp.txt)"; exit 1; }
echo "   passed"

echo "== 2) ORFS synthesis  $(date +%H:%M)"
orfs synth || stop "synthesis"
NL=$(ls $S/1_synth.v $S/1_2_yosys.v 2>/dev/null | head -1)
python3 $D/hier_ff.py $NL npu_tile > $G/ff_count.txt; FF=$(awk '/^FFTOTAL/{print $2}' $G/ff_count.txt); FF=${FF:-0}
echo "== gate 1: flip-flops after synthesis $FF (expected $FFEXP; v7 = downstream u_dq 1292 + repeater u_dm 1292 + local copy u_dql 1277 + local copy u_dl 1250 + decode 10 + credits 6 + request 34 + upstream select 2 + upstream uq 535 + repeater u_um 535)"
[ "$FF" -ge $((FFEXP - 30)) ] && [ "$FF" -le $((FFEXP + 30)) ] || { sed 's/^/   /' $G/ff_count.txt | head; stop "gate 1"; }
echo "   passed"

echo "== 3) floorplan (incl. power grid)  $(date +%H:%M)"
orfs floorplan || stop "floorplan"
cat > $G/pdnchk.tcl << 'TCL'
read_db [lindex [lsort [glob /gds/orfs/results/asap7/npu_tile/base/2_*floorplan*.odb]] end]
set blk [ord::get_db_block]
foreach n {VDD VSS} {
  set net [$blk findNet $n]; set L {}; set V 0
  foreach sw [$net getSWires] { foreach w [$sw getWires] { if {[$w isVia]} { incr V; continue }; lappend L [[$w getTechLayer] getName] } }
  set c {}; foreach l [lsort -unique $L] { lappend c "$l x[llength [lsearch -all $L $l]]" }
  puts "PDN $n power stripes: [join $c {, }]  vias $V"
  if {[catch {check_power_grid -net $n} e]} { puts "PGCHECK_FAIL $n $e" } else { puts "PGCHECK_OK $n" }
}
# number of M7-M8 vias over the hard block (inside the macro outline) = the hard-block power pins are really connected. Classified by the via's lower/upper layer (not by via name), counted separately inside / outside the macro
set u [$blk findInst u]; set bb [$u getBBox]; set nv 0; array set CNT {}
foreach n {VDD VSS} {
  foreach sw [[$blk findNet $n] getSWires] { foreach w [$sw getWires] {
    if {![$w isVia]} continue
    set bl "?"; set tl "?"
    catch { set v [$w getBlockVia]; if {$v ne "NULL" && $v ne ""} { set bl [[$v getBottomLayer] getName]; set tl [[$v getTopLayer] getName] } }
    if {$bl eq "?"} { catch { set v [$w getTechVia]; if {$v ne "NULL" && $v ne ""} { set bl [[$v getBottomLayer] getName]; set tl [[$v getTopLayer] getName] } } }
    set cx [expr {([$w xMin] + [$w xMax]) / 2}]; set cy [expr {([$w yMin] + [$w yMax]) / 2}]
    set in [expr {$cx > [$bb xMin] && $cx < [$bb xMax] && $cy > [$bb yMin] && $cy < [$bb yMax]}]
    set k "$bl-$tl [expr {$in ? {in_macro} : {out_macro}}]"
    if {[info exists CNT($k)]} { incr CNT($k) } else { set CNT($k) 1 }
    if {$in && $bl eq "M7" && $tl eq "M8"} { incr nv }
  } }
}
foreach k [lsort [array names CNT]] { puts "VIAS $k $CNT($k)" }
puts "MACROVIA $nv"
TCL
ortcl /gds/pdnchk.tcl $G/pdnchk.txt
grep -aE "^(PDN|PGCHECK|MACROVIA|VIAS)|PDN-0|ERROR" $G/pdnchk.txt | head -30 | sed 's/^/   /'
echo "== gate 2: does the power grid have M7 / M8 stripes, are VDD / VSS both connected, and are there M7-M8 vias over the hard block?"
ok=1
for n in VDD VSS; do
  grep -aE "^PDN $n " $G/pdnchk.txt | grep -qE "M8 x[1-9]" || { echo "   $n has no M8 stripes <<<"; ok=0; }
  grep -aq "^PGCHECK_OK $n" $G/pdnchk.txt || { echo "   $n connectivity check failed <<<"; ok=0; }
done
NV=$(awk '/^MACROVIA/{print $2}' $G/pdnchk.txt); [ "${NV:-0}" -gt 0 ] || { echo "   no M7-M8 vias found over the hard block (hard-block power may not be connected) <<<"; ok=0; }
[ $ok = 1 ] || { echo "   failed -- stopping here (details: $G/pdnchk.txt, $G/2_orfs.txt)"; exit 1; }
echo "   passed ($NV M7-M8 vias over the hard block)"
if [ "$DRY" = 1 ]; then echo "== DRY=1: dry test done (synthesis / floorplan / power grid), not continuing.  $(date)"; exit 0; fi

echo "== 4) placement  $(date +%H:%M)"
orfs place || stop "placement"
echo "== gate 3b: chain registers fixed in the left/right channels (downstream u_dq left / u_dm right, upstream uq right / u_um left)?"
grep -h "^CHAINPLACE" $LG/3_*.log 2>/dev/null | sed 's/^/   /'
CD=$(grep -h "^CHAINPLACE dn OK" $LG/3_*.log | awk '{print $4}' | tail -1); CU=$(grep -h "^CHAINPLACE up OK" $LG/3_*.log | awk '{print $4}' | tail -1)
[ "${CD:-0}" -ge 1280 ] && [ "${CU:-0}" -ge 525 ] || stop "gate 3b (dn ${CD:-0} / 1292, up ${CU:-0} / 535)"
echo "   passed"
cat > $G/pins.tcl << 'TCL'
read_db [lindex [lsort [glob /gds/orfs/results/asap7/npu_tile/base/3_*place*.odb]] end]
set f [open /gds/pins_placed.txt w]
foreach t [[ord::get_db_block] getBTerms] {
  set p [lindex [$t getBPins] 0]; if {$p eq ""} continue
  set bb [$p getBBox]; puts $f "[$t getName] [expr ([$bb xMin] + [$bb xMax]) / 2] [expr ([$bb yMin] + [$bb yMax]) / 2]"
}
close $f
TCL
ortcl /gds/pins.tcl $G/pins.txt
if [ "$PLAN" = 1 ]; then
  echo "== gate 3c: did the repeater planning before buffering (plan.tcl) run, with all dont_touch set?"
  grep -h "^PLAN" $LG/3_4*.log 2>/dev/null | sed 's/^/   /'
  NPL=$(grep -h "^PLAN planned" $LG/3_4*.log 2>/dev/null | awk '{print $3}' | tail -1); DTF=$(grep -h "^PLAN dont_touch set on" $LG/3_4*.log 2>/dev/null | grep -o "failed [0-9]*" | awk '{print $2}' | tail -1)
  [ "${NPL:-0}" -ge $PLNEXP ] && [ "${DTF:-1}" = 0 ] || stop "gate 3c (planned ${NPL:-0}, dont_touch failures ${DTF:-?})"
  grep -h "^CHAINPLACE sel\|^CHAINPLACE top" $LG/3_*.log 2>/dev/null | sed 's/^/   /'
  echo "   passed"
fi
echo "== gate 3: pins aligned in pairs (dn_in[k] / dn_out[k] same y; up_in[k] / up_out[k] same y)"
python3 - $G/pins_placed.txt << 'PY' || { echo "   failed <<<"; exit 1; }
import sys, re
pos = {}
for l in open(sys.argv[1]):
    p = l.split()
    if len(p) >= 3: pos[p[0]] = (int(p[1]), int(p[2]))
bad = nd = nu = 0
for n, (x, y) in pos.items():
    m = re.fullmatch(r"(dn|up)_in\[(\d+)\]", n)
    if not m: continue
    o = f"{m.group(1)}_out[{m.group(2)}]"
    if o not in pos or pos[o][1] != y: bad += 1; continue
    if m.group(1) == "dn": nd += 1
    else: nu += 1
print(f"   {len(pos)} pins; pairs dn {nd}, up {nu}, mismatched {bad}")
sys.exit(0 if bad == 0 and nd == 1292 and nu == 535 else 1)
PY
echo "   passed"

echo "== 5) clock tree -> routing -> GDS  $(date +%H:%M)"
orfs cts || stop "clock tree"
cat > $G/ckdiag.tcl << 'TCL'
source $::env(PLATFORM_DIR)/setRC.tcl
if {[file exists /gds/rccal.tcl] && RCCALON} { source /gds/rccal.tcl } else {
  set_wire_rc -clock -layer CLKLAYER   ;# set clock-net RC only (clkrc.tcl must not be sourced: it would build the trunk again)
  if {[file exists /gds/sigrc.tcl]} { source /gds/sigrc.tcl } }
estimate_parasitics -placement
set_propagated_clock [get_clocks clk]
puts "==LAT=="; catch {report_clock_latency -digits 1}
puts "==LATI=="; catch {report_clock_latency -include_internal_latency -digits 1}
set nb 0; foreach i [[ord::get_db_block] getInsts] { if {[regexp {^(clkbuf|clkload|delaybuf)} [$i getName]]} { incr nb } }
puts "CLKBUF $nb"
# sampling: 3 registers each from the left / right / top / bottom channels, print the path to their clock pins (capture clock of the hold check), plus one to a hard-block input (to see u/clk)
set blk [ord::get_db_block]; set m [[$blk findInst u] getBBox]; array set C {L 0 R 0 T 0 B 0}
foreach i [$blk getInsts] {
  if {![regexp {DFF} [[$i getMaster] getName]]} continue
  set b [$i getBBox]; set x [expr ([$b xMin]+[$b xMax])/2]; set y [expr ([$b yMin]+[$b yMax])/2]
  if {$x < [$m xMin]} { set s L } elseif {$x > [$m xMax]} { set s R } elseif {$y > [$m yMax]} { set s T } else { set s B }
  if {$C($s) >= 3} continue; incr C($s)
  set pn [string map {[ ? ] ? \\ {}} "[$i getName]/D"]
  puts "==SIDE $s [$i getName]=="; catch {report_checks -path_delay min -to [get_pins $pn] -format full_clock_expanded -digits 1}
}
# v9: clock arrival at the hard-block clk pin = launch clock of paths starting from u (the old method took the hold check to a hard-block input, which counted one extra period)
puts "==SIDE M u=="; catch {report_checks -path_delay min -from [get_cells u] -format full_clock_expanded -digits 1}
# h6: post-CTS path checks (estimated parasitics): internal (incl. into/out of the hard block) SS setup / FF hold; cross-tile pair = output + input (same corner)
proc wsc {dly c args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return $m
}
# v8: pair hold is computed too (ORFS does not repair it, but we look first): computed after removing the I/O-hold false_path
if {[catch {unset_path_exceptions -hold -from [all_inputs -no_clocks]; unset_path_exceptions -hold -to [all_outputs]} e]} { puts "UNSETERR $e" } else { puts "UNSET_OK" }
puts "CTSSTA int [wsc max wc -from [get_clocks clk] -to [get_clocks clk]] [wsc min bc -from [get_clocks clk] -to [get_clocks clk]]"
puts "CTSIO [wsc max wc -to [get_cells u]] [wsc min bc -to [get_cells u]] [wsc max wc -from [get_cells u]] [wsc min bc -from [get_cells u]]"
if {[catch {puts "CTSSLEW [sta::max_slew_violation_count] [sta::max_capacitance_violation_count]"} e]} { puts "CTSSLEW none none" }
puts "==SLEWTOP=="; catch {report_check_types -max_slew -max_capacitance -violators -digits 1}
foreach {k o i} {dn dn_out dn_in up up_out up_in} {
  puts "CTSSTA ${k}_out [wsc max wc -to [get_ports "${o}\[*\]"]] [wsc min bc -to [get_ports "${o}\[*\]"]]"
  puts "CTSSTA ${k}_in [wsc max wc -from [get_ports "${i}\[*\]"]] [wsc min bc -from [get_ports "${i}\[*\]"]]"
}
puts "==CTSWORST=="
catch {report_checks -path_delay max -corner wc -from [get_clocks clk] -to [get_clocks clk] -digits 1}
catch {report_checks -path_delay min -corner bc -from [get_clocks clk] -to [get_clocks clk] -digits 1}
foreach {k o i} {dn dn_out dn_in up up_out up_in} {
  catch {report_checks -path_delay max -corner wc -from [get_ports "${i}\[*\]"] -digits 1}
  catch {report_checks -path_delay min -corner bc -from [get_ports "${i}\[*\]"] -digits 1}
}
puts "==END=="
TCL
sed -i "s/CLKLAYER/$CLKL/; s/RCCALON/$RCCAL/" $G/ckdiag.tcl
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/ckdiag.tcl; exit' | $MK open_cts" > $G/ckdiag.txt 2>&1
awk '/^==LAT==/{p=1} /^==END==/{p=0} p' $G/ckdiag.txt | grep -E "latency|skew|CLKBUF" | head -14 | sed 's/^/   /'
grep -h "CTS-0037\|^CLKRC\|^SIGRC\|^CLKTRUNK\|RSZ-0046\|RSZ-0032\|RSZ-0060" $LG/4_1_cts.log | sed 's/^/   /'
python3 - $G/ckdiag.txt << 'PY'
import sys, re, collections
t = open(sys.argv[1], errors="replace").read(); S = collections.defaultdict(list)
for sec in re.split(r"^==SIDE ", t, flags=re.M)[1:]:
    s = sec.split()[0]; rest = sec.split("data arrival time", 1)
    if len(rest) < 2: continue
    pat = r"([-\d.]+)\s+[\^v]\s+u/clk\b" if s == "M" else r"([-\d.]+)\s+[\^v]\s+\S+/CLK \("
    m = re.findall(pat, rest[0] if s == "M" else rest[1])
    if m: S[s].append(float(m[0]))
name = {"L": "left channel", "R": "right channel", "T": "top channel", "B": "bottom channel", "M": "hard-block clk pin"}
for s in "LRTBM":
    if S[s]: print(f"   clock arrival {name[s]:6s}: " + " ".join(f"{v:.0f}" for v in S[s]) + " ps" + ("  (plus 1205 ~ 1704 ps inside the hard block)" if s == "M" else ""))
PY
SK=$(awk '/^==LATI==/{p=1} p && /skew/{print $1; exit}' $G/ckdiag.txt); echo "   (reference) skew including the hard block's internal latency ${SK:-not read} ps"
echo "== gate 4 (h6 changed to per-path): after CTS (estimated parasitics) internal SS setup / FF hold and cross-tile pairs (output + input) all >= $GATE ps?"
python3 - $G/ckdiag.txt $GATE $SLEWGATE << 'PY' || { awk '/^==SLEWTOP==/{p=1;next} /^==/{p=0} p' $G/ckdiag.txt | grep -v "^\s*$" | head -14 | sed 's/^/     /'; echo "   failed -- worst path of each group (internal setup / internal hold / dn input setup / hold / up input setup / hold):"; awk '/^==CTSWORST==/{p=1} /^==END==/{p=0} p' $G/ckdiag.txt | grep -aE "^Startpoint|^Endpoint|slack \(" | sed 's/^/     /'; echo "   stopping here (details: $G/ckdiag.txt) <<<"; exit 1; }
import sys, re
t = open(sys.argv[1], errors="replace").read(); g = float(sys.argv[2])
v = {k: (a, b) for k, a, b in re.findall(r"^CTSSTA (\w+) (\S+) (\S+)$", t, re.M)}
num = lambda x: None if x in (None, "none") else float(x)
def pair(k, i): a, b = num(v.get(f"{k}_out", (None, None))[i]), num(v.get(f"{k}_in", (None, None))[i]); return None if a is None or b is None else a + b
rows = [("internal SS setup", num(v.get("int", (None, None))[0])), ("internal FF hold", num(v.get("int", (None, None))[1])),
        ("dn pair SS setup", pair("dn", 0)), ("dn pair FF hold", pair("dn", 1)), ("up pair SS setup", pair("up", 0)), ("up pair FF hold", pair("up", 1))]
bad = 0
m = re.search(r"^CTSSLEW (\S+) (\S+)$", t, re.M); sg = int(sys.argv[3])
for n, x in [("transition violations", m and m.group(1)), ("capacitance violations", m and m.group(2))]:
    x = None if x in (None, "none") else int(x); flag = "" if x is not None and x <= sg else "  <<<"
    bad += bool(flag); print(f"   {n:14s} {'not read' if x is None else x} (limit <= {sg}){flag}")
m = re.search(r"^CTSIO (\S+) (\S+) (\S+) (\S+)$", t, re.M)
if m and "none" not in m.groups():
    a_, b_, c_, d_ = map(float, m.groups())
    print(f"   into the hard block SS setup {a_:.1f} / FF hold {b_:.1f}; out of the hard block SS setup {c_:.1f} / FF hold {d_:.1f} ps")
    print(f"   (reference) balancing setup into / out of the hard block: register clocks should move {(c_ - a_) / 2:+.0f} ps earlier (SS) = TDLY minus about {(c_ - a_) / 2 / 27:+.0f} BUFx4 stages (estimated 27 ps each), or MDN plus about {(c_ - a_) / 2 / 24.5:+.0f} BUFx2 stages; in + out = {a_ + c_:.0f} ps (< 0 means moving the clock alone is not enough)")
print("   pair hold: " + ("computed after removing the I/O-hold false_path (ORFS does not repair it; signoff checks pairs)" if "UNSET_OK" in t else "false_path not removed, pair hold not available"))
for n, x in rows:
    if x is None and "pair" in n and "hold" in n:
        print(f"   {n:14s} skipped (I/O hold not repaired by ORFS; post-route signoff checks pairs)"); continue
    f = "not read" if x is None else f"{x:8.1f} ps"; flag = "" if x is not None and x >= g else "  <<<"
    bad += bool(flag); print(f"   {n:14s} {f}{flag}")
sys.exit(1 if bad else 0)
PY
echo "   passed"
if [ "$DRY" = 2 ]; then echo "== DRY=2: dry test done (up to the clock tree), no routing.  $(date)"; exit 0; fi
[ -f $R/4_cts_final.rpt ] && awk '/report_clock_skew/{p=1} p' $R/4_cts_final.rpt | grep -E "latency|skew" | head -4 | sed 's/^/   after CTS (SS) /'
grep -h "RSZ-0046\|RSZ-0032" $LG/4_1_cts.log 2>/dev/null | sed 's/^/   hold repair after CTS: /'
orfs finish; rc=$?
grep -h "RSZ-0046\|RSZ-0032" $LG/5_1_grt.log 2>/dev/null | sed 's/^/   hold repair after global route: /'
grep -h "Number of violations" $LG/5_2_route.log 2>/dev/null | tail -1 | sed 's/^/   last detailed-route iteration: /'
[ $rc -eq 0 ] || stop "routing / GDS"
[ -s $R/5_route_drc.rpt ] && echo "   DRC: $(grep -c "violation type" $R/5_route_drc.rpt)" || echo "   DRC: 0"
grep -h "ANT-000[12]" $LG/5_*.log $LG/6_*.log 2>/dev/null | tail -2 | sed 's/^/   antenna: /'
echo "   transition / capacitance violations per step (ORFS records): $(grep -ho '"[a-z]*__timing__drv__max_\(slew\|cap\)" *: *[0-9]*' $LG/*.json 2>/dev/null | sed 's/__timing__drv__max_/ /; s/"//g; s/ *: */=/' | sort -u | tr '\n' ' ')"

echo "== 6) signoff STA: SS for setup, FF for hold (post-route SPEF, propagated clocks)  $(date +%H:%M)"
[ -s $S/6_final.spef ] || echo "   no 6_final.spef, using placement-estimated parasitics <<<"
for C in wc bc; do
  L=$WCL; [ $C = bc ] && L=$BCL
  { for l in $L; do echo "read_liberty $l"; done
    echo "read_db /gds/orfs/results/asap7/npu_tile/base/6_final.odb"; echo "read_sdc /gds/constraint_sta.sdc"
    echo 'if {[file exists /gds/orfs/results/asap7/npu_tile/base/6_final.spef]} { read_spef /gds/orfs/results/asap7/npu_tile/base/6_final.spef; puts PARA_SPEF } else { source $::env(PLATFORM_DIR)/setRC.tcl; estimate_parasitics -placement; puts PARA_EST }'
    echo "set_propagated_clock [get_clocks clk]"
    cat << 'TCL'
proc ws {dly args} {
  set m none
  foreach p [find_timing_paths -path_delay $dly -group_path_count 1 -endpoint_path_count 1 {*}$args] { set s [get_property $p slack]; if {$m eq "none" || $s < $m} { set m $s } }
  return $m
}
puts "STA int [ws max -from [get_clocks clk] -to [get_clocks clk]] [ws min -from [get_clocks clk] -to [get_clocks clk]]"
foreach {k o i} {dn dn_out dn_in up up_out up_in} {
  puts "STA ${k}_out [ws max -to [get_ports "${o}\[*\]"]] [ws min -to [get_ports "${o}\[*\]"]]"
  puts "STA ${k}_in [ws max -from [get_ports "${i}\[*\]"]] [ws min -from [get_ports "${i}\[*\]"]]"
}
puts "STA mr_out [ws max -to [get_ports mr_*]] [ws min -to [get_ports mr_*]]"
if {[catch {puts "STASLEW [sta::max_slew_violation_count] [sta::max_capacitance_violation_count]"}]} { puts "STASLEW none none" }
puts "==LAT=="; catch {report_clock_skew -digits 1}
puts "==WORST=="; catch {report_checks -path_delay max -from [get_clocks clk] -to [get_clocks clk] -digits 1}; catch {report_checks -path_delay min -digits 1}
TCL
  } > $G/sta_$C.tcl
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && export PLATFORM_DIR=/OpenROAD-flow-scripts/flow/platforms/asap7 && openroad -no_splash -exit /gds/sta_$C.tcl" > $G/sta_$C.txt 2>&1 &
done
wait
python3 - $G/sta_wc.txt $G/sta_bc.txt $PER $EXTMAX << 'PY'
import sys, re
P = float(sys.argv[3]); E = float(sys.argv[4])
def rd(f):
    t = open(f, errors="replace").read(); return t, {k: (a, b) for k, a, b in re.findall(r"^STA (\w+) (\S+) (\S+)$", t, re.M)}
tw, w = rd(sys.argv[1]); tb, b = rd(sys.argv[2])
num = lambda x: None if x in (None, "none") else float(x)
print(f"   period {P:.0f} ps ({1e6 / P:.0f} MHz); setup at SS, hold at FF. 800 MHz estimate: internal = setup - {P - 1250:.0f}; I/O (external split at half period 625) = setup - {P - 1250 - (E - 625):.0f}")
print(f"   {'path':10s} {'SS setup':>9s} {'@800MHz':>9s} {'FF hold':>9s}")
bad = 0
for k in ["int", "dn_out", "dn_in", "up_out", "up_in", "mr_out"]:
    s = num(w.get(k, (None, None))[0]); h = num(b.get(k, (None, None))[1])
    f = lambda x: "none" if x is None else f"{x:9.1f}"
    s8 = None if s is None else (s - (P - 1250) if k == "int" else s - (P - 1250) + (E - 625))
    flag = "" if (s is None or s >= 0) and (h is None or h >= 0) else ("  <<<" if k == "int" else "  (one-sided, with the TLAT assumption; see pairs)")
    bad += (k == "int" and bool(flag))
    print(f"   {k:10s} {f(s):>9s} {f(s8):>9s} {f(h):>9s}{flag}")
for k in ["dn", "up"]:
    a = num(w.get(f"{k}_out", (None, None))[0]); c = num(w.get(f"{k}_in", (None, None))[0])
    ha = num(b.get(f"{k}_out", (None, None))[1]); hc = num(b.get(f"{k}_in", (None, None))[1])
    if None not in (a, c, ha, hc):
        pf = "" if a + c >= 0 and ha + hc >= 0 else "  <<<"; bad += bool(pf)
        print(f"   {k} cross-tile pair (output + input): SS setup {a + c:.1f}, FF hold {ha + hc:.1f} ps  (the real tile-to-tile margin, independent of TLAT in the constraints){pf}")
    else: bad += 1; print(f"   {k} cross-tile pair: not read <<<")
for nm_, f_ in (("SS", tw), ("FF", tb)):
    m = re.search(r"^STASLEW (\S+) (\S+)$", f_, re.M)
    a_, c_ = (m.group(1), m.group(2)) if m else ("none", "none")
    flag = "" if a_ == "0" and c_ == "0" else "  <<<"; bad += bool(flag)
    print(f"   {nm_} max transition violations {a_}, max capacitance violations {c_}{flag}")
s = num(w.get("int", (None,))[0])
if s is not None: print(f"   tile internal (SS) max about {1e6 / (P - s):.0f} MHz")
print("   PARA: " + ("SPEF" if "PARA_SPEF" in tw else "estimated"))
print("TILEH " + ("OK: setup / hold all >= 0 at 700 MHz, no transition / capacitance violations" if bad == 0 else f"{bad} items failed"))
PY
awk '/==LAT==/{p=1;next} /==WORST==/{p=0} p' $G/sta_wc.txt | grep -E "latency|skew" | head -4 | sed 's/^/   SS clock /'
awk '/==WORST==/{p=1} p' $G/sta_wc.txt | grep -E "^Startpoint|^Endpoint|slack" | head -6 | sed 's/^/   SS worst /'
echo "   tile size $W x $H um (hard block $BW x $BH)"
mkdir -p $GR && cp -r $R $LG $GR/ 2>/dev/null && cp $G/2_orfs.txt $G/config.mk $G/constraint.sdc $G/pdn_tile.tcl $G/sta_*.txt $G/pdnchk.txt $GR/ 2>/dev/null && echo "   reports copied back to $GR"
[ -f $S/6_final.gds ] || exit 1
echo "end $(date)"
