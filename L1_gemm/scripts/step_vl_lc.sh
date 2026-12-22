#!/bin/bash
#SBATCH -J npu_vl
#SBATCH -p day
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o logs/vl_%j.txt
# Large-configuration simulation moved to Verilator (a compiled simulator; industry uses compiled simulators for large blocks / whole chips; iverilog is an event-driven interpreter, under 1 cycle per second for a full 16x16x8 layer).
#   A) cross-validation (industry practice when switching simulators): the same layer_core system test, small config (the S=8 config of the regression), run once with iverilog and once with Verilator;
#      the "LC R=..." result lines (bit-identical + total cycles) must match character for character.
#   B) Verilator runs a full 16x16x8 layer (same config as the power simulation): the result must be bit-identical to the Python reference. Reports compile time / simulation speed.
#   The repository is not changed (uses a copy of the current commit in work/vl_lc); RTL not changed.
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
CH=$(readlink -f $NPU/chip3); cd $CH || exit 1
W=$NPU/work/vl_lc; NC=${SLURM_CPUS_PER_TASK:-8}
SMALL=${SMALL:-"4 8 8 4 32 2 16 64 1 3 4 1 1"}
BIG=${BIG:-"16 16 8 4 128 2 64 256 1 4 4 1 1"}
echo "start $(date)  node $(hostname)  CPU $NC  git $(git log --oneline | head -1)"
command -v verilator > /dev/null || { echo "verilator not found <<<"; exit 1; }
echo "   $(verilator --version)   cocotb $(cocotb-config --version 2>/dev/null)   $(iverilog -V 2>&1 | head -1)"
rm -rf $W; mkdir -p $W
tar -C $CH --exclude=./.git --exclude='./sim_build*' --exclude='./syn' --exclude='*.vcd' --exclude='*.fst' -cf - . | tar -C $W -xf -
cd $W; export PYTHONPATH=$W:$PYTHONPATH
grep -q "^SIM_BUILD = sim_build_lc$" Makefile.lc && grep -q "^COMPILE_ARGS += -Player_core.R=" Makefile.lc || { echo "Makefile.lc differs from what was expected <<<"; cat Makefile.lc; exit 1; }
# Verilator Makefile: parameters via -G (top-level parameters), lint fatal errors off (function only), default time unit 1ns/1ps
sed -e 's/^SIM ?= icarus/SIM = verilator/' -e 's/^SIM_BUILD = sim_build_lc$/SIM_BUILD = sim_build_lcv/' \
    -e 's/^COMPILE_ARGS += .*/COMPILE_ARGS += -GR=$(LC_R) -GC=$(LC_C) -GS=$(LC_S) -GLAT=$(LC_LAT) -GTHR=$(LC_THR) -GNBUF=$(LC_NBUF) -GVW=$(or $(LC_VW),1)/' Makefile.lc > Makefile.lcv
sed -i 's|^include \(.*\)|EXTRA_ARGS += -Wno-fatal -Wno-lint -Wno-style --timescale 1ns/1ps -O3\ninclude \1|' Makefile.lcv
grep -q "^SIM = verilator" Makefile.lcv && grep -q -- "-GR=" Makefile.lcv && [ $(grep -n "^EXTRA_ARGS" Makefile.lcv | cut -d: -f1) -lt $(grep -n "^include" Makefile.lcv | cut -d: -f1) ] || { echo "failed to generate Makefile.lcv <<<"; cat Makefile.lcv; exit 1; }

run() {   # $1 = Makefile, $2 = config, $3 = log
  set -- $1 $2 "$3"; local mk=$1 log=${15}; shift
  rm -rf sim_build_lc sim_build_lcv   # cocotb only checks whether source files changed; changed parameters do not trigger a rebuild -> cleaned every time
  local t0=$(date +%s)
  LC_R=$1 LC_C=$2 LC_S=$3 LC_MB=$4 LC_DM=$5 LC_H=$6 LC_D=$7 LC_F=$8 LC_I8=$9 LC_NBUF=${10} LC_LAT=${11} LC_THR=${12} LC_WSRC=${13} \
    MAKEFLAGS=-j$NC make -f $mk > $log 2>&1
  echo $(( $(date +%s) - t0 ))
}
line() { grep -a "LC R=" $1 | head -1 | sed 's/.*LC R=/LC R=/'; }
pass() { grep -aq "bit-identical" $1 && grep -aq "PASS=1 FAIL=0" $1 && ! grep -aqE "FAIL=[1-9]|MEM_SYS_ERROR|CFG_ERROR|XRB_ERROR|RCB_ERROR" $1; }

echo "== A) cross-validation, small config (R C S MB DM H D F I8 NBUF LAT THR WSRC = $SMALL)  $(date +%H:%M)"
ti=$(run Makefile.lc "$SMALL" $W/a_iverilog.txt); echo "   iverilog:  ${ti} s"
tv=$(run Makefile.lcv "$SMALL" $W/a_verilator.txt); echo "   Verilator: ${tv} s (incl. compile)"
LI=$(line $W/a_iverilog.txt); LV=$(line $W/a_verilator.txt)
echo "   iverilog : ${LI:-no result line}" | cut -c1-260; echo "   Verilator: ${LV:-no result line}" | cut -c1-260
pass $W/a_iverilog.txt || { tail -20 $W/a_iverilog.txt; echo "iverilog small config did not pass (this should not happen) <<<"; exit 1; }
if ! pass $W/a_verilator.txt; then
  echo "!! Verilator small config did not pass. Compile / run errors:"; grep -aE "%Error|%Warning-[A-Z]+:|Error|FAIL|Traceback|rror:" $W/a_verilator.txt | head -25 | cut -c1-220
  tail -15 $W/a_verilator.txt | cut -c1-220; echo "<<< cross-validation failed"; exit 1; fi
[ "$LI" = "$LV" ] || { echo "<<< the result lines of the two simulators differ (cycles or results differ)"; exit 1; }
echo "   cross-validation passed: the result lines of the two simulators match exactly (bit-identical, same total cycles)"

echo "== B) Verilator full 16x16x8 layer (R C S MB DM H D F I8 NBUF LAT THR WSRC = $BIG)  $(date +%H:%M)"
tb=$(run Makefile.lcv "$BIG" $W/b_verilator.txt)
LB=$(line $W/b_verilator.txt); echo "   took ${tb} s ($(( tb / 60 )) min, incl. compile)"
echo "   ${LB:-no result line}" | cut -c1-260
grep -a "\[intermediate\]" $W/b_verilator.txt | cut -c1-200 | sed 's/^/   /' | head -6
if pass $W/b_verilator.txt; then
  cyc=$(echo "$LB" | grep -oE "total cycles [0-9]+" | grep -oE "[0-9]+")
  echo "== 16x16x8 full layer: bit-identical to the Python reference, total cycles $cyc (about $(( ${cyc:-0} / (tb > 0 ? tb : 1) )) cycles/s, incl. compile)"
else
  grep -aE "%Error|Error|FAIL|Traceback|timeout|rror:" $W/b_verilator.txt | head -20 | cut -c1-220; tail -15 $W/b_verilator.txt | cut -c1-220
  echo "<<< 16x16x8 full layer did not pass"; exit 1
fi
echo "end $(date)  (logs: $W/{a_iverilog,a_verilator,b_verilator}.txt)"
