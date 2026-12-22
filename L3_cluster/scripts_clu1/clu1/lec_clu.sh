#!/bin/bash
#SBATCH -J npu_lecc
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=128G
#SBATCH -t 4:00:00
#SBATCH -o logs/npu/lecc_%j.txt
# lec_clu (read-only, changes no ORFS result): equivalence check of the 16-tile cluster (adapted from the 2-tile lec_pair, only directory / design name changed), using ORFS's own LEC (Kepler Formal) on the same basis as the tile's lec10: 1_synth vs 6_final.
#   The pair flow had LEC_CHECK = 0, so there is no 1_synth_lec.v / 6_final_lec.v / yml. They are produced here with the same procedures as ORFS formal_check.tcl:
#     session A: load_design 1_synth.v -> write_lec_verilog 1_synth_lec.v
#     session B: load_design 6_final.odb -> write_lec_verilog 6_final_lec.v (fill / tap and other physical cells removed) -> run_lec_test 6_final (writes the yml, runs Kepler)
#   The tile macro (npu_tile) has only a .lib and no function, so Kepler treats it as a black box (like the hard block gemm_top5 inside the tile). Expected differences between the two sides are only: clock trunk / clock-tree buffers,
#   buffers inserted by repair (incl. the 3,286 hold buffers of the ECO), port buffers -- none of which change logic. The 2-tile has no cloned registers (no clones since pair7), so lec10's "merge back" is not needed.
#   Cluster: the ECO added 9,639 hold buffers and 5_1 added 388, none of which change logic.
#   Usage: OUT=$SCR/clu1e sbatch clu1/lec_clu.sh
NPU=${NPU:-$HOME/npu}
SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}; G=${OUT:-$SCR/clu1e}
D=asap7/npu_clu/base; S=$G/orfs/results/$D; LG=$G/orfs/logs/$D; VSH=$G/orfs/objects/$D/vars.sh; VS=/gds/orfs/objects/$D/vars.sh
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
echo "start $(date)  $G"
NL=$(cd $S && ls 1_synth.v 1_2_yosys.v 2>/dev/null | head -1); SD=$(cd $S && ls 1_synth.sdc 2>/dev/null | head -1)
for f in $S/${NL:-1_synth.v} $S/6_final.odb $S/6_final.sdc $G/config.mk; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
echo "   synthesized netlist $NL, constraints ${SD:-no 1_synth.sdc, using 6_final.sdc}"
if [ ! -s $VSH ]; then
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs vars" > $G/lec_vars.txt 2>&1
  [ -s $VSH ] || { tail -15 $G/lec_vars.txt; echo "make vars did not write vars.sh <<<"; exit 1; }
fi
# Kepler path: as in lec10, first ask make (print-KEPLER_FORMAL_EXE), then search under tools/install; vars.sh does not have it (the first run_lec_test reported "Kepler Formal not found")
KF='K=$(make DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs print-KEPLER_FORMAL_EXE 2>/dev/null | sed -n "s/^KEPLER_FORMAL_EXE *[:=]* *//p"); [ -x "$K" ] || K=$(ls /OpenROAD-flow-scripts/tools/install/*/bin/*kepler* 2>/dev/null | head -1); export KEPLER_FORMAL_EXE=$K; echo "KEPLER $K"'
run() { apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && cd /OpenROAD-flow-scripts/flow && $KF && source $VS > /dev/null && export KEPLER_FORMAL_EXE=\$K RESULTS_DIR=/gds/orfs/results/$D REPORTS_DIR=/gds/orfs/reports/$D LOG_DIR=/gds/orfs/logs/$D OBJECTS_DIR=/gds/orfs/objects/$D && openroad -exit -no_init $1" > $2 2>&1; }
cat > $G/lec_a.tcl << TCL
source \$::env(SCRIPTS_DIR)/load.tcl
source \$::env(SCRIPTS_DIR)/formal_check.tcl
if {[catch {load_design $NL ${SD:-6_final.sdc}} e]} { puts "LOADERR \$e"; exit 1 }
puts "LOADED [llength [get_cells *]] cells"
if {[catch {write_lec_verilog 1_synth_lec.v} e]} { puts "WRITEERR \$e"; exit 1 }
puts "WROTE 1_synth_lec.v"
TCL
cat > $G/lec_b.tcl << 'TCL'
source $::env(SCRIPTS_DIR)/load.tcl
source $::env(SCRIPTS_DIR)/formal_check.tcl
if {[catch {load_design 6_final.odb 6_final.sdc} e]} { puts "LOADERR $e"; exit 1 }
puts "LOADED [llength [get_cells *]] cells"
if {[catch {write_lec_verilog 6_final_lec.v} e]} { puts "WRITEERR $e"; exit 1 }
puts "WROTE 6_final_lec.v"
if {[catch {run_lec_test 6_final 1_synth_lec.v 6_final_lec.v} e]} { puts "LECRESULT FAIL $e" } else { puts "LECRESULT PASS" }
TCL
echo "== A) synthesized netlist -> 1_synth_lec.v  $(date +%H:%M)"
if [ -s $S/1_synth_lec.v ] && [ "${REDO:-0}" = 0 ]; then echo "   1_synth_lec.v already exists, not rewriting (REDO=1 to rewrite)"; echo "WROTE (existing)" > $G/lec_a.txt; else run /gds/lec_a.tcl $G/lec_a.txt; fi
grep -a "^LOADED\|^WROTE\|^LOADERR\|^WRITEERR\|ERROR" $G/lec_a.txt | head -5 | sed 's/^/   /'
grep -q "^WROTE" $G/lec_a.txt || { echo "   1_synth_lec.v not written, last 15 lines: <<<"; tail -15 $G/lec_a.txt; exit 1; }
echo "== B) 6_final -> 6_final_lec.v -> Kepler  $(date +%H:%M)"
run /gds/lec_b.tcl $G/lec_b.txt
grep -a "^KEPLER\|^LOADED\|^WROTE\|^LOADERR\|^WRITEERR\|^LECRESULT\|ERROR" $G/lec_b.txt | head -8 | sed 's/^/   /'
# run_lec_test writes the yml first and then runs Kepler through run_command.py; in this container vars.sh has no PYTHON_EXE, so the second step fails.
#   If the yml is already written, call Kepler directly as lec10 does (same yml)
YML=$G/orfs/objects/$D/6_final_lec_test.yml
if ! grep -q "^LECRESULT PASS" $G/lec_b.txt; then
  if [ -s $YML ]; then
    echo "   run_lec_test did not finish Kepler, yml already written -> calling Kepler directly (as lec10)"
    echo "   LEC configuration:"; grep -v "liberty\|\.lib" $YML | sed 's/^/     | /'
    rm -f $LG/6_final_lec_check.log
    apptainer exec --cleanenv -B $G:/gds $SIF bash -c "$ORFS0 && cd /OpenROAD-flow-scripts/flow && $KF && \$K --config /gds/orfs/objects/$D/6_final_lec_test.yml > /gds/orfs/logs/$D/6_final_lec.log 2>&1; echo \"KEPLER_RC \$?\"" > $G/lec_k.txt 2>&1
    grep -a "^KEPLER" $G/lec_k.txt | sed 's/^/   /'
    nd=$(grep -ac "Found difference" $LG/6_final_lec_check.log 2>/dev/null)
    if [ -s $LG/6_final_lec_check.log ] && [ "${nd:-1}" = 0 ] && grep -q "KEPLER_RC 0" $G/lec_k.txt; then echo "LECRESULT PASS (Kepler called directly)" >> $G/lec_b.txt; fi
    echo "   --- last 8 lines of the Kepler run log"; grep -av "SNLLibertyConstructor\|Loading library" $LG/6_final_lec.log 2>/dev/null | tail -8 | sed 's/^/     /'
  else echo "   no yml ($YML) <<<"; fi
fi
echo "   netlist sizes: 1_synth_lec.v $(du -h $S/1_synth_lec.v 2>/dev/null | cut -f1), 6_final_lec.v $(du -h $S/6_final_lec.v 2>/dev/null | cut -f1)"
echo "   --- conclusion in the Kepler check log ($LG/6_final_lec_check.log)"
grep -a -i "equivalen\|fail\|mismatch\|error\|pass\|differ\|no difference" $LG/6_final_lec_check.log 2>/dev/null | tail -12 | sed 's/^/     /'
echo "   'Found difference' appears $(grep -ac 'Found difference' $LG/6_final_lec_check.log 2>/dev/null) times (should be 0)"
grep -q "^LECRESULT PASS" $G/lec_b.txt && echo "LEC OK: 1_synth and 6_final are equivalent" || echo "LEC failed -- see the check log above <<<"
echo "end $(date)"
