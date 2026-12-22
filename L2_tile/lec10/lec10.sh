#!/bin/bash
#SBATCH -o logs/npu/lec10_%j.txt
# lec10 (read-only, changes no ORFS result; about 1 minute, very light, can run directly on the login node):  bash lec10/lec10.sh
#   (1) lec10.py: structural check of the copies u_dlc_* (each has a unique original register: same type, same D source); writes the "merged back" netlist 6_final_lec_merged.v
#   (2) ORFS's own LEC (Kepler Formal, same configuration, only the second netlist replaced by the merged one) compares 1_synth with it
NPU=${NPU:-$HOME/npu}
SCR=${SCR:-/scratch/$USER}
SIF=$NPU/images/orfs.sif; G=${OUT:-$SCR/tilev10c}
R=$G/orfs/results/asap7/npu_tile/base; O=$G/orfs/objects/asap7/npu_tile/base; L=$G/orfs/logs/asap7/npu_tile/base
for f in $R/6_final_lec.v $R/1_synth_lec.v $O/6_final_lec_test.yml; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
echo "== (1) structural check + merge back"
python3 $NPU/jobs/lec10/lec10.py $R/6_final_lec.v $R/6_final_lec_merged.v || { echo "== stop: structural check / merge back failed <<<"; exit 1; }
sed 's#/6_final_lec\.v#/6_final_lec_merged.v#; s#6_final_lec_check\.log#6_final_lec_merged_check.log#' $O/6_final_lec_test.yml > $O/6_final_lec_merged_test.yml
echo "   LEC configuration:"; sed 's/^/     | /' $O/6_final_lec_merged_test.yml | grep -v "liberty\|\.lib"
echo "== (2) LEC: 1_synth vs merged 6_final"
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
apptainer exec --cleanenv -B $G:/gds $SIF bash -c "$ORFS0 && cd flow && K=\$(make DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs print-KEPLER_FORMAL_EXE 2>/dev/null | sed -n 's/^KEPLER_FORMAL_EXE *[:=]* *//p'); \
  [ -x \"\$K\" ] || K=\$(ls /OpenROAD-flow-scripts/tools/install/*/bin/*kepler* 2>/dev/null | head -1); echo \"   Kepler: \$K\"; \
  \$K --config /gds/orfs/objects/asap7/npu_tile/base/6_final_lec_merged_test.yml > /gds/orfs/logs/asap7/npu_tile/base/6_final_lec_merged.log 2>&1; echo \"   Kepler exit code \$?\""
echo "   --- last 12 lines of the run log"; grep -av "SNLLibertyConstructor\|Loading library" $L/6_final_lec_merged.log | tail -12 | sed 's/^/     /'
echo "   --- conclusion in the check log"; grep -a -i "equivalen\|fail\|mismatch\|error\|pass\|differ" $L/6_final_lec_merged_check.log 2>/dev/null | tail -12 | sed 's/^/     /'
echo "   (for comparison: conclusion in the original check log)"; grep -a -i "equivalen\|fail\|mismatch\|error\|pass\|differ" $L/6_final_lec_check.log 2>/dev/null | tail -4 | sed 's/^/     /'
