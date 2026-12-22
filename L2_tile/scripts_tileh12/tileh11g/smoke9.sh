#!/bin/bash
# smoke9: srun -p day -c 2 --mem=16G -t 20 bash tileh/smoke9.sh
NPU=${NPU:-$HOME/npu}
SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}; D=$NPU/jobs/tileh; G=${OUT:-$SCR/tilev7f}
cp $D/rccal.tcl $D/smoke9.tcl $G/ || exit 1
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/smoke9.tcl; exit' | make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=2 open_cts" > $G/smk9.txt 2>&1
grep -q "^==END==" $G/smk9.txt && echo "   smoke9 finished" || { echo "   did not finish <<<"; tail -15 $G/smk9.txt; }
grep -a "^SMK\|^RCCAL\|Error\|ERROR" $G/smk9.txt | sed 's/^/   /'
echo "   clk_R wire capacitance: rccal wire RC $(awk '/^==N1==/{p=1} p&&/Wire capacitance/{print $3; exit}' $G/smk9.txt) fF;  -layer M8 (whether the layer RC was replaced) $(awk '/^==N2==/{p=1} p&&/Wire capacitance/{print $3; exit}' $G/smk9.txt) fF  (SPEF 83.1; platform original about 42)"
