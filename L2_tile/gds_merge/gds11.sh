#!/bin/bash
#SBATCH -J npu_gds11
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH -t 3:00:00
#SBATCH -o logs/npu/gds11_%j.txt
# Add the tile GDS: ORFS do-gds (KLayout merges 6_final.def + standard-cell GDS + hard-block GDS into one). Writes only 6_final.gds / 6_1_merge.log in the TILE directory.
#   The tile config.mk originally has GDS_ALLOW_EMPTY = gemm_top5 (hard block left empty); here it is overridden on the make command line:
#   ADDITIONAL_GDS = the hard block's (eco25) 6_final.gds, GDS_ALLOW_EMPTY = sram_.* (SRAMs are fakeram and have only an outline anyway).
#   do-gds is a phony target and does not rerun 6_report (which would stop at LEC).
#   Usage: TILE=$SCR/tilev11h sbatch gds11.sh   (must use the writable original directory)
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}; NC=${SLURM_CPUS_PER_TASK:-4}
HB=${HB:-$SCR/eco25}; RS=$HB/orfs/results/asap7/gemm16x16x8/base; T=${TILE:-$SCR/tilev11h}
D=asap7/npu_tile/base; S=$T/orfs/results/$D; LG=$T/orfs/logs/$D
echo "start $(date)  node $(hostname)  tile $T  hard-block GDS $RS/6_final.gds"
[ -w $S ] || { echo "$S is not writable (read-only frozen directory?) <<<"; exit 1; }
for f in $S/6_final.def $RS/6_final.gds $T/config.mk; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
apptainer exec --cleanenv -B $T:/gds -B $RS:/hb --pwd /gds $SIF bash -c "$ORFS0 && make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC ADDITIONAL_GDS=/hb/6_final.gds GDS_ALLOW_EMPTY='sram_.*' do-gds" > $T/gds11.txt 2>&1
rc=$?; echo "   make exit code $rc  $(date +%H:%M)"
grep -a -i "error\|missing\|not found\|empty\|warning" $LG/6_1_merge.log 2>/dev/null | head -15 | sed 's/^/   /'
[ $rc = 0 ] || { echo "   not successful, last 30 lines: <<<"; tail -30 $T/gds11.txt; exit 1; }
ls -la $S/6_final.gds | sed 's/^/   /'
s=$(stat -c %s $S/6_final.gds); h=$(stat -c %s $RS/6_final.gds)
echo "   tile GDS $((s/1048576)) MB, hard-block GDS $((h/1048576)) MB (the tile's should be larger than the hard block's; smaller means the hard block was not merged in)"
[ $s -gt $h ] || { echo "   tile GDS smaller than the hard block -- hard block not merged in <<<"; exit 1; }
echo "end $(date)"
