#!/bin/bash
#SBATCH -J npu_gdsc
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=128G
#SBATCH -t 5:00:00
#SBATCH -o logs/npu/gdsc_%j.txt
# gds_clu: GDS of the 16-tile cluster (same as the 2-tile gds_pair; the tile is stored once in the GDS and referenced 16 times). ORFS do-gds uses KLayout to merge 6_final.def + standard-cell GDS + tile GDS into one.
#   The pair config.mk has GDS_ALLOW_EMPTY = npu_tile (tile left empty); here it is overridden on the make command line:
#   ADDITIONAL_GDS = tile v13's 6_final.gds (hard block already merged in), GDS_ALLOW_EMPTY = sram_.* (SRAMs are fakeram with only an outline).
#   do-gds is a phony target and does not rerun earlier steps. Writes only 6_final.gds / 6_1_merge.log in the PAIR directory.
#   Usage: CLU=$SCR/clu1e sbatch clu1/gds_clu.sh   (TG= tile 6_final.gds, default $SCR/tilev13/...)
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}; NC=${SLURM_CPUS_PER_TASK:-4}
P=${CLU:-$SCR/clu1e}; TG=${TG:-$SCR/tilev13/orfs/results/asap7/npu_tile/base/6_final.gds}
D=asap7/npu_clu/base; S=$P/orfs/results/$D; LG=$P/orfs/logs/$D; TD=$(dirname $TG)
echo "start $(date)  node $(hostname)  16-tile $P  tile GDS $TG"
[ -w $S ] || { echo "$S is not writable <<<"; exit 1; }
for f in $S/6_final.def $TG $P/config.mk; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
apptainer exec --cleanenv -B $P:/gds -B $TD:/tg --pwd /gds $SIF bash -c "$ORFS0 && make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC ADDITIONAL_GDS=/tg/$(basename $TG) GDS_ALLOW_EMPTY='sram_.*' do-gds" > $P/gdsc.txt 2>&1
rc=$?; echo "   make exit code $rc  $(date +%H:%M)"
grep -a -i "error\|missing\|not found\|empty\|warning" $LG/6_1_merge.log 2>/dev/null | head -15 | sed 's/^/   /'
[ $rc = 0 ] || { echo "   not successful, last 30 lines: <<<"; tail -30 $P/gdsc.txt; exit 1; }
ls -la $S/6_final.gds | sed 's/^/   /'
s=$(stat -c %s $S/6_final.gds); h=$(stat -c %s $TG)
echo "   16-tile GDS $((s/1048576)) MB, tile GDS $((h/1048576)) MB (the cluster's should be larger than the tile's; the tile is stored once and referenced 16 times)"
apptainer exec --cleanenv -B $P:/gds $SIF bash -c "grep -ac npu_tile /gds/orfs/results/$D/6_final.def" 2>/dev/null | sed "s/^/   occurrences of npu_tile in the DEF (16 instances + macro definition lines): /"
[ $s -gt $h ] || { echo "   16-tile GDS smaller than the tile -- tile not merged in <<<"; exit 1; }
echo "end $(date)"
