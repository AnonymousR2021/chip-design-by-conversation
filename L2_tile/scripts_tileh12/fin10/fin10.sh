#!/bin/bash
#SBATCH -J npu_fin10
#SBATCH -p scavenge
#SBATCH --requeue
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/npu/fin10_%j.txt
# fin10 (about 10 ~ 20 minutes): tilev10c routing is done; the last ORFS step stopped on LEC (copied registers); lec10 has proven equivalence.
#   (1) OpenRCX extraction -> 6_final.spef   (2) run the "6) signoff STA" section of step_tile_h.sh as is (not one line changed)   (3) DRC / antenna summary
#   No P&R rerun, odb not modified.    sbatch fin10/fin10.sh
NPU=${NPU:-$HOME/npu}
SCR=${SCR:-/scratch/$USER}
SIF=$NPU/images/orfs.sif; G=${OUT:-$SCR/tilev10c}; D=${SRCDIR:-$NPU/jobs/tileh}
NICK=npu_tile; R=$G/orfs/reports/asap7/$NICK/base; S=$G/orfs/results/asap7/$NICK/base; LG=$G/orfs/logs/asap7/$NICK/base
PER=1429; EXTMAX=$((PER / 2))
grep() { command grep -a "$@"; }
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
for f in $S/6_final.odb $G/config.mk $G/libs.txt $G/constraint_sta.sdc $D/step_tile_h.sh; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
echo "== (1) OpenRCX extraction  $(date +%H:%M)"
cp $NPU/jobs/fin10/rcx10.tcl $G/
if [ -s $S/6_final.spef ] && [ $S/6_final.spef -nt $S/6_final.odb ]; then echo "   6_final.spef already exists (newer than 6_final.odb), not re-extracting"; else
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/rcx10.tcl; exit' | make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=4 open_final" > $G/rcx10.txt 2>&1
grep "^RCX10" $G/rcx10.txt | sed 's/^/   /'
fi
[ -s $S/6_final.spef ] || { echo "   6_final.spef not generated <<<"; tail -20 $G/rcx10.txt; exit 1; }
echo "   6_final.spef $(du -h $S/6_final.spef | cut -f1)"
echo "== (2) signoff (section 6 of step_tile_h.sh as is)"
# tilev10c's libs.txt was corrupted by two jobs writing at once and contains NUL bytes (invisible with cat): some lines start with NUL, so "^BC_LIB_FILES" does not match. Strip NUL first.
echo "   libs.txt: $(wc -c < $G/libs.txt) bytes, of which NUL $(( $(wc -c < $G/libs.txt) - $(tr -d '\000' < $G/libs.txt | wc -c) ))"
LIBS=$(tr -d '\000' < $G/libs.txt)
WCL=$(echo "$LIBS" | grep -E "^WC_LIB_FILES" | sed -E 's/^WC_LIB_FILES *[:=]+ *//'); BCL=$(echo "$LIBS" | grep -E "^BC_LIB_FILES" | sed -E 's/^BC_LIB_FILES *[:=]+ *//')
echo "   SS libraries $(echo $WCL | wc -w), FF libraries $(echo $BCL | wc -w)"
[ "$(echo $WCL | wc -w)" -ge 6 ] && [ "$(echo $BCL | wc -w)" -ge 6 ] || { echo "   library list is wrong <<<"; exit 1; }
sed -n '/^echo "== 6) signoff STA/,/^echo "   tile size/p' $D/step_tile_h.sh | sed '$d' > $G/sta6.sh
echo "   section 6: $(wc -l < $G/sta6.sh) lines"
source $G/sta6.sh
echo "== (3) DRC / antenna"
[ -s $R/5_route_drc.rpt ] && echo "   DRC: $(grep -c "violation type" $R/5_route_drc.rpt)" || echo "   DRC: 0 (no 5_route_drc.rpt)"
grep -h "Number of violations" $LG/5_2_route.log 2>/dev/null | tail -1 | sed 's/^/   last detailed-route iteration: /'
grep -h "ANT-000[12]" $LG/5_*.log 2>/dev/null | tail -2 | sed 's/^/   antenna: /'
echo "end $(date)"
