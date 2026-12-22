#!/bin/bash
# step_rep6.sh -- rerun of the v1 final reports (design read-only, 6_final.odb / GDS unchanged; the frozen directory frozen/chip_v1 is not touched)
# do-6_report of 37581687: ORFS's built-in RCX finished (190618 nets), then the IR-drop analysis (PSM, "All shapes on net VDD are connected") hit Signal 11,
# so 6_finish.rpt and the other summary reports were not written. IR drop is meaningless in v1 anyway (SRAM is fakeram, cores are abstracts), so it is skipped here:
#   ORFS's final_report.tcl is taken out, a proc with the same name overriding analyze_power_grid (prints one line) is added at the top, it is mounted back at the original path, and do-6_report is rerun.
# Reports are copied to $NPU/reports/chip_v1/ (a new directory, not into the frozen directory).
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
G=${OUT:-$SCR/chip4}; NC=${SLURM_CPUS_PER_TASK:-16}
S=$G/orfs/results/asap7/npu_chip/base; R=$G/orfs/reports/asap7/npu_chip/base; L=$G/orfs/logs/asap7/npu_chip/base
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && export QT_QPA_PLATFORM=offscreen"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
VARS='GPL_ROUTABILITY_DRIVEN=0 SKIP_ANTENNA_REPAIR=1 SKIP_INCREMENTAL_REPAIR=1'
DST=${DST:-$NPU/reports/chip_v1}
echo "== v1 final report rerun  $(date)  node $(hostname)  CPU $NC"
[ -s $S/6_final.odb ] || { echo "missing $S/6_final.odb <<<"; exit 1; }
md5a=$(md5sum < $S/6_final.odb | cut -c1-32); echo "   6_final.odb md5 (before) $md5a"

apptainer exec --cleanenv $SIF cat /OpenROAD-flow-scripts/flow/scripts/final_report.tcl > $G/final_report_orig.tcl || { echo "cannot get final_report.tcl <<<"; exit 1; }
echo "   final_report.tcl $(wc -l < $G/final_report_orig.tcl) lines, analyze_power_grid appears $(grep -c analyze_power_grid $G/final_report_orig.tcl) times (it may also be in other files it calls; overridden globally anyway)"
{ echo '# (npu v1 12-18) IR-drop analysis hits Signal 11 on v1 (fakeram / core abstracts), skipped'
  echo 'proc analyze_power_grid {args} { puts "(npu v1) skipped analyze_power_grid $args" }'
  echo 'proc check_power_grid {args} { puts "(npu v1) skipped check_power_grid $args" }'
  cat $G/final_report_orig.tcl; } > $G/final_report_noir.tcl

echo "== do-6_report (ORFS built-in RCX, about 1.5 hours)  $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds -B $G/final_report_noir.tcl:/OpenROAD-flow-scripts/flow/scripts/final_report.tcl --pwd /gds $SIF \
  bash -c "$ORFS0 && $MK $VARS do-6_report" > $G/rep6.txt 2>&1; rc=$?
echo "   returned $rc  $(date +%H:%M)"
grep -a "(npu v1) skipped" $L/6_report.log | head -2 | sed 's/^/   /'
grep -aE "Signal|Elapsed time" $L/6_report.log | tail -2 | sed 's/^/   /'
[ $rc = 0 ] || { echo "   do-6_report did not finish, last 20 lines:"; tail -20 $G/rep6.txt | sed 's/^/      /'; }

md5b=$(md5sum < $S/6_final.odb | cut -c1-32); [ "$md5a" = "$md5b" ] && echo "   6_final.odb unchanged (same md5)" || echo "   !! 6_final.odb changed ($md5a -> $md5b); the frozen GDS is not affected, but report it <<<"

echo "== reports"
ls -la $R | grep -E ' 6_' | sed 's/^/   /'
F=$R/6_finish.rpt
if [ -s $F ]; then
  grep -aiE "design area|utilization|^tns|^wns|worst slack|total negative|^Total |Group +Internal|max slew|max cap|fanout" $F | head -30 | sed 's/^/   /'
else echo "   no 6_finish.rpt <<<"; fi
mkdir -p $DST
cp -p $R/6_* $L/6_report.log $L/6_report.json $G/rcx5a.txt $DST/ 2>/dev/null
echo "   copied to $DST: $(ls $DST | wc -l) files"
echo "== done  $(date)"
[ -s $F ] || exit 1
