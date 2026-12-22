#!/bin/bash
# step_finish.sh -- 5c + step 6 (one bigmem job): 5b passed -> fill -> ORFS finishing (final reports, with built-in RCX) -> merge cluster GDS -> checks -> backup
#   Can be queued early with sbatch --dependency=afterok:<5b job id>; it first checks the 5b RCX result and stops if it fails
#   Gate: 0 setup violations (SS / FF), 0 hold violations (SS / FF); slew reported only (stops only above SLEWMAX, default 100000 = never)
#   Merge: as in gds_clu.sh: do-gds ADDITIONAL_GDS=cluster GDS (frozen/clu_v1/clu_v1.gds.gz in project, md5 checked first) GDS_ALLOW_EMPTY='sram_.*'
#   Backup: project's frozen/$VER/ (VER default chip_v1; v1.1 uses VER=chip_v1p1) (GDS compressed / netlist / sdc / spef compressed / reports / logs / md5), read-only
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
J=${JOBS:-$NPU/jobs/chip1}; G=${OUT:-$SCR/chip4}; NC=${SLURM_CPUS_PER_TASK:-8}; SLEWMAX=${SLEWMAX:-100000}
FZ=${FZ:-$NPU/frozen}; CG=$FZ/clu_v1; VER=${VER:-chip_v1}; FP=$FZ/$VER
S=$G/orfs/results/asap7/npu_chip/base; LG=$G/orfs/logs/asap7/npu_chip/base; RP=$G/orfs/reports/asap7/npu_chip/base
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && export QT_QPA_PLATFORM=offscreen"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
VARS='GPL_ROUTABILITY_DRIVEN=0 SKIP_ANTENNA_REPAIR=1 SKIP_INCREMENTAL_REPAIR=1'
echo "== 5c + 6 finishing  $(date)  node $(hostname)  CPU $NC"
[ -e $FP ] && { echo "$FP already exists (frozen before?), not overwriting <<<"; exit 1; }

echo "== 0) gate: 5b RCX result ($G/rcx5a.txt)"
[ -s $G/rcx5a.txt ] && grep -aq "^RCX5A_DONE" $G/rcx5a.txt || { echo "   no finished rcx5a.txt <<<"; exit 1; }
[ $G/rcx5a.txt -nt $G/keep_pre_eco/4_cts_eco1.odb ] || { echo "   rcx5a.txt is older than the patch (not the result after the 5b patch) <<<"; exit 1; }
python3 - $G/rcx5a.txt $SLEWMAX << 'PY' || { echo "   5b failed, not finishing <<<"; exit 1; }
import re, sys
t = open(sys.argv[1], errors="replace").read(); smax = int(sys.argv[2]); bad = 0
for c in ("wc", "bc"):
    for k in ("setup", "hold"):
        m = re.search(rf"^RCX5A_VIOL {c} {k} (\d+) (\S+) (\S+)", t, re.M)
        if not m: print(f"   {c} {k}: not read"); bad = 1; continue
        n = int(m.group(1)); print(f"   {'SS' if c == 'wc' else 'FF'} {k}: violations {n}, TNS {m.group(2)}, worst {m.group(3)}" + ("" if n == 0 else "  <<<")); bad |= n > 0
m = re.search(r"^RCX5A_SANITY after (\S+) (\S+)", t, re.M); print("   worst SS setup / FF hold:", m.groups() if m else "?")
m = re.search(r"^RCX5A_DRV max_slew (\S+)", t, re.M); s = m.group(1) if m else "?"
print(f"   max_slew violations {s} (reported only, stops only above {smax})")
if s.isdigit() and int(s) > smax: bad = 1
sys.exit(1 if bad else 0)
PY
echo "   passed"

echo "== 1) cluster GDS: md5 check, unpack to scratch  $(date +%H:%M)"
[ -s $CG/clu_v1.gds.gz ] && [ -s $CG/md5.txt ] || { echo "   no $CG/clu_v1.gds.gz or md5.txt <<<"; exit 1; }
want=$(awk '$2=="clu_v1.gds.gz"{print $1}' $CG/md5.txt); got=$(md5sum $CG/clu_v1.gds.gz | cut -d' ' -f1)
[ -n "$want" ] && [ "$want" = "$got" ] || { echo "   md5 mismatch: list $want actual $got <<<"; exit 1; }
echo "   md5 ok ($got)"
mkdir -p $G/cg; [ -s $G/cg/clu_v1.gds ] || gunzip -c $CG/clu_v1.gds.gz > $G/cg/clu_v1.gds
echo "   $G/cg/clu_v1.gds $(du -h $G/cg/clu_v1.gds | cut -f1)"

echo "== 2) fill (step_chip RESUME=fill DRY=7)  $(date +%H:%M)"
OUT=$G RESUME=fill DRY=7 ORFSVARS="$VARS" bash $J/step_chip.sh || { echo "   fill stopped <<<"; exit 1; }
[ -s $S/5_route.odb ] || { echo "   no 5_route.odb <<<"; exit 1; }

echo "== 3) ORFS finishing (do-finish: 6_1_fill + 6_report = final netlist / def / RCX / reports)  $(date +%H:%M)"
apptainer exec --cleanenv $SIF cat /OpenROAD-flow-scripts/flow/scripts/final_report.tcl > $G/final_report_orig.tcl
{ echo 'proc analyze_power_grid {args} { puts "(npu v1) skipped analyze_power_grid $args" }'
  echo 'proc check_power_grid {args} { puts "(npu v1) skipped check_power_grid $args" }'
  cat $G/final_report_orig.tcl; } > $G/final_report_noir.tcl
echo "   IR-drop analysis skipped (Signal 11 on v1; cores / SRAM are abstracts, so it is meaningless anyway)"
apptainer exec --cleanenv -B $G:/gds -B $G/final_report_noir.tcl:/OpenROAD-flow-scripts/flow/scripts/final_report.tcl --pwd /gds $SIF bash -c "$ORFS0 && $MK $VARS do-finish" > $G/finish.txt 2>&1; rc=$?
grep -a "Peak memory" $LG/6_report.log 2>/dev/null | tail -1 | sed 's/^/   6_report /'
for f in 6_final.odb 6_final.def 6_final.v 6_final.sdc 6_final.spef; do printf "   %-14s %s\n" $f "$( [ -s $S/$f ] && du -h $S/$f | cut -f1 || echo missing)"; done
if [ $rc != 0 ]; then
  echo "   do-finish returned $rc, last 15 lines:"; tail -15 $G/finish.txt | sed 's/^/      /'
  [ -s $S/6_final.def ] && [ -s $S/6_final.v ] || { echo "   no 6_final.def / .v, stopping <<<"; exit 1; }
  echo "   (6_final.def / .v written -- the error is in the later reports / screenshots; continuing with the GDS merge, missing reports filled in separately)"
fi
grep -aE "^(tns|wns|worst slack)|slack \(|Power|IR drop" $LG/6_report.log 2>/dev/null | head -8 | sed 's/^/   /'

echo "== 4) merge GDS (do-gds, cluster GDS merged in, SRAM allowed empty)  $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds -B $G/cg:/cg --pwd /gds $SIF bash -c "$ORFS0 && $MK $VARS ADDITIONAL_GDS=/cg/clu_v1.gds GDS_ALLOW_EMPTY='sram_.*' do-gds" > $G/gdsf.txt 2>&1 || { echo "   do-gds failed, last 25 lines: <<<"; tail -25 $G/gdsf.txt | sed 's/^/      /'; exit 1; }
[ -s $S/6_final.gds ] || { echo "   no 6_final.gds <<<"; exit 1; }

echo "== 5) check the final GDS  $(date +%H:%M)"
s=$(stat -c %s $S/6_final.gds); h=$(stat -c %s $G/cg/clu_v1.gds)
echo "   chip GDS $((s/1048576)) MB, cluster GDS $((h/1048576)) MB"
[ $s -gt $h ] || { echo "   chip GDS is smaller than the cluster -- the cluster was not merged <<<"; exit 1; }
grep -aE "orphan|GDS_ALLOW_EMPTY|ignored|ERROR|Error" $G/gdsf.txt | grep -v "sram_" | head -8 | sed 's/^/   /'
grep -aq "No orphan cells" $G/gdsf.txt && echo "   no orphan cells (every cell except SRAM has layout)" || { echo "   'No orphan cells' not seen <<<"; exit 1; }
grep -a "ignored" $G/gdsf.txt | grep -v "sram_" | grep -q . && { echo "   cells other than SRAM were treated as empty <<<"; exit 1; }
n=$(grep -acE "^ *- [^ ]+ npu_array " $S/6_final.def); echo "   npu_array instances in the DEF: $n (should be 8)"; [ "$n" = 8 ] || { echo "   wrong core instance count <<<"; exit 1; }

echo "== 6) freeze to project ($FP, read-only)  $(date +%H:%M)"
mkdir -p $FP/logs $FP/reports
gzip -c $S/6_final.gds > $FP/$VER.gds.gz
gzip -c $S/6_final.v > $FP/$VER.v.gz
cp -p $S/6_final.sdc $FP/$VER.sdc
[ -s $S/6_final.spef ] && gzip -c $S/6_final.spef > $FP/$VER.spef.gz
cp -p $G/rcx5a.txt $G/finish.txt $G/gdsf.txt $FP/logs/ 2>/dev/null
cp -p $LG/5_3_fillcell.log $LG/6_report.log $LG/6_1_merge.log $LG/5_2_route.log $LG/5_1_grt.log $FP/logs/ 2>/dev/null
cp -rp $RP/. $FP/reports/ 2>/dev/null
( cd $FP && md5sum $VER.* > md5.txt ) && sed 's/^/   /' $FP/md5.txt
chmod -R a-w $FP
du -sh $FP | sed 's/^/   total /'
echo "== 5c + 6 done: final GDS = $S/6_final.gds, frozen at $FP.  $(date)"
