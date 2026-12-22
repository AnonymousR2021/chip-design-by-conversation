#!/bin/bash
#SBATCH -J npu_frzc
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 4:00:00
#SBATCH -o logs/npu/frzc_%j.txt
# freeze_clu: freeze the 16-tile cluster v1 (clu1e: CLU OK + LEC OK + OCV / GDS / PPA all checked). Same as the 2-tile freeze_pair:
#   (1) read-only full copy in scratch: $SCR/clu_frozen_v1 (rsync clu1e, then remove write permission)
#   (2) project directory $NPU/frozen/clu_v1: key results package clu_v1_key.tgz, compressed GDS clu_v1.gds.gz, script package scripts_clu1.tgz, all check logs, md5 list
#   Usage: sbatch clu1/freeze_clu.sh   (SRC= default $SCR/clu1e)
NPU=${NPU:-$HOME/npu}; SCR=${SCR:-/scratch/$USER}
SRC=${SRC:-$SCR/clu1e}; FS=$SCR/clu_frozen_v1; FP=$NPU/frozen/clu_v1
D=orfs/results/asap7/npu_clu/base; L=orfs/logs/asap7/npu_clu/base; LN=$SCR/logs/npu
echo "start $(date)  $SRC -> $FS (read-only) + $FP"
for f in $SRC/$D/6_final.odb $SRC/$D/6_final.spef $SRC/$D/6_final.gds $SRC/$D/6_final_lec.v $SRC/sta_wc.txt $SRC/sta_bc.txt; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
[ -e $FS ] && { echo "$FS already exists, not overwriting (handle manually before re-freezing) <<<"; exit 1; }
[ -e $FP ] && { echo "$FP already exists, not overwriting <<<"; exit 1; }
echo "== (1) read-only full copy in scratch  $(date +%H:%M)"
rsync -a $SRC/ $FS/ || { echo "rsync failed <<<"; exit 1; }
chmod -R a-w $FS && echo "   $FS: $(du -sh $FS | cut -f1), write permission removed"
echo "== (2) project directory  $(date +%H:%M)"
mkdir -p $FP/logs
tar -C $SRC -czf $FP/clu_v1_key.tgz \
  $D/6_final.odb $D/6_final.spef $D/6_final.v $D/6_final.sdc $D/6_final.def $D/1_2_yosys.v $D/1_synth.sdc $D/1_synth_lec.v $D/6_final_lec.v \
  config.mk constraint.sdc constraint_sta.sdc libs.txt area.txt sta_wc.txt sta_bc.txt ppa ocv_wc.txt ocv_bc.txt eco.txt guidediff.txt ckdiag.txt \
  macro $L/6_final_lec_check.log $L/6_1_merge.log 2>$FP/key_tar_warn.txt
echo "   key results package $(du -h $FP/clu_v1_key.tgz | cut -f1) (missing files listed in key_tar_warn.txt: $(wc -l < $FP/key_tar_warn.txt) lines)"
gzip -c $SRC/$D/6_final.gds > $FP/clu_v1.gds.gz && echo "   compressed GDS $(du -h $FP/clu_v1.gds.gz | cut -f1)"
tar -C $NPU/jobs -czf $FP/scripts_clu1.tgz clu1 tbpair && echo "   script package $(du -h $FP/scripts_clu1.tgz | cut -f1)"
# key cluster jobs: first routing crash diagnosis / post-CTS measurement / run from scratch (preempted after CTS) / RESUME=route signoff / hold ECO + signoff; the final checks take the latest copy
for p in clu_35851734 grtdiag_35878388 clu_35880685 measclu_35943198 clu_35943763 clu_35973535 ecoc_35989044; do
  [ -s $LN/$p.txt ] && cp $LN/$p.txt $FP/logs/
done
for k in ocvc lecc gdsc ppac; do f=$(ls -t $LN/${k}_*.txt 2>/dev/null | head -1); [ -n "$f" ] && cp $f $FP/logs/; done
echo "   $(ls $FP/logs | wc -l) logs"
( cd $FP && md5sum clu_v1_key.tgz clu_v1.gds.gz scripts_clu1.tgz > md5.txt ) && cat $FP/md5.txt | sed 's/^/   /'
chmod -R a-w $FP && echo "   $FP write permission removed"
echo "end $(date)"
