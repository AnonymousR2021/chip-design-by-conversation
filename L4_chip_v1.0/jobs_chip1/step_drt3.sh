#!/bin/bash
# 5b third round: continue from 5_1_grt.odb with detailed routing + gate 6 -> RCX, wrapped in a "monitor" layer
# (12-17) the two previous detailed-routing runs died silently on a1132u43n01 (37548707 stopped at M1, 37564579 stopped after track assignment; peak memory only 77 GB;
#         no signal / core / make error / script stop message; node state normal, other users' jobs normal; it had succeeded on the same node before).
# This version does not change the flow, only records more, so the next failure shows who stopped it:
#   every 20 seconds: free node memory (free), this job's cgroup usage / oom count, this user's largest processes
#   step_chip's exit code recorded separately; signals received by the script itself recorded too (trap)
# Usage: OUT=$SCR/chip4 bash step_drt3.sh
SCR=${SCR:-/scratch/$USER}
J=${J:-${NPU:-$HOME/npu}/jobs/chip1}
G=${OUT:-$SCR/chip4}
MON=$G/drt3_mon_${SLURM_JOB_ID:-x}.txt
V='GPL_ROUTABILITY_DRIVEN=0 SKIP_ANTENNA_REPAIR=1 SKIP_INCREMENTAL_REPAIR=1 SETUP_SLACK_MARGIN=-650'
echo "== detailed routing + RCX (with monitor)  $(date)  node $(hostname)  monitor file $MON"
for f in $J/step_chip.sh $J/step_rcx.sh $G/orfs/results/asap7/npu_chip/base/5_1_grt.odb; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done

CG=$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup 2>/dev/null); CGD=/sys/fs/cgroup$CG
# walk up to the level containing memory.max (the job level)
d=${CGD%/}; for i in 1 2 3 4 5 6 7 8; do case "$d" in *job_*) [ -f $d/memory.max ] && JCG=$d ;; esac; [ "${#d}" -le 15 ] && break; d=$(dirname $d); done
{ echo "# start $(date)  node $(hostname)  cgroup ${JCG:-not found}  memory.max $(cat $JCG/memory.max 2>/dev/null)"; ulimit -a; } > $MON
mon() {
  while true; do
    {
      echo "@ $(date +%H:%M:%S)  node free(GB): $(free -g | awk '/^Mem/{print "total "$2" used "$3" free "$4" avail "$7}')  swap: $(free -g | awk '/^Swap/{print $3"/"$2}')"
      [ -n "$JCG" ] && echo "  cgroup cur $(( $(cat $JCG/memory.current 2>/dev/null || echo 0) / 1073741824 )) GB  peak $(( $(cat $JCG/memory.peak 2>/dev/null || echo 0) / 1073741824 )) GB  events: $(tr '\n' ' ' < $JCG/memory.events 2>/dev/null)"
      ps -u $(id -u) -o pid,ppid,stat,rss,etime,comm --sort=-rss 2>/dev/null | head -6 | awk 'NR==1{print "  "$0; next}{printf "  %s %s %s %.1fGB %s %s\n",$1,$2,$3,$4/1048576,$5,$6}'
    } >> $MON 2>&1
    sleep 20
  done
}
mon & MP=$!
trap 'echo "!! script received a signal $(date +%H:%M:%S)" | tee -a $MON; kill $MP 2>/dev/null' TERM INT HUP USR1 USR2
trap 'echo "# end $(date +%H:%M:%S) rc=$?" >> $MON; kill $MP 2>/dev/null' EXIT

OUT=$G RESUME=drt DRY=6 ORFSVARS="$V" bash $J/step_chip.sh
RC=$?
echo "   step_chip exit code $RC  $(date +%H:%M:%S)" | tee -a $MON
if [ $RC != 0 ]; then
  echo "!! detailed routing failed. Last 25 lines of the monitor:"; tail -25 $MON | sed 's/^/      /'
  echo "   last 8 lines of 2_orfs.txt:"; tail -8 $G/2_orfs.txt | sed 's/^/      /'
  exit 1
fi
OUT=$G bash $J/step_rcx.sh; RC=$?
echo "   step_rcx exit code $RC  $(date +%H:%M:%S)" | tee -a $MON
exit $RC
