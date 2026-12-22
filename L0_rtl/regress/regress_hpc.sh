#!/bin/bash
#SBATCH -J npu_regress
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 8:00:00
#SBATCH -o logs/regress_%j.txt
# full regression on the server (same checks as when N1a was committed on WSL); read-only, no code changes, no commit
# Usage: sbatch $NPU/regress_hpc.sh     progress: squeue -u $USER ; tail -f npu/logs/regress_<job id>.txt
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
exec 9>$NPU/logs/regress.lock; flock -n 9 || { echo "a regression job is already running, this job exits"; exit 1; }
cd $(readlink -f $NPU/chip3) || exit 1
export PYTHONPATH=$PWD:$PYTHONPATH
O=$NPU/logs/reg; mkdir -p $O
echo "start $(date)  node $(hostname)  $(iverilog -V 2>&1 | head -1)  git $(git log --oneline | head -1)"
ok=1
for f in baseline_times.txt r2_run_ld.txt r2_run_pd.txt r2_top.txt run_n1a.sh; do [ -f $f ] || { echo "missing $f <<<"; ok=0; }; done
echo "== 1) N1a new-feature tests (expect 23/23)"
bash run_n1a.sh > $O/n1a_new.txt 2>&1
n=$(grep -a -E "RNCH L=|NQ R=|MLP R=|LC R=" $O/n1a_new.txt | grep -ac "bit-identical")
if [ "$n" = 23 ] && ! grep -aqE "FAIL=[1-9]|no result line" $O/n1a_new.txt; then echo "23/23 bit-identical"; else echo "$n/23 <<<"; ok=0; fi
echo "== 2) R1 / R2 functional tests (expect FAIL=0)"
for t in r2 r1mlp r1blk; do bash run_$t.sh > $O/$t.txt 2>&1; done
n=$(cat $O/r2.txt $O/r1mlp.txt $O/r1blk.txt | grep -ac "bit-identical"); f=$(cat $O/r2.txt $O/r1mlp.txt $O/r1blk.txt | grep -acE "FAIL=[1-9]")
if [ "$f" = 0 ] && [ "$n" -gt 0 ]; then echo "passed (bit-identical $n lines, FAIL 0)"; else echo "bit-identical $n lines, failures $f <<<"; ok=0; fi
chk() {
  ./$1.sh > $O/$1.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" $O/$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" $O/$1.txt | head -4; return; fi
  a=$(grep -a -oE "cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $2 | md5sum); b=$(grep -a -oE "cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $O/$1.txt | md5sum)
  if [ "$a" = "$b" ]; then echo "$1: all passed, cycles identical to WSL line by line"; else echo "$1: passed but cycles differ <<<"; ok=0; fi
}
echo "== 3) decode / full layer"
chk run_ld r2_run_ld.txt; chk run_pd r2_run_pd.txt
./run_top.sh > $O/top.txt 2>&1
a=$(grep -a -o "TOP C=.*" r2_top.txt | md5sum); b=$(grep -a -o "TOP C=.*" $O/top.txt | md5sum); n=$(grep -ac "TOP C=" $O/top.txt)
if [ "$n" = 3 ] && [ "$a" = "$b" ] && ! grep -aqE "FAIL=[1-9]|AXI_ERROR|MEM_SYS_ERROR" $O/top.txt; then echo "run_top: 3/3 passed, identical to WSL line by line"; else echo "run_top: $n/3 <<<"; ok=0; fi
bash run_qkn.sh > $O/qkn.txt 2>&1
n=$(grep -ac "QKNORM" $O/qkn.txt)
if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" $O/qkn.txt; then echo "run_qkn: 5/5 passed"; else echo "run_qkn: $n/5 <<<"; ok=0; fi
echo "== 4) prefill regression, 30 configs (cycles must be identical to WSL)"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > $O/new_times.txt
python3 - $O/new_times.txt <<'PY' | tee $O/cmp.txt
import sys
b = [l.split() for l in open("baseline_times.txt") if l.strip()]
n = [l.split() for l in open(sys.argv[1]) if l.strip()]
bad = 0; k = 0; same = 0
if len(b) != len(n): print(f"line counts differ: baseline {len(b)}, now {len(n)}"); bad += 1
for x, y in zip(b, n):
    if x[0] == "==": continue
    k += 1
    if y[1:] != ["PASS=1", "FAIL=0"]: bad += 1; print(f"  #{k} {' '.join(y[1:])} <<< not passed"); continue
    if x[0] == y[0]: same += 1
    else: print(f"  #{k} simulation time {x[0]} -> {y[0]} <<< differs")
print(f"result: {k} configs, {'all passed' if bad == 0 else f'{bad} failed'}; of which {same} with cycles identical to WSL")
PY
grep -q "all passed" $O/cmp.txt && grep -q "of which 30 with cycles" $O/cmp.txt || ok=0
echo "end $(date)"
[ $ok = 1 ] && echo "summary: server regression all passed, results and cycles identical to WSL -- the server can replace WSL" || echo "summary: mismatches found <<< send this log to me"
