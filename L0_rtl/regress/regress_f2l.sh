#!/bin/bash
#SBATCH -J npu_regr
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 8:00:00
#SBATCH -o logs/regress_f2l_%j.txt
# F2-l regression: same test set as regress_hpc.sh (same functional checks, results must be bit-identical). Cycle rule: must equal the F2-k baseline one by one (F2-l does not change cycles);
#   and the non-numeric text of every line must be identical. Also: LCH_ERROR (start copies differ from start_q && !busy_r) / CFG_ERROR / ENF_ERROR must occur 0 times;
#   the full simulation text of the 30 prefill configs is saved as well (logs/reg_f2l/prefill_full.txt), so assertion prints are not filtered out.
#   Read-only, no code changes, no commit.  Usage: sbatch regress_f2l.sh
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
exec 9>$NPU/logs/regress.lock; flock -n 9 || { echo "a regression job is already running, this job exits"; exit 1; }
cd $(readlink -f $NPU/chip3) || exit 1
export PYTHONPATH=$PWD:$PYTHONPATH
O=$NPU/logs/reg_f2l; mkdir -p $O
echo "start $(date)  node $(hostname)  $(iverilog -V 2>&1 | head -1)  git $(git log --oneline | head -1)"
grep -q "F2-k" outfuse3.v && grep -q "F2-l" gemm_top5.v || { echo "no F2-k / F2-l patch in the work tree <<<"; exit 1; }
ok=1
for f in baseline_times.txt r2_run_ld.txt r2_run_pd.txt r2_top.txt run_n1a.sh; do [ -f $f ] || { echo "missing $f <<<"; ok=0; }; done
# cmpnum <reference file> <new file> <regex> <name>: compare the lines extracted by the regex line by line on both sides; text identical, numbers must be identical
cmpnum() {
  python3 - "$1" "$2" "$3" "$4" <<'PY'
import re, sys
ref, new, pat, nm = sys.argv[1:5]
def rows(f): return [m.group(0) for m in re.finditer(pat, open(f, errors="replace").read())]
a, b = rows(ref), rows(new); bad = 0; ch = 0
if len(a) != len(b) or not a: print(f"   {nm}: line counts differ or no results ({len(a)} vs {len(b)}) <<<"); sys.exit(1)
for x, y in zip(a, b):
    nx = [int(v) for v in re.findall(r"\d+", x)]; ny = [int(v) for v in re.findall(r"\d+", y)]
    if re.sub(r"\d+", "#", x) != re.sub(r"\d+", "#", y) or len(nx) != len(ny): print(f"   {nm}: text differs <<<\n      before {x}\n      now {y}"); bad += 1; continue
    for p, q in zip(nx, ny):
        if q != p:
            ch += 1; d = q - p
            flag = " <<<"; bad += 1   # F2-l: cycles must not change
            print(f"   {nm}: {p} -> {q} ({'+' if d >= 0 else ''}{d}, {100.0 * d / max(p, 1):+.3f}%){flag}")
print(f"   {nm}: {len(a)} lines, changed numbers {ch}, non-compliant {bad}")
sys.exit(1 if bad else 0)
PY
}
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
  echo "$1: functionally passed; cycles:"; cmpnum $2 $O/$1.txt "cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $1 || ok=0
}
echo "== 3) decode / full layer"
chk run_ld r2_run_ld.txt; chk run_pd r2_run_pd.txt
./run_top.sh > $O/top.txt 2>&1
n=$(grep -ac "TOP C=" $O/top.txt)
if [ "$n" = 3 ] && ! grep -aqE "FAIL=[1-9]|AXI_ERROR|MEM_SYS_ERROR" $O/top.txt; then echo "run_top: 3/3 functionally passed; cycles:"; cmpnum r2_top.txt $O/top.txt "TOP C=.*" run_top || ok=0; else echo "run_top: $n/3 <<<"; ok=0; fi
bash run_qkn.sh > $O/qkn.txt 2>&1
n=$(grep -ac "QKNORM" $O/qkn.txt)
if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" $O/qkn.txt; then echo "run_qkn: 5/5 passed"; else echo "run_qkn: $n/5 <<<"; ok=0; fi
echo "== 4) prefill regression, 30 configurations (all results must pass; simulation time must not change)"
: > $O/prefill_full.txt
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | tee -a $O/prefill_full.txt | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > $O/new_times.txt
python3 - $O/new_times.txt <<'PY' | tee $O/cmp.txt
import sys
b = [l.split() for l in open("baseline_times.txt") if l.strip()]
n = [l.split() for l in open(sys.argv[1]) if l.strip()]
bad = 0; k = 0; up = 0
if len(b) != len(n): print(f"line counts differ: baseline {len(b)}, now {len(n)}"); bad += 1
for x, y in zip(b, n):
    if x[0] == "==": continue
    k += 1
    if y[1:] != ["PASS=1", "FAIL=0"]: bad += 1; print(f"  #{k} {' '.join(y[1:])} <<< not passed"); continue
    p, q = float(x[0]), float(y[0]); d = q - p   # simulation time has decimals (e.g. 43136.00)
    flag = " <<<" if d != 0 else ""   # F2-l: must not change
    if flag: bad += 1
    if d: up += 1
    print(f"  #{k} simulation time {x[0]} -> {y[0]} ({'+' if d >= 0 else ''}{d:.2f}, {100.0 * d / p:+.3f}%){flag}")
print(f"result: {k} configs, {'all passed' if bad == 0 else f'{bad} non-compliant'}; {up} with cycle changes (rule: must not change)")
PY
grep -q "all passed" $O/cmp.txt && grep -q "^result: 30 configs" $O/cmp.txt || ok=0
echo "== 5) simulation assertions (all logs)"
c=$(cat $O/*.txt | grep -ac "LCH_ERROR"); echo "   LCH_ERROR (all logs, incl. full prefill text): $c times"; [ "$c" = 0 ] || { ok=0; cat $O/*.txt | grep -a "LCH_ERROR" | head -3; }
for e in CFG_ERROR ENF_ERROR; do c=$(ls $O/*.txt | grep -v prefill_full | xargs cat | grep -ac "$e"); echo "   $e (same logs as the F2-k acceptance): $c times"; [ "$c" = 0 ] || { ok=0; ls $O/*.txt | grep -v prefill_full | xargs cat | grep -a "$e" | head -3; }; done
echo "   (record only) full prefill text: CFG_ERROR $(grep -ac CFG_ERROR $O/prefill_full.txt) times, ENF_ERROR $(grep -ac ENF_ERROR $O/prefill_full.txt) times"
echo "end $(date)"
[ $ok = 1 ] && echo "summary: F2-l regression all passed (results bit-identical; cycles identical to F2-k; LCH / CFG / ENF_ERROR 0 times)" || echo "summary: mismatches found <<< send this log to me"
