#!/bin/bash
# decode step 5: prefill causal mask + KV export, prefill / decode consistency.
# In order: patch mk_loop (patch_dec5) and regenerate -> regressions of the changed modules (run_qkn / run_dc / run_ld, dec_ref self-check) -> new test run_pd
#       -> prefill / Pi0.5 regression compared cycle by cycle with baseline_times.txt -> commit only if everything passes
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
grep -q run_pd.sh reg_all.sh || sed -i 's/ run_ld.sh / run_ld.sh run_pd.sh /' reg_all.sh
echo "run_pd in reg_all: $(grep -c run_pd.sh reg_all.sh)"
python3 patch_dec5.py && python3 mk_loop.py || { echo "error generating layer_loop.v"; exit 1; }
grep -c "dc_kvx" layer_loop.v
echo "== changed modules"
python3 dec_ref.py 2>&1 | tail -1 | tee d5_ref.txt
./run_qkn.sh 2>&1 | tee d5_qkn.txt
./run_dc.sh  2>&1 | tee d5_dc.txt
./run_ld.sh  2>&1 | tee d5_ld.txt
echo "== new test run_pd"
./run_pd.sh  2>&1 | tee d5_pd.txt
echo "== prefill / Pi0.5 regression, cycle-by-cycle comparison"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee d5_cmp.txt
b = [l.split() for l in open("baseline_times.txt") if l.strip()]
n = [l.split() for l in open("new_times.txt") if l.strip()]
bad = 0; cur = ""; k = 0
if len(b) != len(n):
    print(f"line count differs: baseline {len(b)} lines, now {len(n)} lines"); bad += 1
for x, y in zip(b, n):
    if x[0] == "==":
        cur = x[1]; continue
    k += 1
    ok = (y[0] == x[0]) and y[1:] == ["PASS=1", "FAIL=0"]
    if not ok:
        bad += 1
        print(f"  {cur:16s} baseline {x[0]:>11s}  now {y[0]:>11s}  {' '.join(y[1:])}  <<< not identical")
print(f"result: {k} configs, {'all cycle-identical and passed' if bad == 0 else f'{bad} mismatches'}")
PY
ok=1
grep -q "all bit-identical to the prefill reference" d5_ref.txt || { echo "dec_ref self-check failed"; ok=0; }
for f in d5_qkn.txt d5_dc.txt d5_ld.txt d5_pd.txt; do
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" $f; then echo "$f has failures"; ok=0; fi
done
n0=$(grep -c "QKNORM R=" d5_qkn.txt); n1=$(grep -c "PASS=1 FAIL=0" d5_dc.txt); n2=$(grep -c "PASS=1 FAIL=0" d5_ld.txt); n3=$(grep -c "PASS=1 FAIL=0" d5_pd.txt)
echo "run_qkn $n0/5  run_dc $n1/6  run_ld $n2/5  run_pd $n3/4"
[ "$n0" = 5 ] && [ "$n1" = 6 ] && [ "$n2" = 5 ] && [ "$n3" = 4 ] || ok=0
grep -q "all cycle-identical and passed" d5_cmp.txt || ok=0
if [ $ok = 1 ]; then
  git add -A && git commit -qm "decode step 5: prefill causal mask + KV export; prefill of M + decode of 1 = last row of prefill of M+1 (bit-identical), Pi0.5 regression cycle-identical" && git log --oneline | head -1
else echo "not committing"; fi
