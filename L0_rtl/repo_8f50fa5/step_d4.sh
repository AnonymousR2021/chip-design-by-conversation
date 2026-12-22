#!/bin/bash
# decode step 4: dec_core connected into layer_loop (sharing mem_sys, 5 decode instructions), decode_attn gets a full-beat load port.
# In order: regenerate layer_loop.v -> regressions of the changed modules (run_da / run_dam / run_kvw / run_dc) -> new test run_ld
#       -> prefill / Pi0.5 regression compared cycle by cycle with baseline_times.txt -> commit only if everything passes
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
grep -q run_ld.sh reg_all.sh || sed -i 's/ run_dc.sh / run_dc.sh run_ld.sh /' reg_all.sh
echo "run_ld in reg_all: $(grep -c run_ld.sh reg_all.sh)"
python3 mk_loop.py || { echo "error generating layer_loop.v"; exit 1; }
grep -c "dec_core #(" layer_loop.v
echo "== changed modules"
./run_da.sh  2>&1 | tee d4_da.txt
./run_dam.sh 2>&1 | tee d4_dam.txt
./run_kvw.sh 2>&1 | tee d4_kvw.txt
./run_dc.sh  2>&1 | tee d4_dc.txt
echo "== new test run_ld"
./run_ld.sh  2>&1 | tee d4_ld.txt
echo "== prefill / Pi0.5 regression, cycle-by-cycle comparison"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee d4_cmp.txt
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
for f in d4_da.txt d4_dam.txt d4_kvw.txt d4_dc.txt d4_ld.txt; do
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" $f; then echo "$f has failures"; ok=0; fi
done
n0=$(grep -c "all bit-identical" d4_da.txt); n1=$(grep -c "PASS=1 FAIL=0" d4_dam.txt); n2=$(grep -c "PASS=1 FAIL=0" d4_kvw.txt)
n3=$(grep -c "PASS=1 FAIL=0" d4_dc.txt); n4=$(grep -c "PASS=1 FAIL=0" d4_ld.txt)
echo "run_da $n0/5  run_dam $n1/6  run_kvw $n2/6  run_dc $n3/6  run_ld $n4/5"
[ "$n0" = 5 ] && [ "$n1" = 6 ] && [ "$n2" = 6 ] && [ "$n3" = 6 ] && [ "$n4" = 5 ] || ok=0
grep -q "all cycle-identical and passed" d4_cmp.txt || ok=0
if [ $ok = 1 ]; then
  git add -A && git commit -qm "decode step 4: dec_core connected into layer_loop (sharing mem_sys, decode instructions DARG/DCMD/DARGP/DARGT/DTOK), multi-layer multi-token bit-identical, prefill regression cycle-identical" && git log --oneline | head -1
else echo "not committing"; fi
