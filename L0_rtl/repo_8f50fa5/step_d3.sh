#!/bin/bash
# decode step 3, second half: dec_core. In order: dec_ref self-check (cal mode added) -> gemv changed (full-beat x write port), rerun run_gv / run_gvm -> run_dc
cd ~/chip3; source ~/chip/venv/bin/activate
grep -q run_dc.sh reg_all.sh || sed -i 's/ run_kvw.sh / run_kvw.sh run_dc.sh /' reg_all.sh
echo "run_dc in reg_all: $(grep -c run_dc.sh reg_all.sh)"
python3 dec_ref.py 2>&1 | tail -1 | tee d3_ref.txt
./run_gv.sh  2>&1 | tee d3_gv.txt
./run_gvm.sh 2>&1 | tee d3_gvm.txt
./run_dc.sh  2>&1 | tee d3_dc.txt
ok=1
grep -q "all bit-identical to the prefill reference" d3_ref.txt || { echo "dec_ref self-check failed"; ok=0; }
for f in d3_gv.txt d3_gvm.txt d3_dc.txt; do
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" $f; then echo "$f has failures"; ok=0; fi
done
[ "$(grep -c 'FAIL=0' d3_gv.txt)" -ge 1 ] || { echo "run_gv has no pass line"; ok=0; }
n1=$(grep -c "PASS=1 FAIL=0" d3_gvm.txt); n2=$(grep -c "PASS=1 FAIL=0" d3_dc.txt)
echo "run_gvm passed $n1 / 6, run_dc passed $n2 / 6"
[ "$n1" = 6 ] && [ "$n2" = 6 ] || ok=0
if [ $ok = 1 ]; then
  git add -A && git commit -qm "decode step 3: dec_core (vec_unit + gemv + decode_attn + kv_wr sharing mem_sys), one Qwen3 decode layer over several tokens bit-identical" && git log --oneline | head -1
else echo "not committing"; fi
