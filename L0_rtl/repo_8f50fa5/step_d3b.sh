cd ~/chip3; source ~/chip/venv/bin/activate
python3 fix_d3.py && echo "5481b1ec455fbbdb2b1df77460514e05  test_dc.py" | md5sum -c || exit 1
./run_dc.sh 2>&1 | tee d3_dc.txt
ok=1
grep -q "all bit-identical to the prefill reference" d3_ref.txt || ok=0
[ "$(grep -c 'all bit-identical' d3_gv.txt)" = 5 ] || { echo "run_gv is not 5/5"; ok=0; }
[ "$(grep -c 'PASS=1 FAIL=0' d3_gvm.txt)" = 6 ] || { echo "run_gvm is not 6/6"; ok=0; }
grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" d3_dc.txt && ok=0
n=$(grep -c "PASS=1 FAIL=0" d3_dc.txt); echo "run_dc passed $n / 6"; [ "$n" = 6 ] || ok=0
if [ $ok = 1 ]; then
  git add -A && git commit -qm "decode step 3: dec_core (vec_unit + gemv + decode_attn + kv_wr sharing mem_sys), one Qwen3 decode layer over several tokens bit-identical" && git log --oneline | head -1
else echo "not committing"; fi
