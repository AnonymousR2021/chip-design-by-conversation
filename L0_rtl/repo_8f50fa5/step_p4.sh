#!/bin/bash
# synthesis step 5: (1) the "shift" and "round + saturate" of the attention score / output stages and gemv's per-channel stage split into two stages;
#              (2) repair_timing added to the timing flow (same as ORFS), resynthesized on ASAP7.
# In order: all regressions of affected modules -> Pi0.5 cycle-by-cycle comparison -> commit only if all pass -> resynthesize
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
python3 mk_loop.py > /dev/null || exit 1
# first compile the changed files alone; stop right away on syntax errors
for v in decode_attn.v gemv_g128.v; do iverilog -g2012 -o /tmp/chk_$$.vvp $v > /tmp/chk_$$.txt 2>&1 || { echo "$v compile failed:"; head -20 /tmp/chk_$$.txt; exit 1; }; done; echo "compile check passed"
T="run_vu run_gv run_gvm run_da run_dam run_kvw run_dc run_ld run_pd"
for s in $T; do
  echo "== $s"; ./$s.sh 2>&1 | tee p4_$s.txt | grep -a -E "VU L=|GV NL=|GVM C=|DA DL=|DAM C=|KVW C=|DC C=|LD C=|PD R=|no result line|FAIL=[1-9]|ERROR|rror" | cut -c1-260
done
echo "== prefill / Pi0.5 regression, cycle-by-cycle comparison"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee p4_cmp.txt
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
for s in $T; do
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" p4_$s.txt; then echo "$s has failures"; ok=0; fi
done
c() { grep -a -c "$1" p4_$2.txt; }
r="vu $(c 'VU L=' run_vu)/5 gv $(c 'all bit-identical' run_gv)/5 gvm $(c 'PASS=1 FAIL=0' run_gvm)/6 da $(c 'DA DL=' run_da)/5 dam $(c 'PASS=1 FAIL=0' run_dam)/6 kvw $(c 'PASS=1 FAIL=0' run_kvw)/6 dc $(c 'PASS=1 FAIL=0' run_dc)/6 ld $(c 'PASS=1 FAIL=0' run_ld)/5 pd $(c 'PASS=1 FAIL=0' run_pd)/4"
echo "$r"
for x in $r; do case $x in */*) [ "${x%/*}" = "${x#*/}" ] || ok=0;; esac; done
grep -q "all cycle-identical and passed" p4_cmp.txt || ok=0
if [ $ok = 1 ]; then
  grep -qxF "syn/out*/" .gitignore 2>/dev/null || echo "syn/out*/" >> .gitignore
  git add -A && git commit -qm "synthesis step 5: attention / gemv shift and round-saturate split into stages; repair_timing added to the timing flow" && git log --oneline | head -1
  echo "== ASAP7 resynthesis (about 20-60 minutes)"
  rm -rf syn/out_asap7_v1; [ -d syn/out_asap7 ] && mv syn/out_asap7 syn/out_asap7_v1
  ./syn/run_s7.sh 2>&1 | grep -a -E "SYN|failed|exceeded"
  for m in vec gemv dattn; do [ -f syn/out_asap7/$m/sta.txt ] && cp syn/out_asap7/$m/sta.txt "${DL:-$HOME/Downloads}/sta8_$m.txt"; done
  echo "timing reports: Downloads/sta8_*.txt"
else
  echo "not committing and not synthesizing. Failure logs:"; for s in $T; do grep -aE "FAIL=[1-9]|rror|no result line" p4_$s.txt | head -5; done
  cp p4_run_*.txt "${DL:-$HOME/Downloads}/" 2>/dev/null
fi
