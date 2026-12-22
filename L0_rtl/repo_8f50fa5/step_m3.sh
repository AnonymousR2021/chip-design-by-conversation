#!/bin/bash
# storage step 3: gemv's x buffer read one cycle early (prefetch), vector-unit SRAM reads registered once; commit after the regression passes and rerun ASAP7 synthesis.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
python3 mk_loop.py > /dev/null || exit 1
for v in gemv_g128.v "rmsnorm.v rowquant.v vec_misc.v vec_unit.v"; do iverilog -g2012 -o /tmp/chk_$$.vvp $v > /tmp/chk_$$.txt 2>&1 || { echo "$v compile failed:"; head -20 /tmp/chk_$$.txt; exit 1; }; done; echo "compile check passed"
T="run_vu run_gv run_gvm run_da run_dam run_kvw run_dc run_ld run_pd"
for s in $T; do
  echo "== $s"; ./$s.sh 2>&1 | tee m3_$s.txt | grep -a -E "VU L=|GV NL=|GVM C=|DA DL=|DAM C=|KVW C=|DC C=|LD C=|PD R=|no result line|FAIL=[1-9]|ERROR|rror" | cut -c1-260
done
echo "== prefill / Pi0.5 regression, cycle-by-cycle comparison"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee m3_cmp.txt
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
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" m3_$s.txt; then echo "$s has failures"; ok=0; fi
done
c() { grep -a -c "$1" m3_$2.txt; }
r="vu $(c 'VU L=' run_vu)/5 gv $(c 'all bit-identical' run_gv)/5 gvm $(c 'PASS=1 FAIL=0' run_gvm)/6 da $(c 'DA DL=' run_da)/5 dam $(c 'PASS=1 FAIL=0' run_dam)/6 kvw $(c 'PASS=1 FAIL=0' run_kvw)/6 dc $(c 'PASS=1 FAIL=0' run_dc)/6 ld $(c 'PASS=1 FAIL=0' run_ld)/5 pd $(c 'PASS=1 FAIL=0' run_pd)/4"
echo "$r"
for x in $r; do case $x in */*) [ "${x%/*}" = "${x#*/}" ] || ok=0;; esac; done
grep -q "all cycle-identical and passed" m3_cmp.txt || ok=0
if [ $ok = 1 ]; then
  git add -A && git commit -qm "storage step 3: gemv x buffer prefetch, vector-unit SRAM reads registered once (results bit-identical)" && git log --oneline | head -1
  echo "== ASAP7 + SRAM macro resynthesis (about 20-60 minutes)"
  rm -rf syn/out_asap7_v3; [ -d syn/out_asap7 ] && mv syn/out_asap7 syn/out_asap7_v3
  ./syn/run_s7.sh 2>&1 | grep -a -E "SYN|failed|exceeded|black box" | cut -c1-700
  for m in vec gemv dattn; do [ -f syn/out_asap7/$m/sta.txt ] && cp syn/out_asap7/$m/sta.txt "${DL:-$HOME/Downloads}/sta10_$m.txt"; done
  echo "timing reports: Downloads/sta10_*.txt"
else
  echo "not committing. Failure logs:"; for s in $T; do grep -aE "FAIL=[1-9]|rror|no result line" m3_$s.txt | head -8; done
fi
