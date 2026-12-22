#!/bin/bash
# Vector-unit rework V1a (power; results and cycles unchanged):
#   1) vec_unit's 6 SRAMs read only in cycles that need the data (re used to be always 1); dec_core makes the external read port not read either when not moving vmem (vx_hold);
#   2) read registers, the element-wise pipeline, and the data registers of rmsnorm / rowquant / rope update only on valid cycles (GATE=1, turned on only inside vec_unit;
#      the instances used by prefill keep GATE=0, exactly as before), so they can all be clock-gated in synthesis.
#   Already compared old/new cycle by cycle with Verilator on my side (L=2/4/8, 9 random seeds x 300 random operations): busy/done, vmem write port,
#   external reads and sfile identical in every cycle.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
ok=1
while read h f; do
  [ "$(md5sum < $f | cut -d' ' -f1)" = "$h" ] || { echo "$f differs from my version, not overwriting"; ok=0; }
done <<'M'
a111524751a77ff08fe785af6735046f vec_unit.v
3e5f381483da9e22a3b2e880a2fd667e rmsnorm.v
f9ef063ec240dbfba5cfc266bb2eb05d rowquant.v
4ea3884602843d54dc2eaa9be51809f9 vec_misc.v
edfcbe35a9efc9540d583a20542f5067 dec_core.v
M
if [ $ok = 0 ]; then
  tar czf "${DL:-$HOME/Downloads}/vec_src_now.tgz" vec_unit.v rmsnorm.v rowquant.v vec_misc.v dec_core.v
  echo "current files packed to Downloads/vec_src_now.tgz, please send it to me"; exit 1
fi
mkdir -p bak_v1a && cp vec_unit.v rmsnorm.v rowquant.v vec_misc.v dec_core.v bak_v1a/
cp v1a/*.v .
iverilog -g2012 -o /tmp/chk_$$.vvp -I. dec_core.v vec_unit.v rmsnorm.v rowquant.v vec_misc.v gemv_g128.v decode_attn.v mem_sys.v ms_rd.v kv_wr.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; cp bak_v1a/*.v .; exit 1; }
echo "compile check passed"
T="run_vu run_gv run_gvm run_da run_dam run_kvw run_dc run_ld run_pd"
for s in $T; do
  echo "== $s"; ./$s.sh 2>&1 | tee v1a_$s.txt | grep -a -E "VU L=|GV NL=|GVM C=|DA DL=|DAM C=|KVW C=|DC C=|LD C=|PD R=|no result line|FAIL=[1-9]|ERROR|rror" | cut -c1-200
done
echo "== decode regression: result lines compared line by line with last time (m3) (cycle counts must be the same)"
for s in run_vu run_dc run_ld run_pd; do
  if [ -f m3_$s.txt ]; then
    a=$(grep -a -E "VU L=|DC C=|LD C=|PD R=" m3_$s.txt | sed 's/^[0-9.]*ns *//' | md5sum); b=$(grep -a -E "VU L=|DC C=|LD C=|PD R=" v1a_$s.txt | sed 's/^[0-9.]*ns *//' | md5sum)
    [ "$a" = "$b" ] && echo "$s: identical to last time line by line" || { echo "$s: differs from last time <<<"; ok=0; diff <(grep -a -E "VU L=|DC C=|LD C=|PD R=" m3_$s.txt | sed 's/^[0-9.]*ns *//') <(grep -a -E "VU L=|DC C=|LD C=|PD R=" v1a_$s.txt | sed 's/^[0-9.]*ns *//') | head -6; }
  else echo "$s: no previous result (m3_$s.txt), comparison skipped"; fi
done
echo "== prefill / Pi0.5 regression, cycle-by-cycle comparison"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee v1a_cmp.txt
b = [l.split() for l in open("baseline_times.txt") if l.strip()]
n = [l.split() for l in open("new_times.txt") if l.strip()]
bad = 0; cur = ""; k = 0
if len(b) != len(n):
    print(f"line count differs: baseline {len(b)} lines, now {len(n)} lines"); bad += 1
for x, y in zip(b, n):
    if x[0] == "==":
        cur = x[1]; continue
    k += 1
    if not ((y[0] == x[0]) and y[1:] == ["PASS=1", "FAIL=0"]):
        bad += 1; print(f"  {cur:16s} baseline {x[0]:>11s}  now {y[0]:>11s}  {' '.join(y[1:])}  <<< not identical")
print(f"result: {k} configs, {'all cycle-identical and passed' if bad == 0 else f'{bad} mismatches'}")
PY
for s in $T; do
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" v1a_$s.txt; then echo "$s has failures"; ok=0; fi
done
c() { grep -a -c "$1" v1a_$2.txt; }
r="vu $(c 'VU L=' run_vu)/5 gv $(c 'all bit-identical' run_gv)/5 gvm $(c 'PASS=1 FAIL=0' run_gvm)/6 da $(c 'DA DL=' run_da)/5 dam $(c 'PASS=1 FAIL=0' run_dam)/6 kvw $(c 'PASS=1 FAIL=0' run_kvw)/6 dc $(c 'PASS=1 FAIL=0' run_dc)/6 ld $(c 'PASS=1 FAIL=0' run_ld)/5 pd $(c 'PASS=1 FAIL=0' run_pd)/4"
echo "$r"
for x in $r; do case $x in */*) [ "${x%/*}" = "${x#*/}" ] || ok=0;; esac; done
grep -q "all cycle-identical and passed" v1a_cmp.txt || ok=0
if [ $ok = 1 ]; then
  git add vec_unit.v rmsnorm.v rowquant.v vec_misc.v dec_core.v step_v1a.sh && git commit -qm "vector unit V1a: SRAM read on demand, data registers updated on valid cycles (results and cycles unchanged)" && git log --oneline | head -1
else
  echo "not committing, restoring the original files (backup in bak_v1a/)"; cp bak_v1a/*.v .
fi
