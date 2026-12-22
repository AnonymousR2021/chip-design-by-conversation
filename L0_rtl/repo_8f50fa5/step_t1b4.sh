#!/bin/bash
# T1b-4 (last T1b step): attn_top's qbuf (one row of softmax probabilities) changed to SRAM; layer_loop's program memory pmem / parameter table ptab / Q staging qstage changed to SRAM
#   (a section added at the end of mk_loop.py, layer_loop.v regenerated). The last three were already synchronous reads, timing cycle-identical; attn_top +1 cycle per run.
#   - decode (run_ld) and whole chip npu_top (run_top) must be cycle-identical. Verilator: attn_top old/new comparison of 6 C/S combinations all identical, all 3 mutations detected.
#   Rules (T1b): results must be bit-identical; prefill cycles may change, but are printed and explained config by config, and become the new baseline after passing.
#   Expected: pj 2xM+1 more cycles each time, mlp 4xM+2 more cycles each time (M = rows). Verilator old/new comparison: 4 C/S combinations x random tasks all identical, increments exactly as expected.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for f in "attn_top.v 1261c5aa5a92a3cc2319cbbaa2dbfbd9" "mk_loop.py 9a332ca1d4e0f5a86916b26bbfd4f5e0"; do set -- $f
  [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "$1 differs from my version, not overwriting"; tar czf "${DL:-$HOME/Downloads}/t1b4_src_now.tgz" attn_top.v mk_loop.py; exit 1; }
done
mkdir -p bak_t1b4 && cp attn_top.v mk_loop.py layer_loop.v lloop_regs.py baseline_times.txt bak_t1b4/
restore() { cp bak_t1b4/attn_top.v bak_t1b4/mk_loop.py bak_t1b4/layer_loop.v bak_t1b4/lloop_regs.py bak_t1b4/baseline_times.txt .; }
cp t1b4/attn_top.v t1b4/mk_loop.py . && { python3 mk_loop.py > /dev/null || { echo "mk_loop.py failed to run"; restore; exit 1; }; } && mkdir -p eq_t1b && cp t1b4/eq/* eq_t1b/
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; restore; exit 1; }
echo "compile check passed"
ok=1
chk() {   # $1 = script, $2 = previous output; results must pass; prints the cycle comparison
  ./$1.sh > t1b4_$1.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" t1b4_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" t1b4_$1.txt | head -4; return; fi
  echo "$1: all passed (bit-identical). Cycles last time -> now:"
  paste -d'|' <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $2) \
               <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" t1b4_$1.txt) \
    | awk -F'|' '{ if ($1 == $2) print "   " $1 "   (unchanged)"; else print "   " $1 "  ->  " $2 }'
}
chk run_ld t1b3_run_ld.txt; chk run_pd t1b3_run_pd.txt
echo "== whole chip npu_top (APB + AXI), must be identical to T1c line by line (incl. cycles)"
./run_top.sh > t1b4_top.txt 2>&1
a=$(grep -a -o "TOP C=.*" t1c_top.txt | md5sum); b=$(grep -a -o "TOP C=.*" t1b4_top.txt | md5sum); n=$(grep -ac "TOP C=" t1b4_top.txt)
if [ "$n" = 3 ] && [ "$a" = "$b" ] && ! grep -aqE "FAIL=[1-9]|AXI_ERROR|MEM_SYS_ERROR" t1b4_top.txt; then echo "run_top: 3/3 passed, identical to T1c line by line (incl. cycles)"; else echo "run_top: $n/3, differs from T1c or failed <<<"; ok=0; grep -a -o "TOP C=.*cycles per token \[[0-9, ]*\]" t1b4_top.txt; fi
if [ -f run_qkn.sh ]; then
  bash run_qkn.sh > t1b4_qkn.txt 2>&1
  n=$(grep -ac "QKNORM" t1b4_qkn.txt)
  if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" t1b4_qkn.txt; then echo "run_qkn (kv_prep standalone test, 5 groups): all passed"; else echo "run_qkn: $n/5 passed <<<"; ok=0; grep -aE "rror|ssert|FAIL=[1-9]|no result line" t1b4_qkn.txt | head -8; fi
fi
echo "== prefill / Pi0.5 regression (results must pass; cycle changes printed one by one)"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee t1b4_cmp.txt
b = [l.split() for l in open("baseline_times.txt") if l.strip()]
n = [l.split() for l in open("new_times.txt") if l.strip()]
bad = 0; cur = ""; k = 0; same = 0
if len(b) != len(n):
    print(f"line count differs: baseline {len(b)} lines, now {len(n)} lines"); bad += 1
for x, y in zip(b, n):
    if x[0] == "==":
        cur = x[1]; print(f"  {cur}"); continue
    k += 1
    if y[1:] != ["PASS=1", "FAIL=0"]:
        bad += 1; print(f"    #{k:<3d} now {' '.join(y[1:])}  <<< failed"); continue
    d = (float(y[0]) - float(x[0])) / 10
    if d == 0: same += 1
    print(f"    #{k:<3d} passed  simulation time {float(x[0]):>11.0f} -> {float(y[0]):>11.0f} ns  ({'unchanged' if d == 0 else f'{d:+.0f} cycles, {d * 10 / float(x[0]):+.2%}'})")
print(f"result: {k} configs, {'all passed (bit-identical)' if bad == 0 else f'{bad} failed'}; of which {same} with cycles unchanged")
PY
grep -q "all passed" t1b4_cmp.txt || ok=0
if [ $ok = 1 ]; then
  cp new_times.txt baseline_times.txt
  git add attn_top.v mk_loop.py layer_loop.v lloop_regs.py baseline_times.txt eq_t1b step_t1b4.sh && git commit -qm "T1b-4: attn_top qbuf + layer_loop pmem/ptab/qstage changed to SRAM macros, bit-identical; T1b complete" && git log --oneline | head -1
else echo "not committing, restoring the original files"; restore; exit 1; fi
