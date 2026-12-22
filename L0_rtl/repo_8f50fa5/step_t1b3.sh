#!/bin/bash
# T1b-3: all 15 buffers of kv_prep (attention pre-processing: QK-norm -> RoPE -> per-token quantization -> write Q / K^T / V layouts) changed to SRAM macros.
#   - RoPE needs x[b] and x[b+D/2] in one cycle: with QK-norm nbuf is split into front / back halves, full speed; without QK-norm both are in the same qmem/kmem, read over two cycles (DB/2 extra cycles per row).
#   - K^T transpose: used to copy a whole row into kbuf in one cycle; now written directly into C*SK small SRAM blocks during quantization; one extra final cycle K_FIN so done is given only after the last weight write has landed.
#   - Expected 5 more cycles per Q/K row (QK-norm) or DB/2+3 (no QK-norm), +1 per run. Verilator old/new comparison of 4 C/S combinations x random tasks all identical.
#   - run_qkn.sh (standalone kv_prep test, not in the baseline table) is also run and must pass.
#   Rules (T1b): results must be bit-identical; prefill cycles may change, but are printed and explained config by config, and become the new baseline after passing.
#   Expected: pj 2xM+1 more cycles each time, mlp 4xM+2 more cycles each time (M = rows). Verilator old/new comparison: 4 C/S combinations x random tasks all identical, increments exactly as expected.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for f in "kv_prep.v c5b8efd91c19e91be242b5d3cc1f8a62"; do set -- $f
  [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "$1 differs from my version, not overwriting"; tar czf "${DL:-$HOME/Downloads}/t1b3_src_now.tgz" kv_prep.v; exit 1; }
done
mkdir -p bak_t1b3 && cp kv_prep.v baseline_times.txt bak_t1b3/
restore() { cp bak_t1b3/kv_prep.v bak_t1b3/baseline_times.txt .; }
cp t1b3/kv_prep.v . && mkdir -p eq_t1b && cp t1b3/eq/* eq_t1b/
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; restore; exit 1; }
echo "compile check passed"
ok=1
chk() {   # $1 = script, $2 = previous output; results must pass; prints the cycle comparison
  ./$1.sh > t1b3_$1.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" t1b3_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" t1b3_$1.txt | head -4; return; fi
  echo "$1: all passed (bit-identical). Cycles last time -> now:"
  paste -d'|' <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $2) \
               <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" t1b3_$1.txt) \
    | awk -F'|' '{ if ($1 == $2) print "   " $1 "   (unchanged)"; else print "   " $1 "  ->  " $2 }'
}
chk run_ld t1b2_run_ld.txt; chk run_pd t1b2_run_pd.txt
if [ -f run_qkn.sh ]; then
  bash run_qkn.sh > t1b3_qkn.txt 2>&1
  n=$(grep -ac "QKNORM" t1b3_qkn.txt)
  if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" t1b3_qkn.txt; then echo "run_qkn (kv_prep standalone test, 5 groups): all passed"; else echo "run_qkn: $n/5 passed <<<"; ok=0; grep -aE "rror|ssert|FAIL=[1-9]|no result line" t1b3_qkn.txt | head -8; fi
fi
echo "== prefill / Pi0.5 regression (results must pass; cycle changes printed one by one)"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee t1b3_cmp.txt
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
grep -q "all passed" t1b3_cmp.txt || ok=0
if [ $ok = 1 ]; then
  cp new_times.txt baseline_times.txt
  git add kv_prep.v baseline_times.txt eq_t1b step_t1b3.sh && git commit -qm "T1b-3: kv_prep buffers changed to SRAM macros (synchronous read), bit-identical, new baseline" && git log --oneline | head -1
else echo "not committing, restoring the original files"; restore; exit 1; fi
