#!/bin/bash
# T1b-2: buffers of pj_top (xmem / rin / qbuf) and mlp_top (xmem / gmem / bmem / ybuf / gbuf / qbuf) changed to SRAM macros (synchronous read).
#   test_mlp.py: the internal probe used to read the A write data in the same cycle as ST_WR; with qbuf in SRAM the A write is one cycle later and the first cycle's data is X -> changed to read along with aw_we (same check criteria).
#   Rules (T1b): results must be bit-identical; prefill cycles may change, but are printed and explained config by config, and become the new baseline after passing.
#   Expected: pj 2xM+1 more cycles each time, mlp 4xM+2 more cycles each time (M = rows). Verilator old/new comparison: 4 C/S combinations x random tasks all identical, increments exactly as expected.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for f in "pj_top.v 6a29c0844fb91fe18d238640145b8fb2" "mlp_top.v bec5b1a6abe0128419e055e8e1b49409" "test_mlp.py 43ba1ac60b0d68d95dc528a371c8a023"; do set -- $f
  [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "$1 differs from my version, not overwriting"; tar czf "${DL:-$HOME/Downloads}/t1b2_src_now.tgz" pj_top.v mlp_top.v test_mlp.py; exit 1; }
done
mkdir -p bak_t1b2 && cp pj_top.v mlp_top.v test_mlp.py baseline_times.txt bak_t1b2/
restore() { cp bak_t1b2/pj_top.v bak_t1b2/mlp_top.v bak_t1b2/test_mlp.py bak_t1b2/baseline_times.txt .; }
cp t1b2/pj_top.v t1b2/mlp_top.v t1b2/test_mlp.py . && mkdir -p eq_t1b && cp t1b2/eq/* eq_t1b/
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; restore; exit 1; }
echo "compile check passed"
ok=1
chk() {   # $1 = script, $2 = previous output; results must pass; prints the cycle comparison
  ./$1.sh > t1b2_$1.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" t1b2_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" t1b2_$1.txt | head -4; return; fi
  echo "$1: all passed (bit-identical). Cycles last time -> now:"
  paste -d'|' <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $2) \
               <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" t1b2_$1.txt) \
    | awk -F'|' '{ if ($1 == $2) print "   " $1 "   (unchanged)"; else print "   " $1 "  ->  " $2 }'
}
chk run_ld t1b1_run_ld.txt; chk run_pd t1b1_run_pd.txt
echo "== prefill / Pi0.5 regression (results must pass; cycle changes printed one by one)"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee t1b2_cmp.txt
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
grep -q "all passed" t1b2_cmp.txt || ok=0
if [ $ok = 1 ]; then
  cp new_times.txt baseline_times.txt
  git add pj_top.v mlp_top.v test_mlp.py baseline_times.txt eq_t1b step_t1b2.sh && git commit -qm "T1b-2: pj_top / mlp_top buffers changed to SRAM macros (synchronous read), bit-identical, new baseline" && git log --oneline | head -1
else echo "not committing, restoring the original files"; restore; exit 1; fi
