#!/bin/bash
# P2 (vector side v2 step 2):
#   1) Q/K/V projections share one normalize+quantize: nq_top adds cfg_skipv; the K / V projections of the same layer (jb = 1, 2) start the GEMM directly from the result computed for Q in A storage.
#   2) support for head dim <= C (full size C = 128: Qwen3 head dim 128 = one beat; zero-padded 64 / 72 etc. also work): kv_prep adds "in-beat RoPE"
#      (with cfg_db = 1 one read per beat, shift down D/2 lanes to pair, shift back up after computing, clear lanes from D on; pairing distance cfg_rh = D/2). The layer fixes cfg_rh = C/2 for now.
#      Also fixed a V-buffer same-cycle read/write problem that appears only with "one beat per head" (never exercised before).
#   Local (iverilog + cocotb, same tests as yours): all regressions pass; 6 new kv_prep test groups (one beat per head, zero-padded head dims 2/4/6, S = 4/8) pass;
#   Verilator old/new comparison: with head dim >= 2C kv_prep results and cycles exactly unchanged.
#   Rules: results bit-identical; prefill cycles drop (printed one by one as the new baseline); decode / whole chip cycle-identical.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for f in "nq_top.v 2ecfd1220f5f0711ff618d764e8b1e1d" "kv_prep.v 96cc5371f3d322279d957a08eeb01057" "attn_block.v 8f4fd4dfdf5f29617f084748ab331263" "layer_seq.v 931ea995b8827eef0d6c4d547db6b082" "layer_core.v 7057c22b54e549ec6af4fa0a6822ac9c" "test_qkn.py 7a1fe68b1346488b213785a30168d0f9" ; do set -- $f
  [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "$1 differs from my version, not overwriting (current files packed to Downloads/p2_src_now.tgz)"; tar czf "${DL:-$HOME/Downloads}/p2_src_now.tgz" nq_top.v kv_prep.v attn_block.v layer_seq.v layer_core.v test_qkn.py; exit 1; }
done
mkdir -p bak_p2 && cp nq_top.v kv_prep.v attn_block.v layer_seq.v layer_core.v test_qkn.py baseline_times.txt bak_p2/
restore() { for f in nq_top.v kv_prep.v attn_block.v layer_seq.v layer_core.v test_qkn.py baseline_times.txt; do cp bak_p2/$f .; done; python3 mk_loop.py > /dev/null; }
cp p2/nq_top.v p2/kv_prep.v p2/attn_block.v p2/test_qkn.py . && python3 p2/patch_layer.py && python3 mk_loop.py > /dev/null || { echo "replacement / generation failed"; restore; exit 1; }
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; restore; exit 1; }
echo "compile check passed"
ok=1
chk() {   # $1 = script, $2 = previous output; results must pass; prints the cycle comparison
  ./$1.sh > p2_$1.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" p2_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" p2_$1.txt | head -4; return; fi
  echo "$1: all passed (bit-identical). Cycles last time -> now:"
  paste -d'|' <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $2) \
               <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" p2_$1.txt) \
    | awk -F'|' '{ if ($1 == $2) print "   " $1 "   (unchanged)"; else print "   " $1 "  ->  " $2 }'
}
chk run_ld p1_run_ld.txt; chk run_pd p1_run_pd.txt
echo "== whole chip npu_top (APB + AXI), must be identical to last time line by line (incl. cycles)"
./run_top.sh > p2_top.txt 2>&1
a=$(grep -a -o "TOP C=.*" p1_top.txt | md5sum); b=$(grep -a -o "TOP C=.*" p2_top.txt | md5sum); n=$(grep -ac "TOP C=" p2_top.txt)
if [ "$n" = 3 ] && [ "$a" = "$b" ] && ! grep -aqE "FAIL=[1-9]|AXI_ERROR|MEM_SYS_ERROR" p2_top.txt; then echo "run_top: 3/3 passed, identical to last time line by line (incl. cycles)"; else echo "run_top: $n/3, differs from last time or failed <<<"; ok=0; grep -a -o "TOP C=.*cycles per token \[[0-9, ]*\]" p2_top.txt; fi
if [ -f run_qkn.sh ]; then
  bash run_qkn.sh > p2_qkn.txt 2>&1
  n=$(grep -ac "QKNORM" p2_qkn.txt)
  if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" p2_qkn.txt; then echo "run_qkn (kv_prep standalone test, 5 groups): all passed"; else echo "run_qkn: $n/5 passed <<<"; ok=0; grep -aE "rror|ssert|FAIL=[1-9]|no result line" p2_qkn.txt | head -8; fi
fi
echo "== kv_prep new modes (one beat per head / zero-padded head dim / S=4,8): 6 groups"
export EXTRA_V="$(grep -lE "^[[:space:]]*module[[:space:]]+(rope|rowquant)[[:space:]]*[#(]" $PWD/*.v | sort -u | tr "\n" " ")"
nx=0
for c in "4 8 2 1 2 8" "4 8 2 1 3 6" "4 8 4 1 9 4" "4 4 8 1 5 4" "4 8 8 1 6 6" "4 8 8 2 7 16"; do
  set -- $c; rm -rf sim_build_qkn results.xml
  QK_R=$1 QK_C=$2 QK_S=$3 QK_DB=$4 QK_SEED=$5 QK_D=$6 make -f Makefile.qkn > qkn_x.log 2>&1
  if grep -aq "TESTS=1 PASS=1" qkn_x.log; then nx=$((nx+1)); else echo "   R=$1 C=$2 S=$3 DB=$4 D=$6 failed <<<"; grep -a -m2 "AssertionError: \|Error" qkn_x.log | cut -c1-200; ok=0; fi
done
echo "   passed $nx / 6"
echo "== prefill / Pi0.5 regression (results must pass; cycle changes printed one by one)"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee p2_cmp.txt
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
grep -q "all passed" p2_cmp.txt || ok=0
if [ $ok = 1 ]; then
  cp new_times.txt baseline_times.txt
  git add nq_top.v kv_prep.v attn_block.v layer_seq.v layer_core.v layer_loop.v test_qkn.py baseline_times.txt step_p2.sh p2/ && git commit -qm "P2: QKV share normalization (cfg_skipv), kv_prep in-beat RoPE + zero-padded head dims; bit-identical, new prefill cycle baseline" && git log --oneline | head -1
else echo "not committing, restoring the original files"; restore; exit 1; fi
echo "== synthesize pf_nq / pf_kv (about 15-30 minutes)"
export SYN_CG=1 SYN_OUTD=syn/out_p2 SYN_TLIM=3600 SYN_NPATH=8
./syn/run_s7.sh pf_nq pf_kv > /dev/null 2>&1; cp syn/s7_out.txt p2_b1.txt
grep -a -o "SYN\[asap7\] pf_[a-z]* .*" p2_b1.txt | sed -E 's/\(.*\)://' | cut -c1-160
for k in pf_nq pf_kv; do echo "-- slowest paths of $k:"; head -4 syn/out_p2/$k/paths.txt 2>/dev/null; done
tar czf "${DL:-$HOME/Downloads}/p2_paths.tgz" syn/out_p2/*/sta.txt syn/out_p2/*/paths.txt p2_b1.txt p2_cmp.txt 2>/dev/null && echo "packed: Downloads/p2_paths.tgz"
