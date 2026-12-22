#!/bin/bash
# P3 (vector side v2 step 3: inter-row pipelining / batch streaming):
#   1) nq_top / pj_top / mlp_top: normalize+quantize changed into a two-stage pipeline (previous row's second pass + next row's first pass at the same time), rowquant results queued (QD=1).
#   2) kv_prep: batch streaming. At most 16 tokens per batch; the two QK-norm passes / RoPE / two quantization passes each run over the whole batch back to back; rmsnorm / rowquant get a batch mode
#      (QD=2: each row's result stored by in-batch index, rowquant division changed into a 23-stage pipeline); quantization outputs written directly to A / K^T / scales / KV export by (token, beat) counters.
#   3) attn_top: softmax batch streaming (16 rows per batch: row max for the whole batch first, then the second pass row by row), softmax's 1/Z division changed into a 17-stage pipeline.
#   Each module's original mode (QD=0) is cycle-identical to the original; locally (iverilog + cocotb, same tests as yours) all regressions pass;
#   Verilator old/new transaction-by-transaction comparison (write order and content of each port): kv_prep 18 groups / attn_top 15 groups / nq,pj,mlp 8 groups each, 0 errors; every new mechanism mutation-tested (breaking it must report an error).
#   Rules: results bit-identical; prefill cycles drop (printed one by one as the new baseline); decode / whole chip cycle-identical.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
RTL="rowquant.v rmsnorm.v nq_top.v pj_top.v mlp_top.v kv_prep.v softmax.v attn_top.v"
TST="test_nq.py test_mlp.py test_lc.py test_ls.py"
for f in "rowquant.v b9442a372b4e8f25f10826a8e2a3fc29" "rmsnorm.v 415377acc09cd9c22572f4bad438f9f7" "nq_top.v b3983f7b50e9dc3efea2496c9d97139b" \
         "pj_top.v e104a4ebca5f93d13ce45998307f609d" "mlp_top.v 1a09d89a3f426db7771de98603a2a22b" "kv_prep.v a34eda59beb42f9f1c429bf17dbb9795" \
         "softmax.v 41794650d64366c9daf1ec50782df7a2" "attn_top.v 6003a24b1bd8ad209323b43d20d75b57"; do set -- $f
  [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "$1 differs from my version, not overwriting (current files packed to Downloads/p3_src_now.tgz)"; tar czf "${DL:-$HOME/Downloads}/p3_src_now.tgz" $RTL $TST; exit 1; }
done
mkdir -p bak_p3 && cp $RTL $TST baseline_times.txt bak_p3/
restore() { for f in $RTL $TST baseline_times.txt; do cp bak_p3/$f .; done; python3 mk_loop.py > /dev/null; }
cp p3/*.v . && python3 p3/patch_tests.py && python3 mk_loop.py > /dev/null || { echo "replacement / generation failed"; restore; exit 1; }
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; restore; exit 1; }
[ -s /tmp/chk_$$.txt ] && { echo "compile warnings:"; head -8 /tmp/chk_$$.txt; }
echo "compile check passed"
ok=1
chk() {   # $1 = script, $2 = previous output; results must pass; prints the cycle comparison
  ./$1.sh > p3_$1.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" p3_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" p3_$1.txt | head -4; return; fi
  echo "$1: all passed (bit-identical). Cycles last time -> now:"
  paste -d'|' <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $2) \
               <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" p3_$1.txt) \
    | awk -F'|' '{ if ($1 == $2) print "   " $1 "   (unchanged)"; else print "   " $1 "  ->  " $2 }'
}
chk run_ld p2_run_ld.txt; chk run_pd p2_run_pd.txt
# decode must be cycle-identical: run_ld's cycles per token, run_pd's decode cycles
a=$(grep -a -oE "cycles per token \[[0-9, ]*\]" p2_run_ld.txt | md5sum); b=$(grep -a -oE "cycles per token \[[0-9, ]*\]" p3_run_ld.txt | md5sum)
[ "$a" = "$b" ] || { echo "run_ld cycles changed <<<"; ok=0; }
a=$(grep -a -oE "decode [0-9]+ cycles" p2_run_pd.txt | md5sum); b=$(grep -a -oE "decode [0-9]+ cycles" p3_run_pd.txt | md5sum)
[ "$a" = "$b" ] || { echo "run_pd decode cycles changed <<<"; ok=0; }
echo "== whole chip npu_top (APB + AXI), must be identical to last time line by line (incl. cycles)"
./run_top.sh > p3_top.txt 2>&1
a=$(grep -a -o "TOP C=.*" p2_top.txt | md5sum); b=$(grep -a -o "TOP C=.*" p3_top.txt | md5sum); n=$(grep -ac "TOP C=" p3_top.txt)
if [ "$n" = 3 ] && [ "$a" = "$b" ] && ! grep -aqE "FAIL=[1-9]|AXI_ERROR|MEM_SYS_ERROR" p3_top.txt; then echo "run_top: 3/3 passed, identical to last time line by line (incl. cycles)"; else echo "run_top: $n/3, differs from last time or failed <<<"; ok=0; grep -a -o "TOP C=.*cycles per token \[[0-9, ]*\]" p3_top.txt; fi
bash run_qkn.sh > p3_qkn.txt 2>&1
n=$(grep -ac "QKNORM" p3_qkn.txt)
if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" p3_qkn.txt; then echo "run_qkn (kv_prep standalone test, 5 groups): all passed"; else echo "run_qkn: $n/5 passed <<<"; ok=0; grep -aE "rror|ssert|FAIL=[1-9]|no result line" p3_qkn.txt | head -8; fi
echo "== kv_prep one beat per head / zero-padded head dim / S=4,8: 6 groups"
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
python3 - <<'PY' | tee p3_cmp.txt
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
grep -q "all passed" p3_cmp.txt || ok=0
if [ $ok = 1 ]; then
  cp new_times.txt baseline_times.txt
  git add $RTL $TST baseline_times.txt layer_loop.v step_p3.sh p3/ && git commit -qm "P3: inter-row pipelining (nq/pj/mlp) + batch streaming (kv_prep, softmax); bit-identical, new prefill cycle baseline" && git log --oneline | head -1
else echo "not committing, restoring the original files"; restore; exit 1; fi
echo "== synthesize pf_nq / pf_pj / pf_mlp / pf_kv / pf_attn (about 40-80 minutes)"
export SYN_CG=1 SYN_OUTD=syn/out_p3 SYN_TLIM=3600 SYN_NPATH=8
./syn/run_s7.sh pf_nq pf_pj pf_mlp pf_kv pf_attn > /dev/null 2>&1; cp syn/s7_out.txt p3_b1.txt
grep -a -o "SYN\[asap7\] pf_[a-z]* .*" p3_b1.txt | sed -E 's/\(.*\)://' | cut -c1-160
for k in pf_nq pf_pj pf_mlp pf_kv pf_attn; do echo "-- slowest paths of $k:"; head -4 syn/out_p3/$k/paths.txt 2>/dev/null; done
tar czf "${DL:-$HOME/Downloads}/p3_paths.tgz" syn/out_p3/*/sta.txt syn/out_p3/*/paths.txt p3_b1.txt p3_cmp.txt 2>/dev/null && echo "packed: Downloads/p3_paths.tgz"
