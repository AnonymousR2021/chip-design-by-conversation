#!/bin/bash
# P3b (timing fixes, results and cycles essentially unchanged):
#   1) rowquant queue mode (used by nq / pj / mlp): the queue-head inv changed to a registered copy, the multiplier takes it straight from a flip-flop (cycle-identical to P3, 0 errors in a local 200k-cycle random comparison).
#   2) kv_prep: computing the tokens per batch (16 multiply-compares) split into three register stages; after start wait 3 cycles first (3 extra cycles per kv_prep).
#   P3 synthesis: nq 898 / pj 896 / mlp 860 / kv 850 MHz; these two are exactly the slowest paths.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for f in "rowquant.v 5bde0dd940eedeab643f475d3c7edbc5" "kv_prep.v 9ce3e5077b3a4464ab16a6fded0e2a31"; do set -- $f
  [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "$1 differs from my version, not overwriting"; exit 1; }
done
mkdir -p bak_p3b && cp rowquant.v kv_prep.v baseline_times.txt bak_p3b/
restore() { for f in rowquant.v kv_prep.v baseline_times.txt; do cp bak_p3b/$f .; done; }
cp p3b/*.v . || { restore; exit 1; }
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; restore; exit 1; }
echo "compile check passed"
ok=1
chk() {   # $1 = script, $2 = previous output; results must pass; prints the cycle comparison
  ./$1.sh > p3b_$1.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" p3b_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" p3b_$1.txt | head -4; return; fi
  echo "$1: all passed (bit-identical). Cycles last time -> now:"
  paste -d'|' <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $2) \
               <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" p3b_$1.txt) \
    | awk -F'|' '{ if ($1 == $2) print "   " $1 "   (unchanged)"; else print "   " $1 "  ->  " $2 }'
}
chk run_ld p3_run_ld.txt; chk run_pd p3_run_pd.txt
a=$(grep -a -oE "cycles per token \[[0-9, ]*\]" p3_run_ld.txt | md5sum); b=$(grep -a -oE "cycles per token \[[0-9, ]*\]" p3b_run_ld.txt | md5sum)
[ "$a" = "$b" ] || { echo "run_ld cycles changed <<<"; ok=0; }
a=$(grep -a -oE "decode [0-9]+ cycles" p3_run_pd.txt | md5sum); b=$(grep -a -oE "decode [0-9]+ cycles" p3b_run_pd.txt | md5sum)
[ "$a" = "$b" ] || { echo "run_pd decode cycles changed <<<"; ok=0; }
echo "== whole chip npu_top, must be identical to last time line by line (incl. cycles)"
./run_top.sh > p3b_top.txt 2>&1
a=$(grep -a -o "TOP C=.*" p3_top.txt | md5sum); b=$(grep -a -o "TOP C=.*" p3b_top.txt | md5sum); n=$(grep -ac "TOP C=" p3b_top.txt)
if [ "$n" = 3 ] && [ "$a" = "$b" ] && ! grep -aqE "FAIL=[1-9]|AXI_ERROR|MEM_SYS_ERROR" p3b_top.txt; then echo "run_top: 3/3 passed, identical to last time line by line"; else echo "run_top: $n/3 <<<"; ok=0; fi
bash run_qkn.sh > p3b_qkn.txt 2>&1
n=$(grep -ac "QKNORM" p3b_qkn.txt)
if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" p3b_qkn.txt; then echo "run_qkn: 5/5 passed"; else echo "run_qkn: $n/5 <<<"; ok=0; fi
export EXTRA_V="$(grep -lE "^[[:space:]]*module[[:space:]]+(rope|rowquant)[[:space:]]*[#(]" $PWD/*.v | sort -u | tr "\n" " ")"
nx=0
for c in "4 8 2 1 2 8" "4 8 2 1 3 6" "4 8 4 1 9 4" "4 4 8 1 5 4" "4 8 8 1 6 6" "4 8 8 2 7 16"; do
  set -- $c; rm -rf sim_build_qkn results.xml
  QK_R=$1 QK_C=$2 QK_S=$3 QK_DB=$4 QK_SEED=$5 QK_D=$6 make -f Makefile.qkn > qkn_x.log 2>&1
  if grep -aq "TESTS=1 PASS=1" qkn_x.log; then nx=$((nx+1)); else echo "   R=$1 C=$2 S=$3 DB=$4 D=$6 failed <<<"; ok=0; fi
done
echo "kv_prep one beat per head / zero-padded / S=4,8: passed $nx / 6"
echo "== prefill regression"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee p3b_cmp.txt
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
grep -q "all passed" p3b_cmp.txt || ok=0
if [ $ok = 1 ]; then
  cp new_times.txt baseline_times.txt
  git add rowquant.v kv_prep.v baseline_times.txt step_p3b.sh p3b/ && git commit -qm "P3b: timing fixes (rowquant queue-head inv registered, kv_prep batch size in three register stages); bit-identical" && git log --oneline | head -1
else echo "not committing, restoring the original files"; restore; exit 1; fi
echo "== synthesize pf_nq / pf_pj / pf_mlp / pf_kv (about 30-60 minutes)"
export SYN_CG=1 SYN_OUTD=syn/out_p3b SYN_TLIM=3600 SYN_NPATH=8
./syn/run_s7.sh pf_nq pf_pj pf_mlp pf_kv > /dev/null 2>&1; cp syn/s7_out.txt p3b_b1.txt
grep -a -o "SYN\[asap7\] pf_[a-z]* .*" p3b_b1.txt | grep -o "pf_[a-z]* ([a-z_]*\|after timing repair [0-9]* MHz (slack [-0-9.]*ns" | paste - -
for k in pf_nq pf_pj pf_mlp pf_kv; do echo "-- slowest paths of $k:"; head -4 syn/out_p3b/$k/paths.txt 2>/dev/null; done
tar czf "${DL:-$HOME/Downloads}/p3b_paths.tgz" syn/out_p3b/*/sta.txt syn/out_p3b/*/paths.txt p3b_b1.txt p3b_cmp.txt 2>/dev/null && echo "packed: Downloads/p3b_paths.tgz"
