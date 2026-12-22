#!/bin/bash
# N1a fix: in the last step_n1a.sh the count of "R1/R2 new-feature tests" was wrong (only 4 of run_r2's 10 groups print the words "bit-identical"; should count FAIL=0),
# all other checks passed. Here the last output is rechecked (no simulation rerun); after passing, replace the files, compile check, commit, then synthesize.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
RTL="rmsnorm.v nq_top.v mlp_top.v outfuse3.v tile5.v gemm_top5.v vec_misc.v"
PY="al_ref.py test_mlp.py test_nq.py test_lc.py"
NEW="test_rnch.py Makefile.rnch run_n1a.sh run_n1a_nq.sh run_n1a_mlp.sh run_n1a_lc.sh"
ok=1
n=$(grep -ac "FAIL=0" n1a_r2.txt); m=$(cat n1a_r1mlp.txt n1a_r1blk.txt | grep -ac "bit-identical")
if [ "$n" = 10 ] && [ "$m" = 14 ] && ! cat n1a_r2.txt n1a_r1mlp.txt n1a_r1blk.txt | grep -aqE "FAIL=[1-9]|no result line"; then echo "R2 new features 10/10 (FAIL=0) + R1 new features 14/14: all passed"; else echo "R2 $n/10, R1 $m/14 <<<"; ok=0; fi
k=$(grep -a -E "RNCH L=|NQ R=|MLP R=|LC R=" n1a_new.txt | grep -ac "identical")
[ "$k" = 23 ] && echo "N1a new tests 23/23 (last output)" || { echo "N1a new tests $k/23 <<<"; ok=0; }
grep -q "of which 30 with cycles unchanged" n1a_cmp.txt && grep -q "all passed" n1a_cmp.txt && echo "prefill regression 30/30, cycles unchanged (last output)" || { echo "prefill regression result wrong <<<"; ok=0; }
for f in n1a_run_ld.txt n1a_run_pd.txt n1a_top.txt n1a_qkn.txt; do [ -s $f ] || { echo "$f missing <<<"; ok=0; }; done
[ $ok = 1 ] || { echo "not committing"; exit 1; }
cp n1a/* . && chmod +x run_n1a*.sh || { echo "replacement failed"; exit 1; }
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; for f in $RTL $PY; do cp bak_n1a/$f .; done; rm -f $NEW; exit 1; }
for f in $RTL $PY; do cmp -s $f n1a/$f || { echo "$f was not replaced <<<"; exit 1; }; done
echo "compile check passed, files replaced"
sed -i 's/n=$(cat n1a_r2.txt n1a_r1mlp.txt n1a_r1blk.txt | grep -ac "bit-identical")/n=$(( $(grep -ac "FAIL=0" n1a_r2.txt) + $(cat n1a_r1mlp.txt n1a_r1blk.txt | grep -ac "bit-identical") ))/' step_n1a.sh
git add $RTL $PY $NEW step_n1a.sh step_n1a_fix.sh n1a/ && git commit -qm "N1a: per-channel residual shift (RMSNorm/LayerNorm) + 16-bit activation table; off by default, results and cycles of existing configs all unchanged" && git log --oneline | head -1
echo "== synthesize pf_nq / pf_mlp / pf_gemm (about 30-60 minutes)"
export SYN_CG=1 SYN_OUTD=syn/out_n1a SYN_TLIM=3600 SYN_NPATH=8
./syn/run_s7.sh pf_nq pf_mlp pf_gemm > /dev/null 2>&1; cp syn/s7_out.txt n1a_b1.txt
grep -a "^SYN\[asap7\]" n1a_b1.txt | sed -E 's/clock gating.*//' | grep -oE "pf_[a-z]+|area [0-9]+ um\^2|after timing repair [0-9]+ MHz \(slack [-+0-9.]+ns" | paste - - -
for k in pf_nq pf_mlp pf_gemm; do echo "-- slowest paths of $k:"; head -4 syn/out_n1a/$k/paths.txt 2>/dev/null; done
tar czf "${DL:-$HOME/Downloads}/n1a_paths.tgz" syn/out_n1a/*/sta.txt syn/out_n1a/*/paths.txt n1a_b1.txt n1a_cmp.txt n1a_new.txt 2>/dev/null && echo "packed: Downloads/n1a_paths.tgz"
