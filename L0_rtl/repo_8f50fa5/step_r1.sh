#!/bin/bash
# R1 (small operators added so SigLIP / ViT and the pi0.5 action expert can run fully on chip):
#   1) per-column bias: output fusion (outfuse3) stage 11 adds bias (before activation and residual); the bias table shares addresses with the mult table, write address bit14 = 1 (bit15:14 = 11 clears);
#      entries never written are 0 -> results bit-identical to before. Latency of every GEMM unchanged.
#   2) non-gated MLP (cfg_ng): Linear -> GELU -> Linear, skipping the up GEMM.
#   3) general attention mask: cfg_npre (always-visible prefix) / cfg_qoff (query start position) / [cfg_mlo, cfg_mhi) masked interval.
#   4) AdaRMSNorm / AdaLN without RTL change: the normalization gain / bias tables are swapped per step, the gate is folded into the mult table by the compiler.
#   New ports are treated as 0 when unconnected; existing modules and the whole-chip wiring are unchanged.
#   Local: results and cycles of the 30 existing configs all unchanged; new tests (non-gated / bias 8 groups, mask 6 groups) bit-identical; all 7 mutations detected.
#   Rules (stricter this round): the 30 existing configs must keep both results and cycles; decode / whole chip cycle-identical.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
RTL="outfuse3.v tile5.v gemm_top5.v mlp_top.v attn_top.v attn_block.v"
TST="test_mlp.py test_blk.py"
for f in "outfuse3.v b30955e0175471297fb97284ebd25210" "tile5.v 054871a7919f0a138c4faaca08e5d197" "gemm_top5.v a0f5f17ee9498feb1911f997234afa00" \
         "mlp_top.v eb4b24526d22f3c0dff2256d1a8ad02e" "attn_top.v 32b40cec69fc8cd1418185962aeee0f0" "attn_block.v d3cd24aed3f00d549641afac78e56360" \
         "test_mlp.py 79e2663a198e462c31110c3b2a686a74" "test_blk.py fba19aa9f4c6856e69aef3bcf8f6c276"; do set -- $f
  [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "$1 differs from my version, not overwriting (current files packed to Downloads/r1_src_now.tgz)"; tar czf "${DL:-$HOME/Downloads}/r1_src_now.tgz" $RTL $TST; exit 1; }
done
mkdir -p bak_r1 && cp $RTL $TST baseline_times.txt bak_r1/
restore() { for f in $RTL $TST baseline_times.txt; do cp bak_r1/$f .; done; rm -f run_r1mlp.sh run_r1blk.sh; python3 mk_loop.py > /dev/null; }
cp r1/*.v r1/*.py r1/*.sh . && chmod +x run_r1mlp.sh run_r1blk.sh && python3 mk_loop.py > /dev/null || { echo "replacement failed"; restore; exit 1; }
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; restore; exit 1; }
echo "compile check passed"
ok=1
echo "== R1 new-feature tests"
bash run_r1mlp.sh > r1_mlp.txt 2>&1
n=$(grep -ac "bit-identical" r1_mlp.txt)
if [ "$n" = 8 ] && ! grep -aqE "FAIL=[1-9]|no result line" r1_mlp.txt; then echo "non-gated MLP / per-column bias: 8/8 bit-identical"; else echo "non-gated MLP / bias: $n/8 <<<"; ok=0; grep -aE "rror|ssert|FAIL=[1-9]|no result line" r1_mlp.txt | head -6; fi
bash run_r1blk.sh > r1_blk.txt 2>&1
n=$(grep -ac "bit-identical" r1_blk.txt)
if [ "$n" = 6 ] && ! grep -aqE "FAIL=[1-9]|no result line" r1_blk.txt; then echo "general attention mask: 6/6 bit-identical"; else echo "attention mask: $n/6 <<<"; ok=0; cat r1_blk.txt | head -8; fi
chk() {   # $1 = script, $2 = previous output; results must pass; prints the cycle comparison
  ./$1.sh > r1_$1.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" r1_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" r1_$1.txt | head -4; return; fi
  echo "$1: all passed (bit-identical). Cycles last time -> now:"
  paste -d'|' <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $2) \
               <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" r1_$1.txt) \
    | awk -F'|' '{ if ($1 == $2) print "   " $1 "   (unchanged)"; else print "   " $1 "  ->  " $2 }'
}
chk run_ld p3b_run_ld.txt; chk run_pd p3b_run_pd.txt
for k in run_ld run_pd; do
  a=$(grep -a -oE "cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" p3b_$k.txt | md5sum); b=$(grep -a -oE "cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" r1_$k.txt | md5sum)
  [ "$a" = "$b" ] || { echo "$k cycles changed <<<"; ok=0; }
done
echo "== whole chip npu_top, must be identical to last time line by line (incl. cycles)"
./run_top.sh > r1_top.txt 2>&1
a=$(grep -a -o "TOP C=.*" p3b_top.txt | md5sum); b=$(grep -a -o "TOP C=.*" r1_top.txt | md5sum); n=$(grep -ac "TOP C=" r1_top.txt)
if [ "$n" = 3 ] && [ "$a" = "$b" ] && ! grep -aqE "FAIL=[1-9]|AXI_ERROR|MEM_SYS_ERROR" r1_top.txt; then echo "run_top: 3/3 passed, identical to last time line by line"; else echo "run_top: $n/3 <<<"; ok=0; fi
bash run_qkn.sh > r1_qkn.txt 2>&1
n=$(grep -ac "QKNORM" r1_qkn.txt)
if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" r1_qkn.txt; then echo "run_qkn: 5/5 passed"; else echo "run_qkn: $n/5 <<<"; ok=0; fi
echo "== prefill regression (this round requires all cycles unchanged)"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee r1_cmp.txt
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
grep -q "all passed" r1_cmp.txt || ok=0
grep -q "of which 30 with cycles unchanged" r1_cmp.txt || { echo "cycles changed (should not happen in this round) <<<"; ok=0; }
if [ $ok = 1 ]; then
  git add $RTL $TST run_r1mlp.sh run_r1blk.sh layer_loop.v step_r1.sh r1/ && git commit -qm "R1: per-column bias / non-gated MLP / general attention mask; results and cycles of existing configs all unchanged" && git log --oneline | head -1
else echo "not committing, restoring the original files"; restore; exit 1; fi
echo "== synthesize pf_gemm / pf_mlp / pf_attn (about 30-60 minutes)"
export SYN_CG=1 SYN_OUTD=syn/out_r1 SYN_TLIM=3600 SYN_NPATH=8
./syn/run_s7.sh pf_gemm pf_mlp pf_attn > /dev/null 2>&1; cp syn/s7_out.txt r1_b1.txt
grep -a -o "SYN\[asap7\] pf_[a-z]* .*" r1_b1.txt | grep -o "pf_[a-z]* ([a-z_0-9]*\|area [0-9]* um^2\|after timing repair [0-9]* MHz (slack [-0-9.]*ns" | paste - - -
for k in pf_gemm pf_mlp pf_attn; do echo "-- slowest paths of $k:"; head -4 syn/out_r1/$k/paths.txt 2>/dev/null; done
tar czf "${DL:-$HOME/Downloads}/r1_paths.tgz" syn/out_r1/*/sta.txt syn/out_r1/*/paths.txt r1_b1.txt r1_cmp.txt 2>/dev/null && echo "packed: Downloads/r1_paths.tgz"
