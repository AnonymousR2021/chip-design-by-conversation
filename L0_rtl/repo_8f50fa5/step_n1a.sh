#!/bin/bash
# N1a (first round of numeric-path fixes, based on the pi0.5 end-to-end accuracy experiments):
#   1) per-channel power-of-2 residual scale: the residual is still stored as INT16; in RMSNorm / LayerNorm x' = x << u (u 0..7, 3-bit table per channel).
#      nq_top / mlp_top add a shift table (g write port address bit 15 = 1) and a switch (bits 15, 14 = 1, reset off). rmsnorm gets the new parameter CHSH.
#   2) 16-bit activation table output: still 256 entries (INT8 input), 16 bits each; gemm's lut16 mode (mult write port address bits 15:13 = 101, reset 0 = the original 8-bit table);
#      mlp's gate value 16 bits, geglu multiply 16 x 16.
#   Both features off by default: results and cycles of existing configs must be exactly unchanged.
#   Accuracy basis (Colab experiments): per-channel 16-bit residual 0.33% (originally INT16 9.6%), table 8-bit in / 16-bit out 0.46% (originally 2.6%).
#   Local: 23 new test groups bit-identical (rmsnorm 8 + nq 4 + mlp 7 + full layer 4); all existing regressions pass with unchanged cycles; all 11 mutations detected.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
RTL="rmsnorm.v nq_top.v mlp_top.v outfuse3.v tile5.v gemm_top5.v vec_misc.v"
PY="al_ref.py test_mlp.py test_nq.py test_lc.py"
NEW="test_rnch.py Makefile.rnch run_n1a.sh run_n1a_nq.sh run_n1a_mlp.sh run_n1a_lc.sh"
for f in "rmsnorm.v 8e7b53c164d1738491216130179e963b" "nq_top.v 47f0454685301c9f9fc67546fdb22a6e" "mlp_top.v 49218b914ee871e9867e6899acee9857" \
         "outfuse3.v b1f7b180accb718e847743e4b1cf9565" "tile5.v a015f50a340bd6cb0545ea368ca9385b" "gemm_top5.v 296e9bf9f0376f79e866c9d4096735da" \
         "vec_misc.v 57a509b0c6a76d6639f0faa134c0e484" "al_ref.py 0f16aeccdc2e9c943b58e195658715bb" "test_mlp.py 0ce1cd17d92a33b886338cbe2a8a46b6" \
         "test_nq.py 82fe9d1b982df5e1d9893d9b04074fea" "test_lc.py 9c3f31727fffc0040b9bc979e0b1901a"; do set -- $f
  [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "$1 differs from my version, not overwriting (current files packed to Downloads/n1a_src_now.tgz)"; tar czf "${DL:-$HOME/Downloads}/n1a_src_now.tgz" $RTL $PY; exit 1; }
done
mkdir -p bak_n1a && cp $RTL $PY bak_n1a/
restore() { for f in $RTL $PY; do cp bak_n1a/$f .; done; rm -f $NEW; }
cp n1a/* . && chmod +x run_n1a*.sh || { echo "replacement failed"; restore; exit 1; }
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; restore; exit 1; }
echo "compile check passed"
ok=1
echo "== N1a new-feature tests"
bash run_n1a.sh > n1a_new.txt 2>&1
n=$(grep -a -E "RNCH L=|NQ R=|MLP R=|LC R=" n1a_new.txt | grep -ac "identical")
if [ "$n" = 23 ] && ! grep -aqE "FAIL=[1-9]|no result line" n1a_new.txt; then echo "rmsnorm per-channel shift 8 groups + nq 4 groups + mlp 7 groups + full layer 4 groups: 23/23 bit-identical"; else echo "N1a new tests: $n/23 <<<"; ok=0; grep -aE "FAIL=[1-9]|no result line|Error" n1a_new.txt | head -8; fi
for t in r2 r1mlp r1blk; do bash run_$t.sh > n1a_$t.txt 2>&1; done
n=$(( $(grep -ac "FAIL=0" n1a_r2.txt) + $(cat n1a_r1mlp.txt n1a_r1blk.txt | grep -ac "bit-identical") ))
if [ "$n" = 24 ]; then echo "R1 / R2 new-feature tests: 24/24 still bit-identical"; else echo "R1 / R2 new-feature tests: $n/24 <<<"; ok=0; fi
chk() {   # $1 = script, $2 = previous output; results must pass, cycles must be unchanged
  ./$1.sh > n1a_$1.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" n1a_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" n1a_$1.txt | head -4; return; fi
  a=$(grep -a -oE "cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $2 | md5sum); b=$(grep -a -oE "cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" n1a_$1.txt | md5sum)
  if [ "$a" = "$b" ]; then echo "$1: all passed, cycles identical to last time line by line"; else echo "$1: passed but cycles changed <<<"; ok=0; fi
}
chk run_ld r2_run_ld.txt; chk run_pd r2_run_pd.txt
echo "== whole chip npu_top, must be identical to last time line by line (incl. cycles)"
./run_top.sh > n1a_top.txt 2>&1
a=$(grep -a -o "TOP C=.*" r2_top.txt | md5sum); b=$(grep -a -o "TOP C=.*" n1a_top.txt | md5sum); n=$(grep -ac "TOP C=" n1a_top.txt)
if [ "$n" = 3 ] && [ "$a" = "$b" ] && ! grep -aqE "FAIL=[1-9]|AXI_ERROR|MEM_SYS_ERROR" n1a_top.txt; then echo "run_top: 3/3 passed, identical to last time line by line"; else echo "run_top: $n/3 <<<"; ok=0; fi
bash run_qkn.sh > n1a_qkn.txt 2>&1
n=$(grep -ac "QKNORM" n1a_qkn.txt)
if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" n1a_qkn.txt; then echo "run_qkn: 5/5 passed"; else echo "run_qkn: $n/5 <<<"; ok=0; fi
echo "== prefill regression (features off by default, cycles must all be unchanged)"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee n1a_cmp.txt
b = [l.split() for l in open("baseline_times.txt") if l.strip()]
n = [l.split() for l in open("new_times.txt") if l.strip()]
bad = 0; k = 0; same = 0
if len(b) != len(n):
    print(f"line count differs: baseline {len(b)} lines, now {len(n)} lines"); bad += 1
for x, y in zip(b, n):
    if x[0] == "==":
        print(f"  {x[1]}"); continue
    k += 1
    if y[1:] != ["PASS=1", "FAIL=0"]:
        bad += 1; print(f"    #{k:<3d} now {' '.join(y[1:])}  <<< failed"); continue
    d = (float(y[0]) - float(x[0])) / 10
    if d == 0: same += 1
    print(f"    #{k:<3d} passed  simulation time {float(x[0]):>11.0f} -> {float(y[0]):>11.0f} ns  ({'unchanged' if d == 0 else f'{d:+.0f} cycles, {d * 10 / float(x[0]):+.2%}'})")
print(f"result: {k} configs, {'all passed (bit-identical)' if bad == 0 else f'{bad} failed'}; of which {same} with cycles unchanged")
PY
grep -q "all passed" n1a_cmp.txt || ok=0
grep -q "of which 30 with cycles unchanged" n1a_cmp.txt || { echo "cycles changed (should not happen in this round) <<<"; ok=0; }
if [ $ok = 1 ]; then
  git add $RTL $PY $NEW step_n1a.sh n1a/ && git commit -qm "N1a: per-channel residual shift (RMSNorm/LayerNorm) + 16-bit activation table; off by default, results and cycles of existing configs all unchanged" && git log --oneline | head -1
else echo "not committing, restoring the original files"; restore; exit 1; fi
echo "== synthesize pf_nq / pf_mlp / pf_gemm (about 30-60 minutes)"
export SYN_CG=1 SYN_OUTD=syn/out_n1a SYN_TLIM=3600 SYN_NPATH=8
./syn/run_s7.sh pf_nq pf_mlp pf_gemm > /dev/null 2>&1; cp syn/s7_out.txt n1a_b1.txt
grep -a "^SYN\[asap7\]" n1a_b1.txt | sed -E 's/clock gating.*//' | grep -oE "pf_[a-z]+|area [0-9]+ um\^2|after timing repair [0-9]+ MHz \(slack [-+0-9.]+ns" | paste - - -
for k in pf_nq pf_mlp pf_gemm; do echo "-- slowest paths of $k:"; head -4 syn/out_n1a/$k/paths.txt 2>/dev/null; done
tar czf "${DL:-$HOME/Downloads}/n1a_paths.tgz" syn/out_n1a/*/sta.txt syn/out_n1a/*/paths.txt n1a_b1.txt n1a_cmp.txt n1a_new.txt 2>/dev/null && echo "packed: Downloads/n1a_paths.tgz"
