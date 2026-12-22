#!/bin/bash
# R2 (INT4 completion + mlp timing):
#   1) nq_top / pj_top add cfg_i8 (default / unconnected = INT8; 0 = INT4 weights, layout same as mlp_top). The array already supports INT4; MLP and decode already use it.
#   2) full layer: cfg_i8 of layer_core / layer_seq widened to 2 bits: bit0 = MLP weights INT8 (original meaning), bit1 = QKV / O projection weights INT4. Existing programs only write 0/1, behavior unchanged.
#   3) mlp timing (R1 synthesis 891 MHz): the non-gated selector moved from the multiplier input to its output; block counts precomputed and registered.
#   4) tools/int4_eval.py: INT4 accuracy experiment script (compares per-column / grouped INT4 with real pi0.5 weights), run separately after installation, see the notes at the end.
#   Local: 10 new test groups (nq INT4 4 groups, full-layer layer_core / layer_seq projection INT4 3 groups each) bit-identical; results and cycles of the 30 existing configs all unchanged; all 3 mutations detected.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
RTL="nq_top.v pj_top.v mlp_top.v layer_core.v layer_seq.v"
PY="lseq_regs.py test_nq.py al_ref.py test_lc.py test_ls.py"
for f in "nq_top.v 3ef9210658f640564124419d7ee90f23" "pj_top.v 9360331f4a65e65f5abdee690c41f8f8" "mlp_top.v b390b788719d4a64af25aeb4adc7eb52" \
         "layer_core.v 53de9995e457df2408e037b0f66a28fa" "layer_seq.v cff66b84e2b348b71136e89355ba5bfc" "lseq_regs.py 8a410067cc85451e41b955f6a0dd35ea" \
         "test_nq.py 4524ffba6bd46d9315e76b0cf5fd2d20" "al_ref.py 4e17f7f3ac9d8537fb2518ff47dd0231" "test_lc.py 133e8ff0edfccaabe3fc33d8c12124ff" \
         "test_ls.py 9b044e4298c47f7175bb508d72fc7034"; do set -- $f
  [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "$1 differs from my version, not overwriting (current files packed to Downloads/r2_src_now.tgz)"; tar czf "${DL:-$HOME/Downloads}/r2_src_now.tgz" $RTL $PY layer_loop.v; exit 1; }
done
mkdir -p bak_r2 && cp $RTL $PY layer_loop.v baseline_times.txt bak_r2/
restore() { for f in $RTL $PY layer_loop.v baseline_times.txt; do cp bak_r2/$f .; done; rm -f run_r2.sh; }
cp r2/*.v r2/*.py r2/run_r2.sh . && chmod +x run_r2.sh && mkdir -p tools && cp r2/tools/int4_eval.py tools/ && python3 mk_loop.py > /dev/null || { echo "replacement / generation failed"; restore; exit 1; }
grep -q "reg \[1:0\] cfg_i8" layer_loop.v || { echo "layer_loop.v was not generated from the new lseq_regs <<<"; restore; exit 1; }
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; restore; exit 1; }
echo "compile check passed"
ok=1
echo "== R2 new-feature tests (INT4 projections)"
bash run_r2.sh > r2_new.txt 2>&1
n=$(grep -ac "FAIL=0" r2_new.txt)
if [ "$n" = 10 ] && ! grep -aqE "FAIL=[1-9]|no result line" r2_new.txt; then echo "nq INT4 4 groups + full-layer projection INT4 6 groups: 10/10 bit-identical"; else echo "R2 new tests: $n/10 <<<"; ok=0; cat r2_new.txt | head -12; fi
for t in r1mlp r1blk; do bash run_$t.sh > r2_$t.txt 2>&1; done
n=$(cat r2_r1mlp.txt r2_r1blk.txt | grep -ac "bit-identical")
if [ "$n" = 14 ]; then echo "R1 new-feature tests: 14/14 still bit-identical"; else echo "R1 new-feature tests: $n/14 <<<"; ok=0; fi
chk() {   # $1 = script, $2 = previous output; results must pass; prints the cycle comparison
  ./$1.sh > r2_$1.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" r2_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" r2_$1.txt | head -4; return; fi
  echo "$1: all passed (bit-identical). Cycles last time -> now:"
  paste -d'|' <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $2) \
               <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" r2_$1.txt) \
    | awk -F'|' '{ if ($1 == $2) print "   " $1 "   (unchanged)"; else print "   " $1 "  ->  " $2 }'
}
chk run_ld r1_run_ld.txt; chk run_pd r1_run_pd.txt
for k in run_ld run_pd; do
  a=$(grep -a -oE "cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" r1_$k.txt | md5sum); b=$(grep -a -oE "cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" r2_$k.txt | md5sum)
  [ "$a" = "$b" ] || { echo "$k cycles changed <<<"; ok=0; }
done
echo "== whole chip npu_top, must be identical to last time line by line (incl. cycles)"
./run_top.sh > r2_top.txt 2>&1
a=$(grep -a -o "TOP C=.*" r1_top.txt | md5sum); b=$(grep -a -o "TOP C=.*" r2_top.txt | md5sum); n=$(grep -ac "TOP C=" r2_top.txt)
if [ "$n" = 3 ] && [ "$a" = "$b" ] && ! grep -aqE "FAIL=[1-9]|AXI_ERROR|MEM_SYS_ERROR" r2_top.txt; then echo "run_top: 3/3 passed, identical to last time line by line"; else echo "run_top: $n/3 <<<"; ok=0; fi
bash run_qkn.sh > r2_qkn.txt 2>&1
n=$(grep -ac "QKNORM" r2_qkn.txt)
if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" r2_qkn.txt; then echo "run_qkn: 5/5 passed"; else echo "run_qkn: $n/5 <<<"; ok=0; fi
echo "== prefill regression (this round requires all cycles unchanged)"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee r2_cmp.txt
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
grep -q "all passed" r2_cmp.txt || ok=0
grep -q "of which 30 with cycles unchanged" r2_cmp.txt || { echo "cycles changed (should not happen in this round) <<<"; ok=0; }
if [ $ok = 1 ]; then
  git add $RTL $PY layer_loop.v run_r2.sh tools/int4_eval.py step_r2.sh r2/ && git commit -qm "R2: optional INT4 weights for nq / pj (full-layer cfg_i8 bit1), mlp timing fix; results and cycles of existing configs all unchanged" && git log --oneline | head -1
else echo "not committing, restoring the original files"; restore; exit 1; fi
echo "== synthesize pf_nq / pf_pj / pf_mlp (about 30-60 minutes)"
export SYN_CG=1 SYN_OUTD=syn/out_r2 SYN_TLIM=3600 SYN_NPATH=8
./syn/run_s7.sh pf_nq pf_pj pf_mlp > /dev/null 2>&1; cp syn/s7_out.txt r2_b1.txt
grep -a "^SYN\[asap7\]" r2_b1.txt | sed -E 's/clock gating.*//' | grep -oE "pf_[a-z]+|area [0-9]+ um\^2|after timing repair [0-9]+ MHz \(slack [-+0-9.]+ns" | paste - - -
for k in pf_nq pf_pj pf_mlp; do echo "-- slowest paths of $k:"; head -4 syn/out_r2/$k/paths.txt 2>/dev/null; done
tar czf "${DL:-$HOME/Downloads}/r2_paths.tgz" syn/out_r2/*/sta.txt syn/out_r2/*/paths.txt r2_b1.txt r2_cmp.txt 2>/dev/null && echo "packed: Downloads/r2_paths.tgz"
echo
echo "== INT4 accuracy experiment (run separately; needs the pi0.5 weights downloaded first, about 16 GB):"
echo "   1) sign in on the https://huggingface.co/lerobot/pi05_base page and accept the Gemma license"
echo "   2) pip install -U huggingface_hub && huggingface-cli login"
echo "   3) huggingface-cli download lerobot/pi05_base --include '*.safetensors' --local-dir ~/pi05_base"
echo "   4) python3 tools/int4_eval.py ~/pi05_base int4_eval.csv | tee int4_eval.txt   (needs only numpy, about 10-30 minutes)"
