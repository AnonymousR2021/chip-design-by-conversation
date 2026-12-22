#!/bin/bash
# F1b: fix "the larger the module, the lower the frequency" (fanout / single-cycle tree problems found by the F1 scaled synthesis). Control paths only; results and cycle counts unchanged:
#   matrix unit: cfg_int8 / p14 use local register copies (one per array / per row) instead of fanning out from the config port directly to the selector before every PE
#   MLP: the second-pass quantization valid bits and inv get one copy per 4 lanes; the two-level multiply of the x read address becomes accumulation with the counter
#   rmsnorm: no enable on the first stage of the second pass; rowquant: for wide L the first stage also does 1~2 comparison levels, so the tree is shallower
# Then the 11 scaled synthesis tasks run in parallel (each task has its own source copy, 6 at a time) instead of one after another.
# Usage (submit only once):
#   sbatch -J npu_f1b -p day -c 16 --mem=128G -t 24:00:00 -o $NPU/logs/f1b_%j.txt --wrap "bash $NPU/step_f1b_hpc.sh"
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
exec 8>$NPU/logs/syn.lock; echo "waiting for the synthesis lock ..."; flock -w 36000 8 || { echo "timed out waiting for the lock"; exit 1; }
CH=$(readlink -f $NPU/chip3); cd $CH || exit 1
export PYTHONPATH=$CH:$PYTHONPATH
echo "start $(date)  node $(hostname)  git $(git log --oneline | head -1)"
FILES="gemm_top5.v mlp_top.v rmsnorm.v rowquant.v mut_r3b1b.sh"
[ -z "$(git status --short -- $FILES mut_f1b.sh)" ] || { echo "these files have uncommitted changes, not touching them <<<"; git status --short -- $FILES mut_f1b.sh; exit 1; }
W=$(mktemp -d); base64 -d <<'B64EOF' | tar xzf - -C $W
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
GBQAoAAA
B64EOF
[ -f $W/f1b.diff ] || { echo "unpacking failed"; exit 1; }
git apply --check $W/f1b.diff || { echo "patch does not apply to the files on the server; nothing changed <<<"; exit 1; }
mkdir -p $W/old; for f in rowquant.v rmsnorm.v; do git show HEAD:$f > $W/old/$f; done
git apply $W/f1b.diff
restore() { cd $CH && git checkout -- $FILES; rm -f mut_f1b.sh; echo "original files restored"; }
echo "patch applied: $(git diff --stat | tail -1)"
python3 mk_loop.py > /dev/null 2>&1 || { echo "mk_loop failed <<<"; restore; exit 1; }
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed <<<"; head -20 /tmp/chk_$$.txt; restore; exit 1; }
echo "compile check passed"
echo "== first run the whole-chip tests (results and cycles must match WSL line by line)"
O=$NPU/logs/f1b_quick; mkdir -p $O; qok=1
for t in run_ld:r2_run_ld.txt run_pd:r2_run_pd.txt; do s=${t%%:*}; r=${t#*:}
  ./$s.sh > $O/$s.txt 2>&1
  a=$(grep -a -oE "cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $r | md5sum); b=$(grep -a -oE "cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $O/$s.txt | md5sum)
  if ! grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" $O/$s.txt && [ "$a" = "$b" ]; then echo "$s: passed, cycles identical"; else echo "$s: failed <<<"; grep -aE "FAIL=[1-9]|rror|no result line" $O/$s.txt | head -4; qok=0; fi
done
./run_top.sh > $O/top.txt 2>&1
a=$(grep -a -o "TOP C=.*" r2_top.txt | md5sum); b=$(grep -a -o "TOP C=.*" $O/top.txt | md5sum)
if [ "$(grep -ac 'TOP C=' $O/top.txt)" = 3 ] && [ "$a" = "$b" ]; then echo "run_top: 3/3 passed, identical"; else echo "run_top: failed <<<"; qok=0; fi
[ $qok = 1 ] || { restore; exit 1; }
echo "== equivalence tests: old vs new rowquant (L = 4..128) / rmsnorm (L = 4..32, incl. batch mode), random inputs compared cycle by cycle, plus 1 deliberately broken version that must be caught"
eok=1; cp $W/tb_rq.v $W/tb_rn.v .; sed 's/module rowquant/module rowquant_old/' $W/old/rowquant.v > /tmp/rq_old_$$.v; sed 's/module rmsnorm/module rmsnorm_old/' $W/old/rmsnorm.v > /tmp/rn_old_$$.v
for L in 4 8 16 17 32 64 65 128; do iverilog -g2012 -P tb.L=$L -o /tmp/rq_$$.vvp tb_rq.v /tmp/rq_old_$$.v rowquant.v && r=$(vvp -n /tmp/rq_$$.vvp | grep "err="); echo "rowquant $r"; echo "$r" | grep -q "err=0" || eok=0; done
for c in "4 0" "16 0" "32 0" "8 2" "32 2"; do set -- $c; iverilog -g2012 -P tb.L=$1 -P tb.QD=$2 -o /tmp/rn_$$.vvp tb_rn.v /tmp/rn_old_$$.v rmsnorm.v 2>/dev/null && r=$(vvp -n /tmp/rn_$$.vvp | grep "err="); echo "rmsnorm $r"; echo "$r" | grep -q "err=0" || eok=0; done
sed 's/= tv\[ti << PL\];/= tv[ti];/' rowquant.v > /tmp/rq_mut_$$.v; iverilog -g2012 -P tb.L=32 -o /tmp/rqm_$$.vvp tb_rq.v /tmp/rq_old_$$.v /tmp/rq_mut_$$.v && r=$(vvp -n /tmp/rqm_$$.vvp | grep "err=")
if echo "$r" | grep -q "err=0"; then echo "MUT wrong comparison-tree grouping: not detected <<<"; eok=0; else echo "MUT wrong comparison-tree grouping: detected"; fi
rm -f tb_rq.v tb_rn.v; [ $eok = 1 ] || { echo "equivalence tests failed <<<"; restore; exit 1; }
echo "== new-feature regression: MLP fusion 14 sets + full layer (all on) 6 sets + O1 full-layer loop"
bash run_r3b1b.sh > f1b_mlp.txt 2>&1; VMX=63 bash run_o1_lc.sh > f1b_lc.txt 2>&1; LM_MAXCYC=400000 bash run_o1_lm.sh > f1b_lm.txt 2>&1
n1=$(grep -aE "MLP R=" f1b_mlp.txt | grep -ac "bit-identical"); n2=$(grep -aE "LC R=" f1b_lc.txt | grep -ac "bit-identical"); n3=$(grep -ac "bit-identical" f1b_lm.txt); n3b=$(grep -acE "FAIL=[1-9]|no result line" f1b_lm.txt)
echo "MLP fusion $n1/14, full layer $n2/6, layer loop identical $n3 lines, failures $n3b"
[ "$n1" = 14 ] && [ "$n2" = 6 ] && [ "$n3" -gt 0 ] && [ "$n3b" = 0 ] || { echo "new tests did not all pass <<<"; restore; exit 1; }
echo "== mutation tests: 6 new + 9 existing MLP-fusion + 7 existing O1"
bash mut_f1b.sh > f1b_mut.txt 2>&1; bash mut_r3b1b.sh >> f1b_mut.txt 2>&1; bash mut_o1.sh >> f1b_mut.txt 2>&1; cat f1b_mut.txt
[ "$(grep -c ': detected' f1b_mut.txt)" = 22 ] && ! grep -q "<<<" f1b_mut.txt || { echo "not all mutations were detected <<<"; restore; exit 1; }
echo "== full regression (results and cycles must not change)"
bash $NPU/regress_hpc.sh > f1b_regress.txt 2>&1
grep -aE "^==|bit-identical|passed|<<<|summary" f1b_regress.txt
if grep -aqE "CFG_ERROR|XRB_ERROR|RCB_ERROR" $NPU/logs/reg/*.txt $O/*.txt f1b_*.txt 2>/dev/null; then echo "configuration / address checks reported errors in simulation <<<"; grep -ahE "CFG_ERROR|XRB_ERROR|RCB_ERROR" $NPU/logs/reg/*.txt $O/*.txt f1b_*.txt | head -3; restore; exit 1; fi
echo "simulation checks: config copies and address accumulation never failed (CFG_ERROR / XRB_ERROR / RCB_ERROR 0 times)"
if grep -q "server regression all passed" f1b_regress.txt; then
  git add $FILES mut_f1b.sh && git commit -qm "F1b: fix timing at scale (local config copies / grouped valid bits and inv / address accumulation / no enable on rmsnorm first stage / rowquant tree re-staged); results and cycles unchanged

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && echo "committed: $(git log --oneline | head -1)"
else echo "regression did not fully pass, not committing <<<"; restore; exit 1; fi
echo "== scaled synthesis (6 in parallel): matrix unit 4 sizes + MLP 4 sizes + pf_gemm / pf_mlp / pf_mlp4 (small sizes, check nothing got slower)"
cp syn/run_syn.py /tmp/run_syn_bak_$$.py
python3 $W/addscale.py; python3 $W/addvw4.py
T="sg_r32c32s4 sg_r16c16s8 sg_r16c16s4 sm_c32v4 sm_c32 sg_r8c8s4 sm_c16 sm_c8 pf_gemm pf_mlp pf_mlp4"
SYN_PAR=6 SYN_TLIM=14400 bash $W/syn_par.sh $CH/syn/out_f1b $T
cp /tmp/run_syn_bak_$$.py syn/run_syn.py
declare -A F1=( [sg_r8c8s4]=554 [sg_r16c16s4]=568 [sg_r16c16s8]=371 [sm_c8]=940 [sm_c16]=824 [sm_c32]=725 [sm_c32v4]=565 [pf_mlp4]=851 )
for k in $T; do
  l=$(grep -a "^SYN\[asap7\] $k " syn/out_f1b/$k.txt | head -1)
  echo "$k  F1: ${F1[$k]:--} MHz  ->  $(echo "$l" | grep -oE "after timing repair [0-9]+ MHz \(slack [-+0-9.]+ns" | head -1)  $(echo "$l" | grep -oE "total area after placement [0-9]+ um\^2" | head -1)  $(echo "$l" | grep -oE "power \(placeholder toggle rate 0.1\)[^;]*Total [0-9.]+ mW" | grep -oE "Total [0-9.]+ mW")  $(echo "$l" | grep -oE "slowest paths \(start -> end\): .*" | cut -c1-120)"
  [ -n "$l" ] || tail -3 syn/out_f1b/$k.txt
  grep -a "synthesis time" syn/out_f1b/$k.txt | tail -1
done
echo "end $(date)"
