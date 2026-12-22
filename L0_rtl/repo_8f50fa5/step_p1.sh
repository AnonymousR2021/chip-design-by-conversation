#!/bin/bash
# P1 (vector side v2 step 1): GEMM's A storage changed to wide words (one word of C bytes per row, each element stored once; the read side reads only when the word index changes, a one-hot code selects this cycle's element,
#   in INT8 weight mode the read side copies it to both the high / low nibble arrays). The write port takes a whole word per cycle: the quantized outputs of nq / pj / mlp / attn (softmax probability rows) / kv_prep (Q rows)
#   are written C per cycle directly into A, removing each module's qbuf and per-S-byte (kv: per-byte) write loop. kv_prep's K^T changed to linear K-dim order
#   (matching the order of Q rows in the new A storage; previously front/back halves interleaved). Also: A write-data wire widths of layer_seq.v / mk_ext.py, probes of test_mlp / test_qkn.
#   Verilator old/new comparison (4 C/S combinations): A's logical content, rscale/shift2/residual/config, K/V content all identical; mlp + real GEMM output bit-identical (INT8 / INT4);
#   mutations (read not changing word / start not invalidating / INT4 second group / row-block base / row index / word address) all detected.
#   Second attempt (p1b): the first failure was because the A write-wire width in layer_core.v (used by run_lc) was not changed; two more width warnings contained the text "got ", pushing the result line out of the run_* scripts' head -8. Reproduced and fixed locally with iverilog+cocotb.
#   Rules: results must be bit-identical; prefill cycles drop noticeably (printed one by one, become the new baseline); decode / whole-chip tests must be cycle-identical.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for f in "gemm_top5.v ac96679a34192f31a7b2aa225626714d" "nq_top.v 6bff45aa7ee8f2473f6894e23797c5a2" "pj_top.v 6140c946511ccfc83f354038deec14b9" "mlp_top.v e7f08d164608bd489f00005e99d58b12" "kv_prep.v fee351d6b89e9377eadd73988910c61d" "attn_top.v 06a612b4feab3e7bda7cc2ff28f7c958" "attn_block.v 08a9624a58fe85e897e369bb05655c8f" "layer_seq.v 2bbc69a6e13d18b702a08e905e699b02" "layer_core.v 1bd47a074c5ab3d3b2ac14a8e5e8c7f2" "mk_ext.py 324192d652f81dbf4f643c28fcaca846" "test_mlp.py 4f9d2c8a8dd7a8644a0ee002f1c24a7e" "test_qkn.py 89104d7ee0924f7d616c7284822dfe7e" ; do set -- $f
  [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "$1 differs from my version, not overwriting (current files packed to Downloads/p1_src_now.tgz, please send it to me)"; tar czf "${DL:-$HOME/Downloads}/p1_src_now.tgz" gemm_top5.v nq_top.v pj_top.v mlp_top.v kv_prep.v attn_top.v attn_block.v layer_seq.v layer_core.v mk_ext.py test_mlp.py test_qkn.py; exit 1; }
done
mkdir -p bak_p1 && cp gemm_top5.v nq_top.v pj_top.v mlp_top.v kv_prep.v attn_top.v attn_block.v layer_seq.v layer_core.v mk_ext.py test_mlp.py test_qkn.py baseline_times.txt bak_p1/
restore() { for f in gemm_top5.v nq_top.v pj_top.v mlp_top.v kv_prep.v attn_top.v attn_block.v layer_seq.v layer_core.v mk_ext.py test_mlp.py test_qkn.py baseline_times.txt; do cp bak_p1/$f .; done; python3 mk_loop.py > /dev/null; }
cp p1/gemm_top5.v p1/nq_top.v p1/pj_top.v p1/mlp_top.v p1/kv_prep.v p1/attn_top.v p1/attn_block.v . && python3 p1/patch_tests.py && python3 mk_loop.py > /dev/null || { echo "replacement / generation failed"; restore; exit 1; }
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; restore; exit 1; }
echo "compile check passed"
ok=1
chk() {   # $1 = script, $2 = previous output; results must pass; prints the cycle comparison
  ./$1.sh > p1_$1.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" p1_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" p1_$1.txt | head -4; return; fi
  echo "$1: all passed (bit-identical). Cycles last time -> now:"
  paste -d'|' <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $2) \
               <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" p1_$1.txt) \
    | awk -F'|' '{ if ($1 == $2) print "   " $1 "   (unchanged)"; else print "   " $1 "  ->  " $2 }'
}
chk run_ld t1e4_run_ld.txt; chk run_pd t1e4_run_pd.txt
echo "== whole chip npu_top (APB + AXI), must be identical to last time line by line (incl. cycles)"
./run_top.sh > p1_top.txt 2>&1
a=$(grep -a -o "TOP C=.*" t1e4_top.txt | md5sum); b=$(grep -a -o "TOP C=.*" p1_top.txt | md5sum); n=$(grep -ac "TOP C=" p1_top.txt)
if [ "$n" = 3 ] && [ "$a" = "$b" ] && ! grep -aqE "FAIL=[1-9]|AXI_ERROR|MEM_SYS_ERROR" p1_top.txt; then echo "run_top: 3/3 passed, identical to last time line by line (incl. cycles)"; else echo "run_top: $n/3, differs from last time or failed <<<"; ok=0; grep -a -o "TOP C=.*cycles per token \[[0-9, ]*\]" p1_top.txt; fi
if [ -f run_qkn.sh ]; then
  bash run_qkn.sh > p1_qkn.txt 2>&1
  n=$(grep -ac "QKNORM" p1_qkn.txt)
  if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" p1_qkn.txt; then echo "run_qkn (kv_prep standalone test, 5 groups): all passed"; else echo "run_qkn: $n/5 passed <<<"; ok=0; grep -aE "rror|ssert|FAIL=[1-9]|no result line" p1_qkn.txt | head -8; fi
fi
echo "== prefill / Pi0.5 regression (results must pass; cycle changes printed one by one)"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee p1_cmp.txt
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
grep -q "all passed" p1_cmp.txt || ok=0
if [ $ok = 1 ]; then
  cp new_times.txt baseline_times.txt
  git add gemm_top5.v nq_top.v pj_top.v mlp_top.v kv_prep.v attn_top.v attn_block.v layer_seq.v layer_core.v layer_loop.v mk_ext.py test_mlp.py test_qkn.py baseline_times.txt step_p1.sh p1/ && git commit -qm "P1: wide-word A storage writes (vector modules write C bytes per cycle directly into A), K^T linear K dim; bit-identical, new prefill cycle baseline" && git log --oneline | head -1
else echo "not committing, restoring the original files"; restore; exit 1; fi
echo "== B0 remeasurement (per-cycle prefill classification, compared with M1)"
: > p1_b0.txt
for c in "4 4 2 16 2 8 32 1 3 4 1 1 2 5" "8 4 1 16 1 8 8 1 2 4 1 1 2 7" "4 8 2 32 2 16 64 0 3 4 2 0 2 9" "4 4 3 32 4 8 32 1 3 5 1 0 3 11" \
         "4 8 4 64 4 16 128 1 3 4 1 1 1 13" "8 8 2 64 4 16 128 1 3 4 1 1 1 17"; do
  set -- $c; rm -rf sim_build_b0 results.xml
  LC_R=$1 LC_C=$2 LC_MB=$3 LC_DM=$4 LC_H=$5 LC_D=$6 LC_F=$7 LC_I8=$8 LC_NBUF=$9 LC_LAT=${10} LC_THR=${11} LC_WSRC=${12} LM_NL=${13} LC_SEED=${14} make -f Makefile.b0 > b0.log 2>&1
  grep -a -o "B0 R=.*" b0.log >> p1_b0.txt || echo "B0 config [$c] has no result"
done
python3 - <<'PY' | tee p1_b0_cmp.txt
import re
def rd(f): return [dict(re.findall(r"(\w+)=(\d+)", l)) for l in open(f)]
print(f"{'config':30s} {'prefill cycles M1 -> P1':>24s} {'computing M1 -> P1':>20s}")
for a, b in zip(rd("m1_b0.txt"), rd("p1_b0.txt")):
    ta, tb = int(a["total"]), int(b["total"])
    print(f"R{a['R']} C{a['C']} M{a['M']} DM{a['DM']} H{a['H']}".ljust(30) + f"{ta:>10d} -> {tb:<8d} ({100*(ta-tb)/ta:4.1f}% fewer)   {100*int(a['G_run'])/ta:5.1f}% -> {100*int(b['G_run'])/tb:5.1f}%")
PY
echo "== synthesis (6 modules, 8 slowest paths each), two batches of about 15-30 minutes each"
export SYN_CG=1 SYN_OUTD=syn/out_p1 SYN_TLIM=3600 SYN_NPATH=8
./syn/run_s7.sh pf_gemm pf_nq pf_pj > /dev/null 2>&1; cp syn/s7_out.txt p1_b1.txt
./syn/run_s7.sh pf_mlp pf_kv pf_attn > /dev/null 2>&1; cp syn/s7_out.txt p1_b2.txt
python3 - <<'PY' | tee p1_summary.txt
import re
def load(files):
    r = {}
    for f in files:
        for l in open(f, errors="ignore"):
            m = re.match(r".*SYN\[asap7\] (\S+) \(.*?\): area (\d+) um\^2; (.*)", l)
            if m:
                fq = re.findall(r"after timing repair (\d+) MHz", m.group(3)); r[m.group(1)] = (fq[-1] if fq else "?", int(m.group(2)))
    return r
a = load(["t1e3_b1.txt", "t1e3_b2.txt", "t1e4_b2.txt"]); b = load(["p1_b1.txt", "p1_b2.txt"])
print("== frequency (after timing repair): T1e-3/4 -> P1")
for k in ["pf_gemm", "pf_nq", "pf_pj", "pf_mlp", "pf_kv", "pf_attn"]:
    x, y = a.get(k, ("?", 0)), b.get(k, ("?", 0))
    print(f"{k:8s} {x[0]:>5s} -> {y[0]:>5s} MHz | standard cells {x[1]} -> {y[1]} um2")
import os
for k in ["pf_gemm", "pf_nq", "pf_pj", "pf_mlp", "pf_kv", "pf_attn"]:
    p = f"syn/out_p1/{k}/paths.txt"
    if os.path.exists(p): print(f"-- slowest paths of {k}:"); print("".join(open(p).readlines()[:4]), end="")
PY
tar czf "${DL:-$HOME/Downloads}/p1_paths.tgz" syn/out_p1/*/sta.txt syn/out_p1/*/paths.txt p1_b1.txt p1_b2.txt p1_summary.txt p1_b0.txt p1_b0_cmp.txt p1_cmp.txt 2>/dev/null && echo "path reports packed: Downloads/p1_paths.tgz (please send me this file)"
git add p1_summary.txt p1_b0.txt p1_b0_cmp.txt && git commit -qm "P1: synthesis + B0 remeasurement" && git log --oneline | head -1
