#!/bin/bash
# T1e-3 (prefill timing step 3), targeting the 3 slowest paths left in the T1e-2 synthesis report:
#   - gemm (694 MHz): array_ov3's output column select res[(idx*C+j)] has a variable index -> synthesized into a global shifter. Changed to a one-hot AND-OR select. Cycles exactly unchanged, area should drop too.
#   - attn (416 MHz): masked scores registered once before softmax; softmax gets a new parameter PIPE=1 (row max via a comparison tree with one more register stage, sum via an adder tree), GATE=1.
#       States waiting for m_ready / zready get a guard (while a new row is still in the pipeline these signals still belong to the previous row). 3 more cycles per softmax row.
#       softmax's default parameters (PIPE=0, GATE=0) are exactly as before (other modules using it are unaffected).
#   - mlp (742 MHz): the comparison against cfg_nbf*cfg_mb*R changed to a two-level counter; the gate buffer address hb*cfg_mb changed to accumulation. Cycles exactly unchanged.
#   Verilator old/new comparison (old = T1e-2): gemm+mlp 4 C/S combinations bit-identical with the same cycles; attn bit-identical, 3 more cycles per row (incl. rows of length 1);
#   mutations: column select / zready guard / max gating / hbm accumulation / ge end test all detected; softmax's default parameters cycle-identical to the original.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for f in "array_ov3.v 2a4328491a8e701cdc441be3cfd0eed6" "softmax.v fd7a483c6092a85174b2b3138a929ac9" "attn_top.v 052c72ee7faffa86a28de770afb03f8d" "mlp_top.v 861dfa28effea515d89a1db346840886" ; do set -- $f
  [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "$1 differs from my version, not overwriting"; tar czf "${DL:-$HOME/Downloads}/t1e3_src_now.tgz" array_ov3.v softmax.v attn_top.v mlp_top.v; exit 1; }
done
mkdir -p bak_t1e3 && cp array_ov3.v softmax.v attn_top.v mlp_top.v baseline_times.txt bak_t1e3/
restore() { cp bak_t1e3/array_ov3.v bak_t1e3/softmax.v bak_t1e3/attn_top.v bak_t1e3/mlp_top.v bak_t1e3/baseline_times.txt .; }
cp t1e3/array_ov3.v t1e3/softmax.v t1e3/attn_top.v t1e3/mlp_top.v .
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; restore; exit 1; }
echo "compile check passed"
ok=1
chk() {   # $1 = script, $2 = previous output; results must pass; prints the cycle comparison
  ./$1.sh > t1e3_$1.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" t1e3_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" t1e3_$1.txt | head -4; return; fi
  echo "$1: all passed (bit-identical). Cycles last time -> now:"
  paste -d'|' <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $2) \
               <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" t1e3_$1.txt) \
    | awk -F'|' '{ if ($1 == $2) print "   " $1 "   (unchanged)"; else print "   " $1 "  ->  " $2 }'
}
chk run_ld t1e2_run_ld.txt; chk run_pd t1e2_run_pd.txt
echo "== whole chip npu_top (APB + AXI), must be identical to last time line by line (incl. cycles)"
./run_top.sh > t1e3_top.txt 2>&1
a=$(grep -a -o "TOP C=.*" t1e2_top.txt | md5sum); b=$(grep -a -o "TOP C=.*" t1e3_top.txt | md5sum); n=$(grep -ac "TOP C=" t1e3_top.txt)
if [ "$n" = 3 ] && [ "$a" = "$b" ] && ! grep -aqE "FAIL=[1-9]|AXI_ERROR|MEM_SYS_ERROR" t1e3_top.txt; then echo "run_top: 3/3 passed, identical to last time line by line (incl. cycles)"; else echo "run_top: $n/3, differs from last time or failed <<<"; ok=0; grep -a -o "TOP C=.*cycles per token \[[0-9, ]*\]" t1e3_top.txt; fi
if [ -f run_qkn.sh ]; then
  bash run_qkn.sh > t1e3_qkn.txt 2>&1
  n=$(grep -ac "QKNORM" t1e3_qkn.txt)
  if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" t1e3_qkn.txt; then echo "run_qkn (kv_prep standalone test, 5 groups): all passed"; else echo "run_qkn: $n/5 passed <<<"; ok=0; grep -aE "rror|ssert|FAIL=[1-9]|no result line" t1e3_qkn.txt | head -8; fi
fi
echo "== prefill / Pi0.5 regression (results must pass; cycle changes printed one by one)"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee t1e3_cmp.txt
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
grep -q "all passed" t1e3_cmp.txt || ok=0
if [ $ok = 1 ]; then
  cp new_times.txt baseline_times.txt
  git add array_ov3.v softmax.v attn_top.v mlp_top.v baseline_times.txt step_t1e3.sh && git commit -qm "T1e-3: one-hot gemm column select, attn mask registered + softmax comparison/adder trees, mlp multipliers removed; bit-identical, new baseline" && git log --oneline | head -1
else echo "not committing, restoring the original files"; restore; exit 1; fi
echo "== synthesis (6 modules, 8 slowest paths each), two batches of about 15-30 minutes each"
export SYN_CG=1 SYN_OUTD=syn/out_t1e3 SYN_TLIM=3600 SYN_NPATH=8
./syn/run_s7.sh pf_gemm pf_nq pf_pj > /dev/null 2>&1; cp syn/s7_out.txt t1e3_b1.txt
./syn/run_s7.sh pf_mlp pf_kv pf_attn > /dev/null 2>&1; cp syn/s7_out.txt t1e3_b2.txt
python3 - <<'PY' | tee t1e3_summary.txt
import re
def load(files):
    r = {}
    for f in files:
        for l in open(f, errors="ignore"):
            m = re.match(r".*SYN\[asap7\] (\S+) \(.*?\): area (\d+) um\^2; (.*)", l)
            if m:
                fq = re.findall(r"after timing repair (\d+) MHz", m.group(3)); r[m.group(1)] = (fq[-1] if fq else "?", int(m.group(2)))
    return r
a = load(["t1e2_b1.txt", "t1e2_b2.txt"]); b = load(["t1e3_b1.txt", "t1e3_b2.txt"])
print("== frequency (after timing repair): T1e-2 -> T1e-3")
for k in ["pf_gemm", "pf_nq", "pf_pj", "pf_mlp", "pf_kv", "pf_attn"]:
    x, y = a.get(k, ("?", 0)), b.get(k, ("?", 0))
    print(f"{k:8s} {x[0]:>5s} -> {y[0]:>5s} MHz | standard cells {x[1]} -> {y[1]} um2")
import os
for k in ["pf_gemm", "pf_nq", "pf_pj", "pf_mlp", "pf_kv", "pf_attn"]:
    p = f"syn/out_t1e3/{k}/paths.txt"
    if os.path.exists(p): print(f"-- slowest paths of {k}:"); print("".join(open(p).readlines()[:4]), end="")
PY
tar czf "${DL:-$HOME/Downloads}/t1e3_paths.tgz" syn/out_t1e3/*/sta.txt syn/out_t1e3/*/paths.txt t1e3_b1.txt t1e3_b2.txt t1e3_summary.txt 2>/dev/null && echo "path reports packed: Downloads/t1e3_paths.tgz (please send me this file)"
git add t1e3_summary.txt && git commit -qm "T1e-3: synthesis frequency" && git log --oneline | head -1
