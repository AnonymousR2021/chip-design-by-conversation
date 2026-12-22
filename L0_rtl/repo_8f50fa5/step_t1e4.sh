#!/bin/bash
# T1e-4 (prefill timing step 4, the last path below 900 MHz): kv_prep 878 MHz.
#   Slowest path: phase register (fanout 300+, drives the 128-bit Q/K data selects) -> select tlast (cfg_mtok-1 / cfg_ntok-1) -> t == tlast compare -> phase / state.
#   Fix: tlast preselected and registered (config does not change while busy; after a phase change there are always several states before the compare). Results and cycles should be exactly unchanged.
#   Verilator old/new comparison (old = T1e-2 kv_prep): 4 C/S combinations bit-identical and cycle-identical; the mutation (wrong tlast) is detected.
#   This round requires: cycles of all regressions (incl. prefill) unchanged; only pf_kv is resynthesized.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for f in "kv_prep.v 698a275dbd5dd78222da1fd37d49cf75" ; do set -- $f
  [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "$1 differs from my version, not overwriting"; tar czf "${DL:-$HOME/Downloads}/t1e4_src_now.tgz" kv_prep.v; exit 1; }
done
mkdir -p bak_t1e4 && cp kv_prep.v baseline_times.txt bak_t1e4/
restore() { cp bak_t1e4/kv_prep.v bak_t1e4/baseline_times.txt .; }
cp t1e4/kv_prep.v .
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; restore; exit 1; }
echo "compile check passed"
ok=1
chk() {   # $1 = script, $2 = previous output; results must pass; prints the cycle comparison
  ./$1.sh > t1e4_$1.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" t1e4_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" t1e4_$1.txt | head -4; return; fi
  echo "$1: all passed (bit-identical). Cycles last time -> now:"
  paste -d'|' <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" $2) \
               <(grep -a -oE "(LD|PD) [RC]=[0-9]+ [A-Z]+=[0-9]+|cycles per token \[[0-9, ]*\]|prefill [0-9]+ cycles, decode [0-9]+ cycles" t1e4_$1.txt) \
    | awk -F'|' '{ if ($1 == $2) print "   " $1 "   (unchanged)"; else print "   " $1 "  ->  " $2 }'
}
chk run_ld t1e3_run_ld.txt; chk run_pd t1e3_run_pd.txt
echo "== whole chip npu_top (APB + AXI), must be identical to last time line by line (incl. cycles)"
./run_top.sh > t1e4_top.txt 2>&1
a=$(grep -a -o "TOP C=.*" t1e3_top.txt | md5sum); b=$(grep -a -o "TOP C=.*" t1e4_top.txt | md5sum); n=$(grep -ac "TOP C=" t1e4_top.txt)
if [ "$n" = 3 ] && [ "$a" = "$b" ] && ! grep -aqE "FAIL=[1-9]|AXI_ERROR|MEM_SYS_ERROR" t1e4_top.txt; then echo "run_top: 3/3 passed, identical to last time line by line (incl. cycles)"; else echo "run_top: $n/3, differs from last time or failed <<<"; ok=0; grep -a -o "TOP C=.*cycles per token \[[0-9, ]*\]" t1e4_top.txt; fi
if [ -f run_qkn.sh ]; then
  bash run_qkn.sh > t1e4_qkn.txt 2>&1
  n=$(grep -ac "QKNORM" t1e4_qkn.txt)
  if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" t1e4_qkn.txt; then echo "run_qkn (kv_prep standalone test, 5 groups): all passed"; else echo "run_qkn: $n/5 passed <<<"; ok=0; grep -aE "rror|ssert|FAIL=[1-9]|no result line" t1e4_qkn.txt | head -8; fi
fi
echo "== prefill / Pi0.5 regression (results must pass; cycle changes printed one by one)"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee t1e4_cmp.txt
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
grep -q "all passed" t1e4_cmp.txt || ok=0
if [ $ok = 1 ]; then
  cp new_times.txt baseline_times.txt
  git add kv_prep.v baseline_times.txt step_t1e4.sh && git commit -qm "T1e-4: kv_prep tlast preregistered (removes the phase high-fanout -> compare path); bit-identical, cycles unchanged" && git log --oneline | head -1
else echo "not committing, restoring the original files"; restore; exit 1; fi
echo "== synthesis (kv, 8 slowest paths listed), only pf_kv this round, about 15-30 minutes"
export SYN_CG=1 SYN_OUTD=syn/out_t1e4 SYN_TLIM=3600 SYN_NPATH=8
./syn/run_s7.sh pf_kv > /dev/null 2>&1; cp syn/s7_out.txt t1e4_b2.txt
python3 - <<'PY' | tee t1e4_summary.txt
import re
def load(files):
    r = {}
    for f in files:
        for l in open(f, errors="ignore"):
            m = re.match(r".*SYN\[asap7\] (\S+) \(.*?\): area (\d+) um\^2; (.*)", l)
            if m:
                fq = re.findall(r"after timing repair (\d+) MHz", m.group(3)); r[m.group(1)] = (fq[-1] if fq else "?", int(m.group(2)))
    return r
a = load(["t1e3_b1.txt", "t1e3_b2.txt"]); b = load(["t1e4_b2.txt"])
print("== frequency (after timing repair): T1e-3 -> T1e-4")
for k in ["pf_kv"]:
    x, y = a.get(k, ("?", 0)), b.get(k, ("?", 0))
    print(f"{k:8s} {x[0]:>5s} -> {y[0]:>5s} MHz | standard cells {x[1]} -> {y[1]} um2")
import os
for k in ["pf_kv"]:
    p = f"syn/out_t1e4/{k}/paths.txt"
    if os.path.exists(p): print(f"-- slowest paths of {k}:"); print("".join(open(p).readlines()[:4]), end="")
PY
tar czf "${DL:-$HOME/Downloads}/t1e4_paths.tgz" syn/out_t1e4/*/sta.txt syn/out_t1e4/*/paths.txt t1e4_b2.txt t1e4_summary.txt 2>/dev/null && echo "path reports packed: Downloads/t1e4_paths.tgz (please send me this file)"
git add t1e4_summary.txt && git commit -qm "T1e-4: synthesis frequency (kv)" && git log --oneline | head -1
