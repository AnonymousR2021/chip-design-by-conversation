#!/bin/bash
# T1d-2: enables added to prefill-side registers (for clock gating), function and cycles unchanged.
#   - MAC array (pe_w5 / array_ov3 / array_sk3 / tile5 / outfuse3) gets parameter GATE + input en; gemm_top5 uses GATE=1, en = busy | start:
#     cycle-identical to before while the GEMM runs, pipeline registers frozen when idle (T1d-1: array idle power 24.8 mW / 128 MAC, about 51 W at full size).
#   - rmsnorm / rowquant / rope inside nq / pj / mlp / kv_prep turn on the existing GATE=1 (data registers updated only on valid cycles, already verified on the decode side).
#   - Rules: all results bit-identical and cycles cycle-identical (pure gating, must not change any timing). Verilator: GEMM old/new full-hierarchy comparison (mlp's three GEMMs, consecutive tasks) identical cycles;
#     nq / pj / mlp / kv old/new comparisons all identical, cycle difference 0; a mutation shrinking the enable to run hangs and is detected.
#   - After passing, rerun the T1d synthesis (6 modules) and compare idle power.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
for f in "array_ov3.v 5a83e264c33fbb1e61f5d7f1e02b3e29" "array_sk3.v f34e3bf27a31a87123cd6413558c2b15" "tile5.v 2bb900997d934e20e9d6c491fd41557f" "outfuse3.v 22cddf1ec9352367ab4ec75aa2fc371c" "gemm_top5.v f2f2c6b9459289958c8be018f8a99d37" "nq_top.v b1480906f1a1285e0b5081b9d7f0a7e3" "pj_top.v 009a938a4a2d37a43b5f34d8ad4e18b2" "mlp_top.v 8f5f47430a5f2bbdfe929f091ce18c2a" "kv_prep.v 3188d33a54b9778018b13b228c2ebe6d" ; do set -- $f
  [ "$(md5sum < $1 | cut -d' ' -f1)" = "$2" ] || { echo "$1 differs from my version, not overwriting"; tar czf "${DL:-$HOME/Downloads}/t1d2_src_now.tgz" array_ov3.v array_sk3.v tile5.v outfuse3.v gemm_top5.v nq_top.v pj_top.v mlp_top.v kv_prep.v; exit 1; }
done
FILES="array_ov3.v array_sk3.v tile5.v outfuse3.v gemm_top5.v nq_top.v pj_top.v mlp_top.v kv_prep.v"
mkdir -p bak_t1d2 && cp $FILES bak_t1d2/
restore() { for f in $FILES; do cp bak_t1d2/$f .; done; }
for f in $FILES; do cp t1d2/$f .; done; mkdir -p eq_t1b && cp t1d2/eq/* eq_t1b/
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; restore; exit 1; }
echo "compile check passed"
ok=1
same() {
  ./$1.sh > t1d2_$1.txt 2>&1
  local P="DC C=|LD C=|PD R=|TOP C="
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|AXI_ERROR|ERROR" t1d2_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" t1d2_$1.txt | head -4; return; fi
  a=$(grep -a -o -E "($P).*" $2 | md5sum); b=$(grep -a -o -E "($P).*" t1d2_$1.txt | md5sum)
  [ "$a" = "$b" ] && echo "$1: passed, result lines identical to last time line by line (incl. cycles)" || { echo "$1: differs from last time ($2) <<<"; ok=0; }
}
same run_ld t1b4_run_ld.txt; same run_pd t1b4_run_pd.txt; same run_top t1b4_top.txt
bash run_qkn.sh > t1d2_qkn.txt 2>&1
n=$(grep -ac "QKNORM" t1d2_qkn.txt); if [ "$n" = 5 ] && ! grep -aqE "FAIL=[1-9]|no result line" t1d2_qkn.txt; then echo "run_qkn: 5/5 passed"; else echo "run_qkn: $n/5 <<<"; ok=0; fi
if [ -f run_ofl.sh ]; then bash run_ofl.sh > t1d2_ofl.txt 2>&1; n=$(grep -ac "OF3LUT C=" t1d2_ofl.txt)
  if [ "$n" = 4 ] && ! grep -aqE "wrong [1-9]|FAIL=[1-9]|no result line" t1d2_ofl.txt; then echo "run_ofl (outfuse3 standalone, GATE=0): 4/4 passed"; else echo "run_ofl: $n/4 <<<"; ok=0; fi; fi
echo "== prefill / Pi0.5 regression: must be cycle-identical to the baseline"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee t1d2_cmp.txt
b = [l.split() for l in open("baseline_times.txt") if l.strip()]
n = [l.split() for l in open("new_times.txt") if l.strip()]
bad = 0; cur = ""; k = 0
if len(b) != len(n):
    print(f"line count differs: baseline {len(b)} lines, now {len(n)} lines"); bad += 1
for x, y in zip(b, n):
    if x[0] == "==":
        cur = x[1]; continue
    k += 1
    if not ((y[0] == x[0]) and y[1:] == ["PASS=1", "FAIL=0"]):
        bad += 1; print(f"  {cur:16s} baseline {x[0]:>11s}  now {y[0]:>11s}  {' '.join(y[1:])}  <<< not identical")
print(f"result: {k} configs, {'all cycle-identical and passed' if bad == 0 else f'{bad} mismatches'}")
PY
grep -q "all cycle-identical and passed" t1d2_cmp.txt || ok=0
if [ $ok = 1 ]; then
  git add $FILES eq_t1b step_t1d2.sh && git commit -qm "T1d-2: enables added to prefill-side registers (MAC array GATE + vector units GATE=1), bit- and cycle-identical" && git log --oneline | head -1
else echo "not committing, restoring the original files"; restore; exit 1; fi
echo "== rerun T1d synthesis (after gating), two batches of about 15-30 minutes each"
export SYN_CG=1 SYN_OUTD=syn/out_t1d2 SYN_TLIM=3600
./syn/run_s7.sh pf_gemm pf_nq pf_pj > /dev/null 2>&1; cp syn/s7_out.txt t1d2_b1.txt
./syn/run_s7.sh pf_mlp pf_kv pf_attn > /dev/null 2>&1; cp syn/s7_out.txt t1d2_b2.txt
python3 - <<'PY' | tee t1d2_summary.txt
import re
def load(files):
    r = {}
    for f in files:
        for l in open(f, errors="ignore"):
            m = re.match(r".*SYN\[asap7\] (\S+) \(.*?\): area (\d+) um\^2; (.*)", l)
            if not m: continue
            rest = m.group(3)
            fq = re.findall(r"after timing repair (\d+) MHz", rest)
            cg = re.search(r"of which (\d+) \((\d+)%\)", rest)
            pi = re.search(r"idle power .*?Total ([\d.]+) mW", rest); pb = re.search(r"power \(placeholder toggle rate 0.1\) .*?Total ([\d.]+) mW", rest)
            r[m.group(1)] = (int(m.group(2)), fq[-1] if fq else "?", cg.group(2) if cg else "?", float(pi.group(1)) if pi else None, pb.group(1) if pb else "?")
    return r
a = load(["t1d_b1.txt", "t1d_b2.txt"]); b = load(["t1d2_b1.txt", "t1d2_b2.txt"])
print("== before gating (T1d-1) -> after gating (T1d-2), ASAP7 slice R=C=8 S=2")
for k in ["pf_gemm", "pf_nq", "pf_pj", "pf_mlp", "pf_kv", "pf_attn"]:
    if k not in a or k not in b: print(f"{k:8s} results missing"); continue
    x, y = a[k], b[k]
    red = f"{(1 - y[3] / x[3]) * 100:.0f}%" if x[3] and y[3] is not None else "?"
    print(f"{k:8s} gating coverage {x[2]:>3s}% -> {y[2]:>3s}% | idle power {x[3]} -> {y[3]} mW (down {red}) | standard cells {x[0]} -> {y[0]} um2 | freq {x[1]} -> {y[1]} MHz | busy(0.1) {x[4]} -> {y[4]} mW")
PY
git add t1d2_summary.txt && git commit -qm "T1d-2: synthesis comparison after gating" && git log --oneline | head -1
