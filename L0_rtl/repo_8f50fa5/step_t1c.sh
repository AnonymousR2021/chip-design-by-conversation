#!/bin/bash
# whole-chip T1c: whole-chip top npu_top -- only APB3 (host registers), AXI4 (external DRAM), clock, active-low reset and completion interrupt to the outside.
#   npu_board.v = simulation board (npu_top + AXI DRAM model); test_top.py = test_ld's decode test changed to go entirely through APB / AXI.
#   mk_loop.py gets another section: layer_loop brings out dbg_dc_busy (for performance counters), otherwise unchanged.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
[ "$(md5sum < mk_loop.py | cut -d' ' -f1)" = "d3337e5f973fa4d0592a640af6b32b02" ] || { echo "mk_loop.py differs from my version (T1a), not overwriting"; tar czf "${DL:-$HOME/Downloads}/t1c_src_now.tgz" mk_loop.py; exit 1; }
mkdir -p bak_t1c && cp mk_loop.py layer_loop.v bak_t1c/
cp t1c/* . && chmod +x run_top.sh
python3 mk_loop.py > /dev/null || { echo "mk_loop.py failed to run"; cp bak_t1c/* .; exit 1; }
iverilog -g2012 -o /tmp/chk_$$.vvp -I. -s npu_board array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v mem_sys.v rmsnorm.v rowquant.v vec_misc.v softmax.v attn_top.v kv_prep.v attn_block.v nq_top.v pj_top.v mlp_top.v ms_rd.v vec_unit.v gemv_g128.v decode_attn.v kv_wr.v dec_core.v layer_loop.v npu_top.v npu_board.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; cp bak_t1c/* .; exit 1; }
echo "compile check passed"
ok=1
same() {
  ./$1.sh > t1c_$1.txt 2>&1
  local P="DC C=|LD C=|PD R="
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" t1c_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" t1c_$1.txt | head -4; return; fi
  a=$(grep -a -E "$P" $2 | sed 's/^ *[0-9.]*ns *//' | md5sum); b=$(grep -a -E "$P" t1c_$1.txt | sed 's/^ *[0-9.]*ns *//' | md5sum)
  [ "$a" = "$b" ] && echo "$1: passed, result lines identical to last time line by line (incl. cycles)" || { echo "$1: differs from last time ($2) <<<"; ok=0; }
}
same run_ld t1a_run_ld.txt; same run_pd t1a_run_pd.txt
echo "== whole chip npu_top: decode through APB + AXI (3 groups, a few minutes each)"
./run_top.sh 2>&1 | tee t1c_top.txt | cut -c1-400
n=$(grep -a -c "TOP C=" t1c_top.txt)
if [ "$n" != 3 ] || grep -aqE "FAIL=[1-9]|no result line|AXI_ERROR|MEM_SYS_ERROR" t1c_top.txt; then echo "npu_top test: $n/3 passed <<<"; ok=0; else echo "npu_top test: 3/3 bit-identical"; fi
echo "== cycles per token: layer_loop direct (test_ld) vs whole chip APB/AXI (test_top)"
paste <(grep -a -o "LD C=[0-9]* HG=[0-9]*.*cycles per token \[[0-9, ]*\]" t1c_run_ld.txt | head -3 | sed 's/ HG.*cycles per token/ /') <(grep -a -o "cycles per token \[[0-9, ]*\]" t1c_top.txt) 2>/dev/null
echo "== prefill / Pi0.5 regression, cycle-by-cycle comparison"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee t1c_cmp.txt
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
grep -q "all cycle-identical and passed" t1c_cmp.txt || ok=0
if [ $ok = 1 ]; then
  git add mk_loop.py layer_loop.v npu_top.v npu_board.v test_top.py Makefile.top run_top.sh step_t1c.sh && git commit -qm "whole-chip T1c: npu_top (APB3 + AXI4 + reset synchronizer + interrupt), board-level test bit-identical" && git log --oneline | head -1
else echo "not committing, restoring the original files"; cp bak_t1c/* .; exit 1; fi
