#!/bin/bash
# Timing V1b5: gemv stage 1 (sum of two products + accumulation into the in-group partial sum, about 1.23 ns) split into two cycles: products registered first (stage P), accumulated the next cycle.
#   Results bit-identical; each output block 1 cycle later; when a group has only two beats (G = 2*KP) the group's last beat occasionally waits 1 more cycle (real decode uses G = 128, practically unaffected).
#   Already compared with V1b4 using Verilator on my side (NL/S = 8/2, 4/2, 8/1, 4/4; random stalls on the weight / scale streams; 40 random tasks per group, incl. INT4/INT8,
#   per-channel/grouped modes): block index and data of every output block all identical.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
[ "$(md5sum < gemv_g128.v | cut -d' ' -f1)" = "70c310dead14062a0f5c2e400c28179e" ] || { tar czf "${DL:-$HOME/Downloads}/vec_src_now.tgz" gemv_g128.v; echo "gemv_g128.v differs from my version (V1b4), not overwriting; packed to Downloads/vec_src_now.tgz"; exit 1; }
mkdir -p bak_v1b5 && cp gemv_g128.v bak_v1b5/ && cp v1b5/gemv_g128.v .
iverilog -g2012 -o /tmp/chk_$$.vvp -I. dec_core.v vec_unit.v rmsnorm.v rowquant.v vec_misc.v gemv_g128.v decode_attn.v mem_sys.v ms_rd.v kv_wr.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; cp bak_v1b5/gemv_g128.v .; exit 1; }
echo "compile check passed"
ok=1
T="run_gv run_gvm run_dc run_ld run_pd run_vu run_da run_dam run_kvw"
for s in $T; do
  ./$s.sh > v1b5_$s.txt 2>&1
  n=$(grep -a -c -E "VU L=|all bit-identical|PASS=1 FAIL=0" v1b5_$s.txt)
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" v1b5_$s.txt; then echo "$s: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" v1b5_$s.txt | head -4; else echo "$s: passed ($n lines)"; fi
done
c() { grep -a -c "$1" v1b5_$2.txt; }
r="vu $(c 'VU L=' run_vu)/5 gv $(c 'all bit-identical' run_gv)/5 gvm $(c 'PASS=1 FAIL=0' run_gvm)/6 da $(c 'DA DL=' run_da)/5 dam $(c 'PASS=1 FAIL=0' run_dam)/6 kvw $(c 'PASS=1 FAIL=0' run_kvw)/6 dc $(c 'PASS=1 FAIL=0' run_dc)/6 ld $(c 'PASS=1 FAIL=0' run_ld)/5 pd $(c 'PASS=1 FAIL=0' run_pd)/4"
echo "$r"
for x in $r; do case $x in */*) [ "${x%/*}" = "${x#*/}" ] || ok=0;; esac; done
echo "== decode cycles per token: V1b4 -> V1b5"
paste <(grep -a -o "DC C=[0-9]* HG=[0-9]*.*cycles per token \[[0-9, ]*\]" v1b4_run_dc.txt | sed 's/ HG.*cycles per token/ cycles per token/') <(grep -a -o "cycles per token \[[0-9, ]*\]" v1b5_run_dc.txt) 2>/dev/null
echo "== prefill / Pi0.5 regression, cycle-by-cycle comparison"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee v1b5_cmp.txt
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
grep -q "all cycle-identical and passed" v1b5_cmp.txt || ok=0
if [ $ok = 1 ]; then
  git add gemv_g128.v step_v1b5.sh && git commit -qm "timing V1b5: gemv stage 1 split into product | accumulate over two cycles (results unchanged)" && git log --oneline | head -1
else echo "not committing, restoring gemv_g128.v"; cp bak_v1b5/gemv_g128.v .; exit 1; fi
echo "== gemv: synthesis + placement + timing (with clock gating), about 15-20 minutes"
O=syn/out_asap7v1b5; mkdir -p $O; [ -d syn/out_asap7/lib ] && [ ! -d $O/lib ] && cp -r syn/out_asap7/lib $O/
SYN_CG=1 SYN_OUTD=$O SYN_VCD=/none SYN_NPATH=15 ./syn/run_s7.sh gemv_p 2>&1 | grep -a -E "SYN|failed|exceeded" | sed 's/; power.*//' | cut -c1-700
[ -f $O/gemv_p/sta.txt ] && cp $O/gemv_p/sta.txt "${DL:-$HOME/Downloads}/sta21_gemv_p.txt" && echo "timing report: Downloads/sta21_gemv_p.txt"
