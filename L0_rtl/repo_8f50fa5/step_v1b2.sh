#!/bin/bash
# Vector unit V1b2 (timing): sta17 shows the slowest paths all start at the read register rdA -- one rdA feeds all multipliers of rmsnorm / rowquant / rope / element-wise,
#   each bit with a fanout in the hundreds; the buffer tree alone is 0.5 ns, plus 0.9 ns of array multiplier. Two changes:
#   1) RTL: one copy of the read register per user, updated only during its own operation (cycles and results unchanged; compared item by item with V1b using Verilator, L=1/4/8 x 3 groups x 200 operations);
#   2) synthesis: multipliers use Booth encoding (Yosys synth -booth), much shallower than the default array multiplier -- all three modules benefit, so timing is remeasured for all three.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
[ "$(md5sum < vec_unit.v | cut -d' ' -f1)" = "a9f1d54b48a1a01f2d0fb48bb4b69fb1" ] || {
  tar czf "${DL:-$HOME/Downloads}/vec_src_now.tgz" vec_unit.v rmsnorm.v rowquant.v vec_misc.v dec_core.v
  echo "vec_unit.v differs from my version (V1b), not overwriting; packed to Downloads/vec_src_now.tgz"; exit 1; }
mkdir -p bak_v1b2 && cp vec_unit.v bak_v1b2/ && cp v1b2/vec_unit.v .
iverilog -g2012 -o /tmp/chk_$$.vvp -I. dec_core.v vec_unit.v rmsnorm.v rowquant.v vec_misc.v gemv_g128.v decode_attn.v mem_sys.v ms_rd.v kv_wr.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; cp bak_v1b2/vec_unit.v .; exit 1; }
echo "compile check passed"
ok=1
for s in run_vu run_dc run_ld run_pd; do
  ./$s.sh > v1b2_$s.txt 2>&1
  a=$(grep -a -E "VU L=|DC C=|LD C=|PD R=" v1b_$s.txt | sed 's/^[0-9.]*ns *//' | md5sum); b=$(grep -a -E "VU L=|DC C=|LD C=|PD R=" v1b2_$s.txt | sed 's/^[0-9.]*ns *//' | md5sum)
  n=$(grep -a -c -E "VU L=|PASS=1 FAIL=0" v1b2_$s.txt)
  if [ "$a" = "$b" ] && ! grep -aqE "FAIL=[1-9]|no result line|ERROR" v1b2_$s.txt; then echo "$s: passed, result lines identical to V1b line by line (incl. cycles)"; else echo "$s: differs from V1b or failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" v1b2_$s.txt | head -5; fi
done
echo "== prefill / Pi0.5 regression, cycle-by-cycle comparison"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee v1b2_cmp.txt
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
grep -q "all cycle-identical and passed" v1b2_cmp.txt || ok=0
if [ $ok = 1 ]; then
  git add vec_unit.v syn/run_syn.py syn/run_s7.sh step_v1b2.sh && git commit -qm "vector unit V1b2: read registers split per user; optional Booth multipliers in synthesis" && git log --oneline | head -1
else
  echo "not committing, restoring vec_unit.v"; cp bak_v1b2/vec_unit.v .; exit 1
fi
echo "== three modules: synthesis (Booth) + placement + timing (with clock gating), in parallel, about 30-45 minutes"
O=syn/out_asap7v1b2; mkdir -p $O; [ -d syn/out_asap7/lib ] && [ ! -d $O/lib ] && cp -r syn/out_asap7/lib $O/
SYN_CG=1 SYN_BOOTH=1 SYN_OUTD=$O SYN_VCD=/none SYN_NPATH=15 ./syn/run_s7.sh gemv_p dattn_p vec_p 2>&1 | grep -a -E "SYN|failed|exceeded" | sed 's/; power.*//' | cut -c1-700
for m in gemv_p dattn_p vec_p; do [ -f $O/$m/sta.txt ] && cp $O/$m/sta.txt "${DL:-$HOME/Downloads}/sta18_$m.txt"; done
echo "timing reports: Downloads/sta18_*.txt"
