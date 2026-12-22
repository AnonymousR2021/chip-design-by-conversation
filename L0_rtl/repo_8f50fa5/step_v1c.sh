#!/bin/bash
# Area V1c: vmem changed from "two full copies" to "two banks by address parity" (total capacity halved). Logically still two read ports:
#   RoPE already takes two cycles per beat, now reading x[i] in cycle 0 and x[i+d/2] in cycle 1, never conflicting; ACT / ADD run at full speed when the two sources differ in parity, automatically at half speed when equal (same results).
#   The vmem allocation in the tests (test_dc / test_ld / test_pd) gives the residual add and SwiGLU sources different parities, keeping full speed.
#   Already compared with V1b3 using Verilator on my side (L=1/2/4/8 x 3 groups x 250 random operations): write sequence, external reads and sfile all identical.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
[ "$(md5sum < vec_unit.v | cut -d' ' -f1)" = "9e219762e83325e2b538b64bd5a6cf02" ] || { tar czf "${DL:-$HOME/Downloads}/vec_src_now.tgz" vec_unit.v; echo "vec_unit.v differs from my version (V1b3), not overwriting; packed to Downloads/vec_src_now.tgz"; exit 1; }
mkdir -p bak_v1c && cp vec_unit.v test_dc.py test_ld.py test_pd.py bak_v1c/
python3 - <<'PY' || { echo "patching the test files failed, not changing them"; cp bak_v1c/test_*.py .; exit 1; }
VAL_OLD = '''    def valloc(n):
        a = vptr[0]
        vptr[0] += n + 2
        return a'''
VAL_NEW = '''    def valloc(n, par=None):
        # Area V1c: vmem split into two banks by address parity; the two sources of element-wise operations (residual add, SwiGLU) must be at addresses of different parity for full speed
        a = vptr[0]
        if par is not None and a % 2 != par:
            a += 1
        vptr[0] = a + n + 2
        return a'''
for f in ["test_ld.py", "test_pd.py"]:
    t = open(f).read()
    assert t.count(VAL_OLD) == 1, f
    t = t.replace(VAL_OLD, VAL_NEW)
    a = "        vm[nm] = valloc(n)"
    assert t.count(a) == 1, f
    t = t.replace(a, '        vm[nm] = valloc(n, {"X": 0, "OP": 1, "X1": 0, "DN": 1, "G": 0, "U": 1}.get(nm))')
    open(f, "w").write(t)
f = "test_dc.py"; t = open(f).read()
assert t.count(VAL_OLD) == 1, f
t = t.replace(VAL_OLD, VAL_NEW)
a = "        [valloc(n) for n in (NB, NB, NB, NQ, NK, NK, NQ, NK, NQ, NQ, NB, NB, NB, NB, NF, NF, NF, NF, NB, NB)]"
assert t.count(a) == 1, f
t = t.replace(a, "        [valloc(n, p) for n, p in zip((NB, NB, NB, NQ, NK, NK, NQ, NK, NQ, NQ, NB, NB, NB, NB, NF, NF, NF, NF, NB, NB),\n"
                 "                                      (0, None, None, None, None, None, None, None, None, None, 1, 0, None, None, 0, 1, None, None, 1, None))]")
open(f, "w").write(t)
print("vmem allocation in the tests changed to parity placement")
PY
cp v1c/vec_unit.v .
iverilog -g2012 -o /tmp/chk_$$.vvp -I. dec_core.v vec_unit.v rmsnorm.v rowquant.v vec_misc.v gemv_g128.v decode_attn.v mem_sys.v ms_rd.v kv_wr.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; cp bak_v1c/* .; exit 1; }
echo "compile check passed"
ok=1
T="run_vu run_dc run_ld run_pd run_gv run_gvm run_da run_dam run_kvw"
for s in $T; do
  ./$s.sh > v1c_$s.txt 2>&1
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" v1c_$s.txt; then echo "$s: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" v1c_$s.txt | head -4; else echo "$s: passed"; fi
done
c() { grep -a -c "$1" v1c_$2.txt; }
r="vu $(c 'VU L=' run_vu)/5 gv $(c 'all bit-identical' run_gv)/5 gvm $(c 'PASS=1 FAIL=0' run_gvm)/6 da $(c 'DA DL=' run_da)/5 dam $(c 'PASS=1 FAIL=0' run_dam)/6 kvw $(c 'PASS=1 FAIL=0' run_kvw)/6 dc $(c 'PASS=1 FAIL=0' run_dc)/6 ld $(c 'PASS=1 FAIL=0' run_ld)/5 pd $(c 'PASS=1 FAIL=0' run_pd)/4"
echo "$r"
for x in $r; do case $x in */*) [ "${x%/*}" = "${x#*/}" ] || ok=0;; esac; done
echo "== decode cycles per token: V1b5 -> V1c"
paste <(grep -a -o "DC C=[0-9]* HG=[0-9]*.*cycles per token \[[0-9, ]*\]" v1b5_run_dc.txt | sed 's/ HG.*cycles per token/ cycles per token/') <(grep -a -o "cycles per token \[[0-9, ]*\]" v1c_run_dc.txt) 2>/dev/null
echo "== prefill / Pi0.5 regression, cycle-by-cycle comparison"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee v1c_cmp.txt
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
grep -q "all cycle-identical and passed" v1c_cmp.txt || ok=0
if [ $ok = 1 ]; then
  git add vec_unit.v test_dc.py test_ld.py test_pd.py step_v1c.sh && git commit -qm "area V1c: vmem split into two banks by parity (capacity halved), test allocation by parity" && git log --oneline | head -1
else echo "not committing, restoring the original files"; cp bak_v1c/* .; exit 1; fi
echo "== vec_p: synthesis + placement + timing (with clock gating), about 20-25 minutes"
O=syn/out_asap7v1c; mkdir -p $O; [ -d syn/out_asap7/lib ] && [ ! -d $O/lib ] && cp -r syn/out_asap7/lib $O/
SYN_CG=1 SYN_OUTD=$O SYN_VCD=/none SYN_NPATH=15 ./syn/run_s7.sh vec_p 2>&1 | grep -a -E "SYN|failed|exceeded" | sed 's/; power.*//' | cut -c1-700
[ -f $O/vec_p/sta.txt ] && cp $O/vec_p/sta.txt "${DL:-$HOME/Downloads}/sta22_vec_p.txt" && echo "timing report: Downloads/sta22_vec_p.txt"
