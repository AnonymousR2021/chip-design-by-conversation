#!/bin/bash
cd ~/chip3; source ~/chip/venv/bin/activate
[ -f baseline_times.txt ] || { echo "baseline_times.txt missing, stopping"; exit 1; }
mkdir -p bak_extmem
cp gemm_top5.v mk_core.py mk_loop.py layer_core.v layer_seq.v layer_loop.v lseq_regs.py lloop_regs.py Makefile.* bak_extmem/ 2>/dev/null
echo "== A) generator replay: regenerate with the existing generators; must be exactly identical to the existing files"
python3 mk_core.py > /dev/null && python3 mk_seq.py > /dev/null && python3 mk_loop.py > /dev/null || { echo "generator error, stopping"; cp bak_extmem/* .; exit 1; }
for f in layer_core.v layer_seq.v layer_loop.v; do
  if cmp -s $f bak_extmem/$f; then echo "  $f identical"; else echo "  $f differs from the existing file (manual edits not in the generators), stopping, restored"; diff bak_extmem/$f $f | head -20; cp bak_extmem/* .; exit 1; fi
done
echo "== B) apply the patch and regenerate"
python3 patch_extmem.py || { echo "patch error, stopping, restored"; cp bak_extmem/* .; exit 1; }
python3 mk_core.py && python3 mk_seq.py && python3 mk_loop.py || { echo "generation error, stopping, restored"; cp bak_extmem/* .; exit 1; }
grep -c "msys (" layer_core.v layer_seq.v layer_loop.v
echo "== C) regression + simulation time comparison (item by item against baseline_times.txt)"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY'
b = [l.split() for l in open("baseline_times.txt") if l.strip()]
n = [l.split() for l in open("new_times.txt") if l.strip()]
bad = 0; cur = ""; k = 0
if len(b) != len(n):
    print(f"line count differs: baseline {len(b)} lines, now {len(n)} lines"); bad += 1
for x, y in zip(b, n):
    if x[0] == "==":
        cur = x[1]; continue
    k += 1
    ok = (y[0] == x[0]) and y[1:] == ["PASS=1", "FAIL=0"]
    if not ok:
        bad += 1
    print(f"  {cur:16s} baseline {x[0]:>11s}  now {y[0]:>11s}  {' '.join(y[1:])}  {'identical' if ok else '<<< not identical'}")
print(f"result: {k} configs, {'all cycle-identical and passed' if bad == 0 else f'{bad} mismatches'}")
PY
