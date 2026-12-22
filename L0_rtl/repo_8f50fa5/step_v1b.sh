#!/bin/bash
# Vector-unit rework V1b (timing): rowquant's first-pass max split into three stages |x| / comparison tree / running max; rmsnorm's first-pass L-way sum added pairwise and registered once;
#   the multiplication of the RoPE table base computed once at start. Turned on only inside vec_unit (PIPE=1), prefill unchanged.
#   Results bit-identical, 1-2 more cycles per section of each RMSNORM / QUANT operation. Already compared with V1a using Verilator on my side (L=1/2/4/8, 12 groups x 200 random operations,
#   vmem write sequence, external reads and sfile all identical).
# After the regression passes, commit, then run ASAP7 synthesis + placement + timing on vec_p alone (with clock gating), listing the worst 15 paths, about 20-30 minutes.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
ok=1
while read h f; do
  [ "$(md5sum < $f | cut -d' ' -f1)" = "$h" ] || { echo "$f differs from my version (V1a), not overwriting"; ok=0; }
done <<'M'
e0cd9901407068474b58388d1ac5cae6 vec_unit.v
46e2ec0ba130804dff5b757904527ffe rmsnorm.v
a9269abd35bdd51073615ef2c9127bd2 rowquant.v
57a509b0c6a76d6639f0faa134c0e484 vec_misc.v
M
if [ $ok = 0 ]; then
  tar czf "${DL:-$HOME/Downloads}/vec_src_now.tgz" vec_unit.v rmsnorm.v rowquant.v vec_misc.v dec_core.v
  echo "current files packed to Downloads/vec_src_now.tgz, please send it to me"; exit 1
fi
mkdir -p bak_v1b && cp vec_unit.v rmsnorm.v rowquant.v vec_misc.v bak_v1b/
cp v1b/*.v .
iverilog -g2012 -o /tmp/chk_$$.vvp -I. dec_core.v vec_unit.v rmsnorm.v rowquant.v vec_misc.v gemv_g128.v decode_attn.v mem_sys.v ms_rd.v kv_wr.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; cp bak_v1b/*.v .; exit 1; }
echo "compile check passed"
T="run_vu run_gv run_gvm run_da run_dam run_kvw run_dc run_ld run_pd"
for s in $T; do
  echo "== $s"; ./$s.sh 2>&1 | tee v1b_$s.txt | grep -a -E "VU L=|DC C=|LD C=|no result line|FAIL=[1-9]|ERROR|rror" | cut -c1-200
done
echo "== decode cycles per token: V1a -> V1b"
paste <(grep -a -o "DC C=[0-9]* HG=[0-9]*.*cycles per token \[[0-9, ]*\]" v1a_run_dc.txt | sed 's/ HG.*cycles per token/ cycles per token/') <(grep -a -o "cycles per token \[[0-9, ]*\]" v1b_run_dc.txt) 2>/dev/null
echo "== prefill / Pi0.5 regression, cycle-by-cycle comparison"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee v1b_cmp.txt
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
for s in $T; do
  if grep -aqE "FAIL=[1-9]|no result line|MEM_SYS_ERROR|ERROR" v1b_$s.txt; then echo "$s has failures"; ok=0; fi
done
c() { grep -a -c "$1" v1b_$2.txt; }
r="vu $(c 'VU L=' run_vu)/5 gv $(c 'all bit-identical' run_gv)/5 gvm $(c 'PASS=1 FAIL=0' run_gvm)/6 da $(c 'DA DL=' run_da)/5 dam $(c 'PASS=1 FAIL=0' run_dam)/6 kvw $(c 'PASS=1 FAIL=0' run_kvw)/6 dc $(c 'PASS=1 FAIL=0' run_dc)/6 ld $(c 'PASS=1 FAIL=0' run_ld)/5 pd $(c 'PASS=1 FAIL=0' run_pd)/4"
echo "$r"
for x in $r; do case $x in */*) [ "${x%/*}" = "${x#*/}" ] || ok=0;; esac; done
grep -q "all cycle-identical and passed" v1b_cmp.txt || ok=0
if [ $ok = 1 ]; then
  git add vec_unit.v rmsnorm.v rowquant.v vec_misc.v syn/run_syn.py syn/run_s7.sh step_v1b.sh && git commit -qm "vector unit V1b: rowquant max / rmsnorm sum staged, RoPE base precomputed (results unchanged)" && git log --oneline | head -1
else
  echo "not committing, restoring the original files (backup in bak_v1b/)"; cp bak_v1b/*.v .; exit 1
fi
echo "== vec_p synthesis + placement + timing (with clock gating), about 20-30 minutes"
O=syn/out_asap7v1b; mkdir -p $O; [ -d syn/out_asap7/lib ] && [ ! -d $O/lib ] && cp -r syn/out_asap7/lib $O/
SYN_CG=1 SYN_OUTD=$O SYN_VCD=/none SYN_NPATH=15 ./syn/run_s7.sh vec_p 2>&1 | grep -a -E "SYN|failed|exceeded" | sed 's/; power.*//' | cut -c1-700
[ -f $O/vec_p/sta.txt ] && cp $O/vec_p/sta.txt "${DL:-$HOME/Downloads}/sta17_vec_p.txt" && echo "timing report: Downloads/sta17_vec_p.txt"
