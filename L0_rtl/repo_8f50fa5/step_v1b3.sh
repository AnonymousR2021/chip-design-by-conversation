#!/bin/bash
# Timing V1b3 (results and cycles unchanged):
#   1) the config used by gemv's output stage (rscale / shift / s1 / pc) stored once per lane at start (keep, so synthesis does not merge them);
#   2) rmsnorm's (only in vec, PIPE=1) rp / shift amount / gain shift one copy per lane; vec element-wise gsh / op one copy per lane;
#   3) vec's vmem writes registered once before writing the SRAM. Precondition: an operation's destination range is either exactly the source (in place) or non-overlapping -- dloop_asm's allocation satisfies this.
#   Already compared vec with V1b2 using Verilator on my side (L=1/2/4/8, 12 groups x 250 random operations): write sequence, external reads and sfile all identical.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
ok=1
while read h f; do [ "$(md5sum < $f | cut -d' ' -f1)" = "$h" ] || { echo "$f differs from my version, not overwriting"; ok=0; }; done <<'M'
5d4e7591a1d67f457523d6cfb28b606a vec_unit.v
298c02c6924b6b75c0ab056242cc6324 rmsnorm.v
ccd6f01a9b20660ab86d3ef3a7770b25 gemv_g128.v
M
if [ $ok = 0 ]; then tar czf "${DL:-$HOME/Downloads}/vec_src_now.tgz" vec_unit.v rmsnorm.v gemv_g128.v; echo "packed to Downloads/vec_src_now.tgz"; exit 1; fi
mkdir -p bak_v1b3 && cp vec_unit.v rmsnorm.v gemv_g128.v bak_v1b3/ && cp v1b3/*.v .
iverilog -g2012 -o /tmp/chk_$$.vvp -I. dec_core.v vec_unit.v rmsnorm.v rowquant.v vec_misc.v gemv_g128.v decode_attn.v mem_sys.v ms_rd.v kv_wr.v > /tmp/chk_$$.txt 2>&1 \
  || { echo "compile failed:"; head -20 /tmp/chk_$$.txt; cp bak_v1b3/*.v .; exit 1; }
echo "compile check passed"
same() {  # $1 = script, $2 = previous result file
  ./$1.sh > v1b3_$1.txt 2>&1
  local P="VU L=|GV NL=|GVM C=|DA DL=|DAM C=|KVW C=|DC C=|LD C=|PD R="
  if grep -aqE "FAIL=[1-9]|no result line|ERROR" v1b3_$1.txt; then echo "$1: failed <<<"; ok=0; grep -aE "FAIL=[1-9]|rror|no result line" v1b3_$1.txt | head -4; return; fi
  if [ -f "$2" ]; then
    a=$(grep -a -E "$P" $2 | sed 's/^ *[0-9.]*ns *//' | md5sum); b=$(grep -a -E "$P" v1b3_$1.txt | sed 's/^ *[0-9.]*ns *//' | md5sum)
    [ "$a" = "$b" ] && echo "$1: passed, result lines identical to last time line by line (incl. cycles)" || { echo "$1: differs from last time ($2) <<<"; ok=0; }
  else echo "$1: passed $(grep -a -c -E "$P" v1b3_$1.txt) groups (no previous result to compare)"; fi
}
same run_vu v1b2_run_vu.txt; same run_dc v1b2_run_dc.txt; same run_ld v1b2_run_ld.txt; same run_pd v1b2_run_pd.txt
same run_gv v1b_run_gv.txt; same run_gvm v1b_run_gvm.txt; same run_da v1b_run_da.txt; same run_dam v1b_run_dam.txt; same run_kvw v1b_run_kvw.txt
echo "== prefill / Pi0.5 regression, cycle-by-cycle comparison"
for s in run_lc.sh run_lc_silu.sh reg_lm2.sh run_nq.sh run_mlp.sh run_blk.sh run_ls.sh; do
  echo "== $s"; bash $s 2>&1 | grep -a "TESTS=" | awk '{print $6, $3, $4}'
done > new_times.txt
python3 - <<'PY' | tee v1b3_cmp.txt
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
grep -q "all cycle-identical and passed" v1b3_cmp.txt || ok=0
if [ $ok = 1 ]; then
  git add vec_unit.v rmsnorm.v gemv_g128.v step_v1b3.sh && git commit -qm "timing V1b3: config one copy per lane, vec write port registered (results and cycles unchanged)" && git log --oneline | head -1
else echo "not committing, restoring the original files"; cp bak_v1b3/*.v .; exit 1; fi
echo "== three modules: synthesis + placement + timing (with clock gating, no Booth), in parallel, about 30-45 minutes"
O=syn/out_asap7v1b3; mkdir -p $O; [ -d syn/out_asap7/lib ] && [ ! -d $O/lib ] && cp -r syn/out_asap7/lib $O/
SYN_CG=1 SYN_OUTD=$O SYN_VCD=/none SYN_NPATH=15 ./syn/run_s7.sh gemv_p dattn_p vec_p 2>&1 | grep -a -E "SYN|failed|exceeded" | sed 's/; power.*//' | cut -c1-700
for m in gemv_p dattn_p vec_p; do [ -f $O/$m/sta.txt ] && cp $O/$m/sta.txt "${DL:-$HOME/Downloads}/sta19_$m.txt"; done
echo "timing reports: Downloads/sta19_*.txt"
