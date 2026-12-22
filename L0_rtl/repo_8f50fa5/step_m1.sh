#!/bin/bash
# M1 (architecture review step 2, measurement only, no RTL change):
#   B0: classify every prefill cycle (matrix computing / matrix waiting for weights / nq / attn / pj / mlp vector phase / other), to see how busy the matrix array is.
#       test_b0.py is generated automatically from test_pd.py (adds only one monitor coroutine); the 4 groups of run_pd + 2 larger configs.
#   A1: synthesize MAC array slices of 4 more sizes (R x C = 4x4, 16x8, 8x16, 16x16; 8x8 from the T1e-3 result), and solve how much of the area is
#       "per PE" / "per column" / "~C^2 (column-alignment triangle)" / "per row" / fixed, then extrapolate to full size.
cd ~/chip3; source ~/chip/venv/bin/activate
export PYTHONPATH=$PWD:$PYTHONPATH
D="${DL:-$HOME/Downloads}"
[ "$(md5sum < syn/run_syn.py | cut -d' ' -f1)" = "d4eb5e82e3226e89a5247ad6ab1403bd" ] || { echo "syn/run_syn.py differs from my version, not changing it"; exit 1; }
[ -f test_pd.py ] && [ -f Makefile.pd ] && [ -f t1e3_b1.txt ] || { echo "test_pd.py / Makefile.pd / t1e3_b1.txt missing"; exit 1; }
python3 m1/patch_syn.py || exit 1
python3 m1/patch_b0.py || exit 1
sed -e 's/test_pd/test_b0/g' -e 's/sim_build_pd/sim_build_b0/' Makefile.pd > Makefile.b0
echo "== B0: per-cycle prefill classification (6 groups, about 10-30 minutes)"
python3 mk_loop.py > /dev/null || exit 1
python3 gen_rsqrt_lut.py > /dev/null
: > m1_b0.txt
for c in "4 4 2 16 2 8 32 1 3 4 1 1 2 5" "8 4 1 16 1 8 8 1 2 4 1 1 2 7" "4 8 2 32 2 16 64 0 3 4 2 0 2 9" "4 4 3 32 4 8 32 1 3 5 1 0 3 11" \
         "4 8 4 64 4 16 128 1 3 4 1 1 1 13" "8 8 2 64 4 16 128 1 3 4 1 1 1 17"; do
  set -- $c
  rm -rf sim_build_b0 results.xml
  LC_R=$1 LC_C=$2 LC_MB=$3 LC_DM=$4 LC_H=$5 LC_D=$6 LC_F=$7 LC_I8=$8 LC_NBUF=$9 LC_LAT=${10} LC_THR=${11} LC_WSRC=${12} LM_NL=${13} LC_SEED=${14} \
    make -f Makefile.b0 > b0.log 2>&1
  if grep -aq "B0 R=" b0.log; then grep -a -o "B0 R=.*" b0.log | tee -a m1_b0.txt; grep -a -q "TESTS=1 PASS=1" b0.log || echo "   (note: this test group itself did not pass; the ratios above are for reference only)"
  else echo "config [$c] has no B0 result:"; grep -a -E "AssertionError|rror" b0.log | cut -c1-200 | head -4; fi
done
python3 - <<'PY' | tee m1_b0_summary.txt
import re
print("== B0 result: prefill cycle classification (% of total prefill cycles)")
print(f"{'config':34s} {'total cyc':>9s} {'computing':>9s} {'wait wt':>7s} {'nq':>6s} {'attn':>6s} {'pj':>6s} {'mlp':>6s} {'other':>6s}")
for l in open("m1_b0.txt"):
    kv = dict(re.findall(r"(\w+)=(\d+)", l)); t = int(kv["total"]); f = lambda k: 100 * int(kv.get(k, 0)) / t
    cfg = f"R{kv['R']} C{kv['C']} M{kv['M']} DM{kv['DM']} H{kv['H']} D{kv['D']} F{kv['F']}"
    print(f"{cfg:34s} {t:8d} {f('G_run'):7.1f}% {f('G_wait'):6.1f}% {f('V_nq'):5.1f}% {f('V_attn'):5.1f}% {f('V_pj'):5.1f}% {f('V_mlp'):5.1f}% {f('other'):5.1f}%")
PY
echo "== A1: synthesize MAC arrays of 4 sizes (first batch about 30-60 minutes, 16x16 alone in a second batch about 1-2 hours)"
export SYN_CG=1 SYN_OUTD=syn/out_a1 SYN_TLIM=7200 SYN_NPATH=4
./syn/run_s7.sh a1_44 a1_168 a1_816 > /dev/null 2>&1; cp syn/s7_out.txt m1_a1_b1.txt
./syn/run_s7.sh a1_1616 > /dev/null 2>&1; cp syn/s7_out.txt m1_a1_b2.txt
python3 - <<'PY' | tee m1_a1_summary.txt
import re
def load(files):
    r = {}
    for f in files:
        for l in open(f, errors="ignore"):
            m = re.match(r".*SYN\[asap7\] (\S+) \(.*?\): area (\d+) um\^2; (.*)", l)
            if m:
                fq = re.findall(r"after timing repair (\d+) MHz", m.group(3)); r[m.group(1)] = (fq[-1] if fq else "?", int(m.group(2)))
    return r
r = load(["t1e3_b1.txt", "m1_a1_b1.txt", "m1_a1_b2.txt"])
pts = [("a1_44", 4, 4), ("pf_gemm", 8, 8), ("a1_168", 16, 8), ("a1_816", 8, 16), ("a1_1616", 16, 16)]
print("== A1: MAC array slices (S=2), standard-cell area / frequency")
for n, R, C in pts:
    if n in r: print(f"  R={R:2d} C={C:2d}  MAC={R*C*2:4d}  area {r[n][1]:7d} um2  ({r[n][1]/(R*C*2):6.1f} um2/MAC)  {r[n][0]} MHz")
    else: print(f"  R={R:2d} C={C:2d}  no result")
ok = [(R, C, r[n][1]) for n, R, C in pts if n in r]
if len(ok) == 5:
    # area = a*R*C (PE pairs, S=2 MACs each) + b*C (per-column periphery) + c*C^2 (column-alignment triangle) + e*R (per row) + d (fixed)
    A = [[R * C, C, C * C, R, 1] for R, C, _ in ok]; y = [float(v) for _, _, v in ok]
    n = 5; M = [A[i] + [y[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(M[k][i])); M[i], M[p] = M[p], M[i]
        for k in range(n):
            if k != i:
                f = M[k][i] / M[i][i]; M[k] = [M[k][j] - f * M[i][j] for j in range(n + 1)]
    a, b, c, e, d = [M[i][n] / M[i][i] for i in range(n)]
    print(f"  fit: per MAC {a/2:.1f} um2 | per column {b:.0f} um2 | column alignment {c:.1f} um2 x C^2 | per row {e:.0f} um2 | fixed {d:.0f} um2")
    for R, C, S in ((128, 128, 4), (256, 256, 4)):
        pe = a / 2 * R * C * S; col = b * C; tri = c * C * C; row = e * R
        tot = pe + col + tri + row + d
        print(f"  extrapolated R={R} C={C} S={S} ({R*C*S} MAC): total {tot/1e6:.2f} mm2 = PE {100*pe/tot:.0f}% + per column {100*col/tot:.0f}% + column alignment {100*tri/tot:.0f}% + per row {100*row/tot:.0f}% + fixed {100*d/tot:.0f}%")
PY
tar czf "$D/m1_results.tgz" m1_b0.txt m1_b0_summary.txt m1_a1_b1.txt m1_a1_b2.txt m1_a1_summary.txt syn/out_a1/*/sta.txt syn/out_a1/*/paths.txt 2>/dev/null && echo "results packed: Downloads/m1_results.tgz (please send me this file)"
git add syn/run_syn.py test_b0.py Makefile.b0 m1/ step_m1.sh m1_b0_summary.txt m1_a1_summary.txt && git commit -qm "M1: B0 prefill cycle classification + A1 array area breakdown (measurement only)" && git log --oneline | head -1
