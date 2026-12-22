#!/bin/bash
# step_promote.sh -- puts the result of the ECO routing trial (step_ecor.sh) back into chip4, then runs a formal RCX signoff in chip4 (step_rcx.sh).
#   Afterwards step_finish.sh (VER=chip_v1p1 SLEWMAX=0) finishes and produces the GDS. v1.0 (frozen/chip_v1) / release_v1 are not touched.
# Gate (trial result; chip4 untouched if it fails): ER_DONE; max_slew 0; wc / bc setup / hold violations 0; DRC violations 0 in the last detailed-routing iteration
# Backup: chip4's current 5_2_route.odb (sixth round) / 5_2_route_rcx.spef / rcx5a.txt -> keep_eco6_route/ (stops if already present, no overwrite)
# Waiver (a small number of reviewed slew violations): SLEWN = allowed count, SLEWPS = max excess in ps for each (both default 0 = must be cleared); the list is written to $ER/slew_waiver.txt
# Usage: sbatch -p bigmem -c 8 --mem=560G -t 6:00:00 -J promote -o $SCR/v11/promote.out --wrap "bash $NPU/v2/v11/step_promote.sh"
NPU=${NPU:-$HOME/npu}; SCR=${SCR:-/scratch/$USER}
J=${JOBS:-$NPU/jobs/chip1}; G=${OUT:-$SCR/chip4}; ER=${ER:-$SCR/v11/er}
S=$G/orfs/results/asap7/npu_chip/base; R2=$G/keep_eco6_route; L=$ER/ecor_run.out; SLEWN=${SLEWN:-0}; SLEWPS=${SLEWPS:-0}
echo "   slew waiver limit: $SLEWN, each at most $SLEWPS ps over"
echo "== v1.1 promote to chip4 + RCX signoff  $(date)  node $(hostname)"
echo "== 0) gate: result of the ECO routing trial ($L)"
[ -s $L ] && grep -aq "^ER_DONE" $L || { echo "   trial not finished <<<"; exit 1; }
[ -s $ER/res/5_2_route_ecor.odb ] || { echo "   no $ER/res/5_2_route_ecor.odb <<<"; exit 1; }
python3 - $L $ER/slew_after.txt $SLEWN $SLEWPS $ER/slew_waiver.txt << 'PY' || { echo "   trial result failed the gate, chip4 untouched <<<"; exit 1; }
import re, sys
t = open(sys.argv[1], errors="replace").read(); bad = 0
m = re.search(r"^ER_V1 max_slew (\d+)", t, re.M); n = int(m.group(1)) if m else -1
SN, SP = int(sys.argv[3]), float(sys.argv[4])
viol = []
try:
    for l in open(sys.argv[2], errors="replace"):
        mm = re.match(r"^\s*(\S+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\(VIOLATED\)", l)
        if mm: viol.append((mm.group(1), float(mm.group(3)), -float(mm.group(4))))
except OSError: pass
worst = max((v[2] for v in viol), default=0.0)
ok = n >= 0 and n <= SN and worst <= SP and len(viol) == n
print(f"   max_slew violations {n} (at most {worst:.1f} ps over; waiver limit {SN} / {SP:g} ps)" + ("" if ok else "  <<<")); bad |= not ok
if n > 0 and ok:
    with open(sys.argv[5], "w") as w:
        w.write("# v1.1 slew waiver list (RCX, library limit 320 ps): pin / slew ps / excess ps\n")
        for v in sorted(viol, key=lambda x: -x[2]): w.write(f"{v[0]} {v[1]:.2f} {v[2]:.2f}\n")
    print(f"   waiver list -> {sys.argv[5]}")
for c in ("wc", "bc"):
    m = re.search(rf"^ER_TIM1 {c} setup (\d+) \S+ hold (\d+) \S+", t, re.M)
    if not m: print(f"   {c}: timing not read <<<"); bad = 1; continue
    s, h = int(m.group(1)), int(m.group(2)); print(f"   {c} setup violations {s}, hold violations {h}" + ("" if s == h == 0 else "  <<<")); bad |= (s + h) > 0
d = re.findall(r"DRT-0199\]\s+Number of violations = (\d+)", t)
print(f"   DRC violations in the last detailed-routing iteration {d[-1] if d else 'not read'}" + ("" if d and d[-1] == "0" else "  <<<")); bad |= not d or d[-1] != "0"
m = re.search(r"^ER_TIM1 worst (.*)$", t, re.M); print("   worst slack:", m.group(1) if m else "?")
sys.exit(1 if bad else 0)
PY
echo "   passed"

echo "== 1) back up round six -> $R2, put in the ECO version  $(date +%H:%M)"
[ -s $R2/5_2_route.odb ] && { echo "   $R2 already contains 5_2_route.odb, not overwriting (look first) <<<"; exit 1; }
mkdir -p $R2
md5sum $S/5_2_route.odb > $R2/md5_round6.txt
for f in $S/5_2_route.odb $G/5_2_route_rcx.spef $G/rcx5a.txt; do [ -e $f ] && mv $f $R2/ && echo "   $(basename $f) -> $R2/"; done
cp -p $S/5_2_route.sdc $R2/ 2>/dev/null
cp -p $ER/res/5_2_route_ecor.odb $S/5_2_route.odb && echo "   5_2_route.odb = ECO-routed version ($(du -h $S/5_2_route.odb | cut -f1))"
cmp -s $S/5_2_route.odb $ER/res/5_2_route_ecor.odb || { echo "   mismatch after copy <<<"; exit 1; }
md5sum $S/5_2_route.odb | sed 's/^/   md5 /'

echo "== 2) formal RCX signoff in chip4 (step_rcx.sh)  $(date +%H:%M)"
OUT=$G bash $J/step_rcx.sh || { echo "   RCX not finished <<<"; exit 1; }
echo "== 3) signoff result"
grep -aE "^RCX5A_(VIOL|DRV)" $G/rcx5a.txt | sed 's/^/   /'
python3 - $G/rcx5a.txt $SLEWN << 'PY'
import re, sys
t = open(sys.argv[1], errors="replace").read(); SN = int(sys.argv[2])
v = re.findall(r"^RCX5A_VIOL \w+ \w+ (\d+)", t, re.M); s = re.search(r"^RCX5A_DRV max_slew (\S+)", t, re.M)
ok = len(v) == 4 and all(x == "0" for x in v) and s and s.group(1).isdigit() and int(s.group(1)) <= SN
print(f"== signoff: setup / hold all 0, max_slew {s.group(1) if s else '?'} (waiver limit {SN}), ready to finish" if ok else "== signoff did not fully pass, do not finish yet <<<")
sys.exit(0 if ok else 1)
PY
