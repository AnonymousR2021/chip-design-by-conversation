#!/bin/bash
# chk_drt.sh -- read-only check before submitting step 4 (detailed routing). Changes nothing, only writes temporary files in /tmp.
# Usage: bash chk_drt.sh 2>&1 | tee ~/chk_drt.txt
SCR=${SCR:-/scratch/$USER}
NPU=${NPU:-$HOME/npu}
SIF=$NPU/images/orfs.sif
G=$SCR/chip4; B=$G/orfs/results/asap7/npu_chip/base; R=$G/orfs/reports/asap7/npu_chip/base; LG=$G/orfs/logs/asap7/npu_chip/base

echo "==== 1) input files"
ls -l --time-style=+%m-%d_%H:%M $B/5_1_grt.odb $B/*.sdc 2>&1
echo "-- existing 5_2 / 5_3 / 6 results (there should be none):"; ls -l --time-style=+%m-%d_%H:%M $B/5_2* $B/5_3* $B/6_* 2>/dev/null || echo "   none"

echo; echo "==== 2) congestion report"
ls -l --time-style=+%m-%d_%H:%M $R/congestion*.rpt 2>&1
for f in $R/congestion.rpt; do
python3 - "$f" << 'PY'
import sys, re, collections
t = open(sys.argv[1], errors="replace").read()
recs = re.split(r"(?=violation type:)", t)
recs = [r for r in recs if r.startswith("violation type:")]
print(f"   {sys.argv[1].split('/')[-1]}: {len(recs)} congestion markers in total")
if not recs: print("   (no markers, or unrecognized format; first 10 lines:)"); print("\n".join("      " + l for l in t.splitlines()[:10])); sys.exit()
bylayer = collections.Counter(); bytype = collections.Counter(); ov = collections.Counter(); boxes = []
for r in recs:
    ty = re.search(r"violation type:\s*(.*)", r).group(1).strip(); bytype[ty] += 1
    m = re.search(r"bbox\s*=\s*\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)\s*-\s*\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)\s*on Layer\s*(\S+)", r)
    o = re.search(r"overflow:\s*(\d+)", r); o = int(o.group(1)) if o else 1
    if m:
        x1, y1, x2, y2, L = float(m[1]), float(m[2]), float(m[3]), float(m[4]), m[5]
        bylayer[L] += 1; ov[L] += o; boxes.append(((x1 + x2) / 2, (y1 + y2) / 2, L, o))
print("   by type:", dict(bytype))
print("   by layer (markers / overflow sum):", {L: (bylayer[L], ov[L]) for L in sorted(bylayer)})
if boxes:
    xs = [b[0] for b in boxes]; ys = [b[1] for b in boxes]
    print(f"   range x {min(xs):.0f} ~ {max(xs):.0f} um, y {min(ys):.0f} ~ {max(ys):.0f} um")
    g = collections.Counter((int(b[0] // 500) * 500, int(b[1] // 500) * 500) for b in boxes)
    print("   densest 10 blocks of 500 um (bottom-left x, y: markers):", ", ".join(f"({x},{y}):{n}" for (x, y), n in g.most_common(10)))
    print(f"   500 um blocks with markers: {len(g)}")
PY
done

echo; echo "==== 3) memory / time of earlier detailed-routing trials (drtprobe etc.)"
for f in $(find $SCR -maxdepth 7 -name "5_2_route*.log" 2>/dev/null | head -20); do
  m=$(grep -aoE "Peak memory: [0-9]+KB" $f | tail -1 | grep -oE "[0-9]+"); t=$(grep -aoE "Elapsed time: [0-9:.]+" $f | tail -1 | awk '{print $3}')
  nv=$(grep -aoE "Number of violations = [0-9]+" $f | tail -1 | grep -oE "[0-9]+$"); th=$(grep -aoE "(Using|thread)[^\n]{0,30}[0-9]+ threads?" $f | head -1)
  echo "   $(date -r $f +%m-%d_%H:%M) $f"
  echo "      memory $(awk -v m=${m:-0} 'BEGIN{printf "%.1f", m/1048576}') GB  time ${t:-?}  DRC violations ${nv:-?}  $th"
done
echo "-- size of the corresponding 5_1_grt.odb (for estimating memory):"; find $SCR -maxdepth 7 -name "5_1_grt.odb" -printf "   %TF_%TH:%TM %10s  %p\n" 2>/dev/null | head -10

echo; echo "==== 4) this 5_1 log: wire length / congestion / memory"
grep -aE "Total wirelength|GRT-0118|GRT-0124|GRT-0305|GRT-0306|Peak memory|Elapsed time" $LG/5_1_grt.log 2>/dev/null | tail -8 | sed 's/^/   /'

echo; echo "==== 5) ORFS detail_route.tcl: does the have_routes removal patch apply (dry run in /tmp)"
T=$(mktemp -d)
apptainer exec --cleanenv $SIF cat /OpenROAD-flow-scripts/flow/scripts/detail_route.tcl > $T/orig.tcl 2>$T/err.txt || { echo "   cannot read it (apptainer not usable on the login node?):"; cat $T/err.txt | head -3; }
if [ -s $T/orig.tcl ]; then
python3 - $T/orig.tcl $T/nohr.tcl << 'PY' && echo "   patch applies" || echo "   patch does not apply <<<"
import sys, re
s = open(sys.argv[1]).read()
s2, n = re.subn(r"if \{ !\[grt::have_routes\] \} \{.*?\n\}\n", "# removed\n", s, count=1, flags=re.S)
if n != 1 or "have_routes" in s2: sys.exit(1)
open(sys.argv[2], "w").write(s2); print(f"   {len(s.splitlines())} -> {len(s2.splitlines())} lines")
PY
echo "-- full detail_route.tcl (to see default parameters):"; sed 's/^/   | /' $T/orig.tcl
echo "-- default values of ORFS variables related to detailed routing:"
apptainer exec --cleanenv $SIF bash -c "grep -A4 -E '^(DETAILED_ROUTE_ARGS|DETAILED_ROUTE_END_ITERATION|DETAILED_ROUTE_DRT_ARGS|SKIP_ANTENNA_REPAIR_POST_DRT|DRT_|MAX_REPAIR_ANTENNAS_ITER_DRT):' /OpenROAD-flow-scripts/flow/scripts/variables.yaml 2>/dev/null" | head -60 | sed 's/^/   | /'
fi
rm -rf $T

echo; echo "==== 6) disk"
df -h $SCR 2>&1 | sed 's/^/   /'
(getquota 2>/dev/null || true) | head -20 | sed 's/^/   /'
du -sh $G/orfs/results 2>/dev/null | sed 's/^/   results /'
echo "==== end"
