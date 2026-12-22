#!/bin/bash
#SBATCH -J grtdiag
#SBATCH -p day
#SBATCH -c 12
#SBATCH --mem=200G
#SBATCH -t 1:30:00
#SBATCH -o logs/npu/grtdiag_%j.txt
# 16-tile global-routing diagnosis (read-only, changes nothing in clu1):
#   clu1's first 5_1_grt: congestion after the first routing pass -> "extra iterations" -> Signal 11 segfault in iteration 2. The 2-tile had 0 congestion after the first pass (usage 1.16%).
#   Here: read from 4_cts.odb, do the first global-routing pass with the same layer settings as ORFS, -congestion_iterations 0 (avoiding the crashing part), -allow_congestion,
#   output: overflow per layer, location of each overflowing cell in the congestion report (which tile / which gap / cluster head / bottom channel / top / right side) and the nets through it.
#   Usage: OUT=$SCR/clu1 sbatch -p scavenge --no-requeue grtdiag_clu.sh
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif; NC=${SLURM_CPUS_PER_TASK:-12}; SCR=${SCR:-/scratch/$USER}
G=${OUT:-$SCR/clu1}; NICK=npu_clu; S=$G/orfs/results/asap7/$NICK/base; LG=$G/orfs/logs/asap7/$NICK/base
CH=${CH:-38.88}
echo "start $(date)  node $(hostname)  CPU $NC  dir $G"
for f in $S/4_cts.odb $G/area.txt $G/macro/npu_tile.lef $G/config.mk; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
echo "   4_cts.odb time $(date -r $S/4_cts.odb +%m-%d_%H:%M)"
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
rm -f $G/grtdiag_cong.rpt $G/grtdiag.txt

cat > $G/grtdiag.tcl << 'TCL'
# layer settings: same as ORFS global_route.tcl (use fastroute_setup if present, otherwise the config variables)
if {[llength [info procs fastroute_setup]]} {
  puts "==SETUP== fastroute_setup (ORFS)"; fastroute_setup
} elseif {[info exists ::env(FASTROUTE_TCL)] && [file exists $::env(FASTROUTE_TCL)]} {
  puts "==SETUP== FASTROUTE_TCL $::env(FASTROUTE_TCL)"; source $::env(FASTROUTE_TCL)
} else {
  puts "==SETUP== manual: $::env(MIN_ROUTING_LAYER)-$::env(MAX_ROUTING_LAYER) adj $::env(ROUTING_LAYER_ADJUSTMENT)"
  set_global_routing_layer_adjustment $::env(MIN_ROUTING_LAYER)-$::env(MAX_ROUTING_LAYER) $::env(ROUTING_LAYER_ADJUSTMENT)
  set_routing_layers -signal $::env(MIN_ROUTING_LAYER)-$::env(MAX_ROUTING_LAYER)
}
set t0 [clock seconds]
set ok [catch {global_route -congestion_iterations 0 -allow_congestion -verbose \
  -congestion_report_file /gds/grtdiag_cong.rpt} e]
puts "==GRT== rc $ok  [expr {[clock seconds] - $t0}] s  $e"
exit
TCL

apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/grtdiag.tcl' | $MK open_cts" > $G/grtdiag.txt 2>&1
echo "== openroad ended $(date)  peak memory: $(grep -aoE 'Peak memory: [0-9]+KB' $G/grtdiag.txt | tail -1)"
grep -aE "==SETUP==|==GRT==|GRT-0101|Signal|ERROR" $G/grtdiag.txt | sed 's/^/   /'
echo "== congestion table after the first routing pass (GRT verbose)"
awk '/Final congestion report|Layer +Resource +Demand/{p=1} p{print "   " $0; n++} n>16{exit}' $G/grtdiag.txt
grep -aE "Total wirelength|Final number of vias|GRT-0096|GRT-0097|overflow" $G/grtdiag.txt | head -10 | sed 's/^/   /'
[ -s $G/grtdiag_cong.rpt ] || { echo "no congestion report (possibly 0 congestion, or a different format) -- see $G/grtdiag.txt"; exit 0; }
echo "== congestion report $(wc -l < $G/grtdiag_cong.rpt) lines; first 12 (to see the format):"
head -12 $G/grtdiag_cong.rpt | cut -c1-200 | sed 's/^/   /'

TW=$(grep -m1 -E '^\s*SIZE' $G/macro/npu_tile.lef | awk '{print $2}'); TH=$(grep -m1 -E '^\s*SIZE' $G/macro/npu_tile.lef | awk '{print $4}')
python3 - $G/grtdiag_cong.rpt $G/area.txt $TW $TH << 'PY'
import re, sys, collections
rpt, area, tw, th = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
W, H, X0, X1, Y0, P, N = open(area).read().split(); W, H, X0, Y0, P, N = float(W), float(H), float(X0), float(Y0), float(P), int(N)
def where(x, y):
    if x < X0: return "cluster head (x<tile0)"
    k = int((x - X0) // P)
    if k >= N: return "right side (right of tile%d)" % (N - 1)
    dx = x - X0 - k * P
    if y < Y0: return "bottom channel"
    if y > Y0 + th: return "top"
    if dx <= tw: return "over a tile (%s)" % ("end" if k in (0, N - 1) else "middle")
    return "gap %d-%d" % (k, k + 1)
recs = []; cur = {}
for line in open(rpt, errors="replace"):
    m = re.search(r"violation type:\s*(.*)", line)
    if m: cur = {"type": m.group(1).strip()}; continue
    m = re.search(r"srcs:\s*(.*)", line)
    if m: cur["nets"] = [s.split(":", 1)[-1] for s in m.group(1).split()]; continue
    m = re.search(r"overflow:\s*(-?\d+)", line)
    if m: cur["ovf"] = int(m.group(1))
    m = re.search(r"capacity:\s*(\d+)\s*usage:\s*(\d+)", line)
    if m: cur["cap"], cur["use"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"bbox\s*=\s*\(\s*([-\d.]+),\s*([-\d.]+)\s*\)\s*-\s*\(\s*([-\d.]+),\s*([-\d.]+)\s*\)\s*on Layer\s*(\S+)", line)
    if m:
        x1, y1, x2, y2 = map(float, m.group(1, 2, 3, 4)); cur.update(x=(x1 + x2) / 2, y=(y1 + y2) / 2, w=x2 - x1, layer=m.group(5))
        recs.append(cur); cur = {}
print(f"   parsed {len(recs)} overflowing cells")
if not recs: sys.exit(0)
print(f"   cell size about {recs[0]['w']:.2f} um")
c = collections.Counter((r["layer"], r.get("type", "?")) for r in recs)
print("   by layer / direction:"); [print(f"     {k[0]:4s} {k[1]:28s} {v}") for k, v in sorted(c.items())]
o = collections.Counter(where(r["x"], r["y"]) for r in recs)
print("   by location:"); [print(f"     {k:22s} {v}") for k, v in o.most_common(20)]
xs = sorted(r["x"] for r in recs); ys = sorted(r["y"] for r in recs)
print(f"   x range {xs[0]:.1f} ~ {xs[-1]:.1f} (median {xs[len(xs)//2]:.1f});  y range {ys[0]:.1f} ~ {ys[-1]:.1f} (median {ys[len(ys)//2]:.1f});  die {W} x {H}")
hx = collections.Counter(int(r["x"] // 100) * 100 for r in recs)
print("   by x (per 100 um, top 15):"); [print(f"     x {k:6d}-{k+100:<6d} {v}") for k, v in hx.most_common(15)]
hy = collections.Counter(int(r["y"] // 20) * 20 for r in recs)
print("   by y (per 20 um, top 10):"); [print(f"     y {k:4d}-{k+20:<4d} {v}") for k, v in hy.most_common(10)]
nc = collections.Counter(n for r in recs for n in r.get("nets", []))
print(f"   {len(nc)} nets through overflowing cells, top 25:"); [print(f"     {v:5d}  {k}") for k, v in nc.most_common(25)]
ov = [r for r in recs if "ovf" in r]
if ov:
    ov.sort(key=lambda r: -r["ovf"])
    print("   the 10 cells with the largest overflow:")
    for r in ov[:10]: print(f"     ({r['x']:.1f}, {r['y']:.1f}) {r['layer']} capacity {r.get('cap','?')} used {r.get('use','?')} overflow {r['ovf']}  {where(r['x'], r['y'])}")
PY
echo "end $(date)"
