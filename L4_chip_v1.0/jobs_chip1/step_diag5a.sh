#!/bin/bash
# step_diag5a.sh -- diagnosis after step 5a (read-only, design unchanged): reads the RCX spef written by 5a (no re-extraction),
#   1) chip die / core size;  2) where the 1114 max_slew violations are (grouped by location / type, worst 20);
#   3) the 22 hold-violating endpoints one by one: startpoint, endpoint, hold slack, setup slack of the same endpoint (SS / FF) -- decides whether inserting delay can fix them.
#   Usage: sbatch ... --wrap "OUT=\$SCR/chip4 bash .../chip1/step_diag5a.sh";  output $G/diag5a.txt
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
G=${OUT:-$SCR/chip4}; NC=${SLURM_CPUS_PER_TASK:-8}
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
echo "== 5a diagnosis  $(date)  node $(hostname)"
for f in 5_2_route_rcx.spef open_nohr.tcl; do [ -s $G/$f ] || { echo "missing $G/$f (run step_rcx.sh first) <<<"; exit 1; }; done
grep -q "grt::have_routes" $G/open_nohr.tcl && { echo "open_nohr.tcl still contains have_routes <<<"; exit 1; }

cat > $G/diag5a.tcl << 'TCL'
puts "D5_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
puts "D5_SPEF ok"
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]
set d [$blk getDieArea]; set c [$blk getCoreArea]
puts [format "D5_AREA die %.1f x %.1f um  core %.1f x %.1f um" [expr {([$d xMax]-[$d xMin])/double($u)}] [expr {([$d yMax]-[$d yMin])/double($u)}] [expr {([$c xMax]-[$c xMin])/double($u)}] [expr {([$c yMax]-[$c yMin])/double($u)}]]
# full table of max_slew violations written to a file (grouped later in python); same method as gd_rep in gdiag.tcl (sta::redirect_file_*)
if {[catch {sta::redirect_file_begin /gds/diag5a_slew.txt; report_check_types -max_slew -violators; sta::redirect_file_end} e]} {
  catch {sta::redirect_file_end}; puts "D5_SLEW_ERR $e"
} else { puts "D5_SLEW_FILE /gds/diag5a_slew.txt" }
TCL
cat >> $G/diag5a.tcl << 'TCL'
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc wsl {dly c to} {
  set w none
  foreach q [find_timing_paths -path_delay $dly -corner $c -to $to -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $q slack]] }
  return $w
}
# Note: path objects returned by find_timing_paths are freed at the next find_timing_paths (v1 hit Signal 11 here).
# So first copy the start/end (pin objects, not freed) and slack of every hold violation into plain lists, then query setup one by one.
set H {}
foreach c {wc bc} {
  foreach p [find_timing_paths -path_delay min -corner $c -group_path_count 1000 -endpoint_path_count 1 -slack_max 0.0] {
    lappend H [list $c [get_property $p startpoint] [get_property $p endpoint] [format %.1f [get_property $p slack]]]
  }
}
puts "D5_NHOLD [llength $H]"
foreach h $H {
  lassign $h c sp ep hs
  puts "D5_HOLD $c [pn $sp] [pn $ep] hold $hs setup_wc [wsl max wc $ep] setup_bc [wsl max bc $ep] hold_wc [wsl min wc $ep] hold_bc [wsl min bc $ep]"
}
puts "D5_DONE [clock seconds]"
TCL

echo "   start $(date +%H:%M)"
apptainer exec --cleanenv -B $G:/gds -B $G/open_nohr.tcl:/OpenROAD-flow-scripts/flow/scripts/open.tcl --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/diag5a.tcl; exit' | $MK GUI_TIMING=1 open_5_2_route.odb" > $G/diag5a.txt 2>&1
echo "   end $(date +%H:%M)"
grep -a "Peak memory" $G/diag5a.txt | tail -1 | sed 's/^/   /'
grep -aq "^D5_DONE" $G/diag5a.txt || { echo "!! not finished, last 30 lines:"; tail -30 $G/diag5a.txt | sed 's/^/      /'; exit 1; }

python3 - $G/diag5a.txt $G/diag5a_slew.txt << 'PY'
import re, sys, collections
t = open(sys.argv[1], errors="replace").read()
m = re.search(r"^D5_AREA .*$", t, re.M); print("== area"); print("   " + (m.group(0)[8:] if m else "not measured"))
e = re.search(r"^D5_SLEW_ERR .*$", t, re.M)
print("== max_slew violations")
rows = []
try:
    for ln in open(sys.argv[2], errors="replace"):
        m = re.match(r"^\s*(\S+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\b", ln)
        if m and float(m.group(4)) < 0: rows.append((m.group(1), float(m.group(2)), float(m.group(3)), float(m.group(4))))
except FileNotFoundError:
    print("   no table " + (e.group(0) if e else ""))
if rows:
    print(f"   {len(rows)} pins in total (limit / actual / slack, ps)")
    def grp(n):
        if "/" not in n: return "top-level port"
        h = n.split("/")[0]
        return re.sub(r"\[\d+\]", "[*]", h)
    g = collections.defaultdict(list)
    for r in rows: g[grp(r[0])].append(r)
    print("   grouped by instance (at most 15 groups): group  count  worst slack  limit")
    for k, v in sorted(g.items(), key=lambda kv: -len(kv[1]))[:15]:
        print(f"      {k:40s} {len(v):5d}  {min(x[3] for x in v):8.1f}  {v[0][1]:.1f}")
    lims = collections.Counter(r[1] for r in rows); print("   limit distribution:", dict(lims.most_common(5)))
    sl = sorted(r[3] for r in rows); print(f"   slack: worst {sl[0]:.1f}, median {sl[len(sl)//2]:.1f}, better than -20: {sum(1 for x in sl if x > -20)}")
    print("   worst 20:")
    for r in sorted(rows, key=lambda r: r[3])[:20]:
        print(f"      {r[0]:60s} limit {r[1]:7.1f}  actual {r[2]:7.1f}  slack {r[3]:7.1f}")
print("== hold-violating endpoints (one by one)")
h = re.findall(r"^D5_HOLD (\w+) (\S+) (\S+) hold (\S+) setup_wc (\S+) setup_bc (\S+) hold_wc (\S+) hold_bc (\S+)$", t, re.M)
seen = set()
for c, sp, ep, hs, sw, sb, hw, hb in h:
    if ep in seen: continue
    seen.add(ep)
    print(f"   {ep:45s} start {sp:40s} hold SS {hw:>7s} FF {hb:>7s} | setup SS {sw:>7s} FF {sb:>7s}")
print(f"   {len(seen)} endpoints in total")
PY
echo "== diagnosis done (read-only).  $(date)"
