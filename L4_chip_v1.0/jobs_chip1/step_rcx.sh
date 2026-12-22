#!/bin/bash
# step_rcx.sh -- step 5a: RCX extraction + timing measurement after detailed routing (measurement only, design unchanged, no odb written)
#   Reads chip4's 5_2_route.odb (gate 6 passed), extracts real parasitics with OpenRCX, then runs the same tchk / gdiag as gate 5,
#   plus: hold / setup violating endpoint counts and TNS, transition / capacitance / fanout violation counts, rough power (no waveforms, default toggle rate), area.
#   Usage: sbatch ... --wrap "OUT=\$SCR/chip4 bash .../chip1/step_rcx.sh"
#   Output: $G/rcx5a.txt (full), $G/5_2_route_rcx.spef (read directly later for hold fixing / signoff, no re-extraction)
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
G=${OUT:-$SCR/chip4}; NC=${SLURM_CPUS_PER_TASK:-8}; NICK=npu_chip
B=$G/orfs/results/asap7/$NICK/base
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
echo "== 5a) RCX extraction + timing measurement  $(date)  node $(hostname)  cores $NC"
[ -s $B/5_2_route.odb ] || { echo "missing $B/5_2_route.odb <<<"; exit 1; }
for f in tchk.tcl gdiag.tcl config.mk; do [ -s $G/$f ] || { echo "missing $G/$f <<<"; exit 1; }; done
echo "   reading 5_2_route.odb (time $(date -r $B/5_2_route.odb +%m-%d_%H:%M), $(du -h $B/5_2_route.odb | cut -f1))"
# the old ORFS detail_route writes only the odb; open needs 5_2_route.sdc, otherwise 5_1_grt.sdc is used (constraints identical; detailed routing does not change constraints)
if [ ! -s $B/5_2_route.sdc ]; then cp -p $B/5_1_grt.sdc $B/5_2_route.sdc && echo "   no 5_2_route.sdc, copied from 5_1_grt.sdc"; fi

cat > $G/rcx5a.tcl << 'TCL'
puts "RCX5A_START [clock seconds]"
proc nviol {dly c} {
  # violating endpoint count / TNS / worst (only the worst path per endpoint)
  set n 0; set tns 0.0; set w none
  foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 200000 -endpoint_path_count 1 -slack_max 0.0] {
    set s [get_property $p slack]; incr n; set tns [expr {$tns + $s}]; if {$w eq "none" || $s < $w} { set w $s }
  }
  return [list $n [format %.1f $tns] $w]
}
if {![info exists ::env(RCX_RULES)] || ![file exists $::env(RCX_RULES)]} { puts "RCX5A_ERR no RCX_RULES"; exit 1 }
proc wsall {dly c} { set w none; foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1] { set w [get_property $p slack] }; return $w }
# worst slack before extraction (the estimated parasitics from open), to confirm RCX is really attached to timing (it should change after extraction)
puts "RCX5A_SANITY before [wsall max wc] [wsall min bc]"
set t0 [clock seconds]
# same as ORFS final_report.tcl: define process corners -> extract -> write spef -> read spef back (extraction by itself does not hand the parasitics to STA)
catch {define_process_corner -ext_model_index 0 X}
extract_parasitics -ext_model_file $::env(RCX_RULES)
puts "RCX5A_EXTRACT [expr {[clock seconds] - $t0}] s rules $::env(RCX_RULES)"
write_spef /gds/5_2_route_rcx.spef
read_spef /gds/5_2_route_rcx.spef
puts "RCX5A_SPEF /gds/5_2_route_rcx.spef ([expr {[file size /gds/5_2_route_rcx.spef] / 1000000}] MB, read back)"
puts "RCX5A_SANITY after [wsall max wc] [wsall min bc]"
source /gds/tchk.tcl
tchk RCXCHK
if {[catch {source /gds/gdiag.tcl; gdiag GDIAG} e]} { puts "GDIAG_ERR top level: $e" }
foreach c {wc bc} {
  lassign [nviol max $c] n t w; puts "RCX5A_VIOL $c setup $n $t $w"
  lassign [nviol min $c] n t w; puts "RCX5A_VIOL $c hold $n $t $w"
}
foreach k {max_slew max_capacitance max_fanout} {
  if {[catch {set v [sta::${k}_violation_count]} e]} { set v "none" }
  puts "RCX5A_DRV $k $v"
}
foreach c {wc bc} {
  puts "RCX5A_PWRC $c"
  if {[catch {report_power -corner $c} e]} { puts "RCX5A_PWR $c not measured: $e" }
}
puts "RCX5A_PWRC end"
catch {report_design_area}
puts "RCX5A_DONE [clock seconds]"
TCL

# open.tcl calls grt::have_routes when design_stage >= 5: after reading the odb it rebuilds the global-route structures (> 340 GB on the chip; 37359397 died there),
# only for global-route parasitic estimation -- which we overwrite with RCX right away, so it is not needed. Same as detail_route.tcl in step 4: taken out with that block removed, mounted back at the original path.
apptainer exec --cleanenv $SIF cat /OpenROAD-flow-scripts/flow/scripts/open.tcl > $G/open_orig.tcl
python3 - $G/open_orig.tcl $G/open_nohr.tcl << 'PY' || { echo "   the have_routes block was not found in open.tcl (ORFS version changed?) <<<"; exit 1; }
import re, sys
s = open(sys.argv[1]).read()
s2, n = re.subn(r"if \{ \[log_cmd grt::have_routes\] \} \{.*?\n\s*\}\n",
                'puts "(npu 5a) skipped the have-routes check and global-route parasitic estimation (RCX used later)"\n', s, count=1, flags=re.S)
if n != 1 or "grt::have_routes" in s2: sys.exit(1)
open(sys.argv[2], "w").write(s2)
print(f"   open.tcl: have_routes removed ({len(s.splitlines())} -> {len(s2.splitlines())} lines)")
PY
echo "   start $(date +%H:%M) (extraction + measurement, estimated 1 ~ 3 hours)"
apptainer exec --cleanenv -B $G:/gds -B $G/open_nohr.tcl:/OpenROAD-flow-scripts/flow/scripts/open.tcl --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/rcx5a.tcl; exit' | $MK GUI_TIMING=1 open_5_2_route.odb" > $G/rcx5a.txt 2>&1
echo "   end $(date +%H:%M)"
grep -aE "RCX5A_(EXTRACT|SPEF|WARN|ERR)|Peak memory|Elapsed time" $G/rcx5a.txt | sed 's/^/   /'
grep -aq "^RCX5A_DONE" $G/rcx5a.txt || { echo "!! measurement not finished, last 30 lines:"; tail -30 $G/rcx5a.txt | sed 's/^/      /'; exit 1; }

echo "== 5a result (RCX parasitics) compared with prediction"
python3 - $G/rcx5a.txt << 'PY'
import re, sys
t = open(sys.argv[1], errors="replace").read()
num = lambda x: None if x in (None, "none", "none") else float(x)
fs = lambda x: "  none" if x is None else f"{x:8.1f}"
grp = {(c, k): (num(a), num(b)) for c, k, a, b in re.findall(r"^RCXCHK (\w+) (\w+) (\S+) (\S+)$", t, re.M)}
name = {"int": "internal (all)", "g2g": "glue <-> glue", "i2c": "glue s2 -> core", "c2o": "core -> glue"}
for k in ("int", "g2g", "i2c", "c2o"):
    ss, sh = grp.get(("wc", k), (None, None)); fs_, fh = grp.get(("bc", k), (None, None))
    print(f"   {name[k]:14s} SS setup {fs(ss)}  SS hold {fs(sh)}  FF setup {fs(fs_)}  FF hold {fs(fh)}")
# predictions (written down after gate 5): i2c SS setup ~ +118 (+-200), i2c hold > 0, c2o FF hold ~ -100, duty-cycle distortion SS ~75 / FF < 10
pred = [("i2c SS setup", grp.get(("wc", "i2c"), (None,))[0], "about +118 (-82 ~ +318)", lambda v: v >= -82),
        ("i2c SS hold", grp.get(("wc", "i2c"), (None, None))[1], "> +550", lambda v: v >= 550),
        ("i2c FF setup", grp.get(("bc", "i2c"), (None,))[0], "> 0", lambda v: v >= 0),
        ("i2c FF hold", grp.get(("bc", "i2c"), (None, None))[1], "> +550", lambda v: v >= 550),
        ("c2o FF hold", grp.get(("bc", "c2o"), (None, None))[1], "about -100 (needs fixing)", lambda v: True)]
print("   -- compared with prediction:")
for n, v, p, ok in pred:
    f = "" if v is None else ("  matches" if ok(v) else "  <<< far from prediction")
    print(f"      {n:12s} measured {fs(v)}   predicted {p}{f}")
for c in ("wc", "bc"):
    m = re.search(rf"^RCXCHK {c} dcd (.*)$", t, re.M)
    if m:
        nums = [float(v.split()[1]) for v in m.group(1).split(";") if len(v.split()) == 2 and v.split()[1] != "none"]
        print(f"   glue duty-cycle distortion {c}: max {max(nums, key=abs) if nums else 'none'}  ({m.group(1)})")
m1 = re.search(r"^RCX5A_SANITY before (\S+) (\S+)$", t, re.M); m2 = re.search(r"^RCX5A_SANITY after (\S+) (\S+)$", t, re.M)
if m1 and m2:
    same = m1.groups() == m2.groups()
    print(f"   -- is RCX attached: worst slack before extraction SS setup {m1.group(1)} / FF hold {m1.group(2)} -> after extraction {m2.group(1)} / {m2.group(2)}" + ("  <<< unchanged, RCX may not be attached; the numbers above cannot be used for signoff" if same else "  (changed, RCX in effect)"))
print("   -- violating endpoint counts (worst path per endpoint): corner type count TNS worst")
for c, k, n, tn, w in re.findall(r"^RCX5A_VIOL (\w+) (\w+) (\S+) (\S+) (\S+)$", t, re.M):
    print(f"      {c} {k:5s} {n:>6s}  TNS {tn:>10s}  worst {w}")
for k, v in re.findall(r"^RCX5A_DRV (\w+) (\S+)$", t, re.M):
    print(f"   {k} violations: {v}")
seg = re.split(r"^RCX5A_PWRC (\w+)$", t, flags=re.M)
for c, body in zip(seg[1::2], seg[2::2]):
    if c == "end": continue
    m = re.search(r"^Total\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)", body, re.M)
    e = re.search(r"^RCX5A_PWR .*$", body, re.M)
    if m: print(f"   power {c} (internal / switching / leakage / total, W): {m.group(1)} / {m.group(2)} / {m.group(3)} / {m.group(4)}  (no waveforms, default toggle rate, rough estimate only)")
    else: print(f"   power {c}: not read" + (f" ({e.group(0)})" if e else ""))
m = re.search(r"^Design area .*$", t, re.M)
if m: print("   " + m.group(0))
w = t.split("RCXCHK_WORST", 1)[-1].split("RCXCHK_END", 1)[0] if "RCXCHK_WORST" in t else ""
for ln in w.splitlines():
    if re.match(r"^(Startpoint|Endpoint|Corner):", ln) or "slack (" in ln: print("      " + ln.strip())
PY
# diagnosis details written to $G/rcx_diag/ (not overwriting gate 5's $G/gdiag_lines.txt / gdiag_rep.txt)
if [ -s $G/gdsum.py ]; then echo "== 5a diagnosis (gdiag)"; mkdir -p $G/rcx_diag; python3 $G/gdsum.py $G/rcx5a.txt $G/rcx_diag || echo "   diagnosis summary failed <<<"; fi
echo "== 5a done (measurement only, design unchanged).  $(date)"
