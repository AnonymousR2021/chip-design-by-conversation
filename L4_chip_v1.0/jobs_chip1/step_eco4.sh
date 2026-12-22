#!/bin/bash
# step_eco4.sh -- 5b fourth ECO round (one bigmem job), staying at 700 MHz (period 1429). Third-round result: SS setup 2 (-8.6 / -1.1), FF hold 1 (-10.2).
# Lessons from the third round (chk4 37576371):
#   - FF hold -10.2 (s1_bc[143] -> K[3].u_r/q[226]): last round upsized a shared inverter _2196_ INVx1 -> INVx4 whose other branch is a hold-tight endpoint -> it got faster
#   - SS setup -1.1 (K[3].u_r/q[189]): last round inserted 9 HB4, assumed 90 ps each, measured wc ~107 ps each -> setup slack eaten up
#   - SS setup -8.6 (K[3].u_cr/q[183] -> o_rdata[181]): readback path with weak cells + long wire, not in the < 120 range last round, dropped after rerouting
# This round:
#   A) selection (5_2_route.odb + RCX, read-only):
#      0. measure the real HB4 delay (wc max / wc min / bc min on the eco3_ HB4 inserted in round three); stop if it cannot be measured
#      1. hold: endpoints with SS < HTSS (40) or FF < HTFF (80) -> H lines
#      2. setup: endpoints with SS setup < SUT (150), plus all o_rdata endpoints < SUTO (250):
#         ordinary cells on the path -> U lines (with "worst hold through this cell", both bc and wc measured: upsizing speeds up all its branches)
#         HB4 on the path -> X lines (HB4 replaced by BUFx2 to save setup, provided this endpoint's hold is still enough)
#   B0) baseline (read-only): the current 4_cts.odb, placement-estimated parasitics, measure all endpoints with setup < 400 / hold < 300
#   B1) changes on 4_cts.odb: hold insertion first (as in round three) -> cell swaps (one step stronger only; not swapped if the worst hold through the cell bc < HOLDG / wc < HOLDGS)
#       -> HB4 to BUFx2 -> detailed_placement -> write 4_cts_eco4.odb -> check_placement -> placement-estimated parasitics, measure again
#   B2) compare B0 / B1 (new): if any endpoint got worse from this change (unintended), stop and do not route (CHKOVR=1 lets it through)
#   C) swap 4_cts.odb -> step_chip RESUME=grt DRY=6 -> step_rcx; the whole job carries memory / process monitoring (every 20 seconds, eco4_mon_<job id>.txt)
# Backup: the current 4_cts.odb is saved as keep_pre_eco/4_cts_eco4src.odb (reruns start from it); the current 5_2 / spef / rcx5a are moved to keep_eco3_route/
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
J=${JOBS:-$NPU/jobs/chip1}; G=${OUT:-$SCR/chip4}; NC=${SLURM_CPUS_PER_TASK:-8}
HTSS=${HTSS:-40}; HTFF=${HTFF:-80}; NMAX=${NMAX:-10}; SUMARGIN=${SUMARGIN:-150}; B4SS=${B4SS:-55}
SUT=${SUT:-150}; SUTO=${SUTO:-250}; HOLDG=${HOLDG:-100}; HOLDGS=${HOLDGS:-60}; BUFSS=${BUFSS:-75}
CHKOVR=${CHKOVR:-0}; GATE5IS=${GATE5IS:--900}
S=$G/orfs/results/asap7/npu_chip/base; K=$G/keep_pre_eco; R1=$G/keep_eco3_route
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
VARS='GPL_ROUTABILITY_DRIVEN=0 SKIP_ANTENNA_REPAIR=1 SKIP_INCREMENTAL_REPAIR=1 SETUP_SLACK_MARGIN=-650'
echo "== 5b fourth ECO round (700 MHz)  $(date)  node $(hostname)  CPU $NC"
echo "   hold target SS $HTSS / FF $HTFF; setup endpoints < $SUT (o_rdata < $SUTO); cell-swap guard: hold through the cell bc >= $HOLDG, wc >= $HOLDGS"
[ -s $K/4_cts.odb ] || { echo "no original in keep_pre_eco <<<"; exit 1; }
for f in $J/step_chip.sh $J/step_rcx.sh $G/open_nohr.tcl; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done

# ---- monitor (every 20 seconds: node memory, this job's cgroup, this user's largest processes) ----
MON=$G/eco4_mon_${SLURM_JOB_ID:-x}.txt
CG=$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup 2>/dev/null); d=/sys/fs/cgroup${CG%/}; JCG=""
for i in 1 2 3 4 5 6 7 8; do case "$d" in *job_*) [ -f $d/memory.max ] && JCG=$d ;; esac; [ "${#d}" -le 15 ] && break; d=$(dirname $d); done
echo "# start $(date)  node $(hostname)  cgroup ${JCG:-not found}  memory.max $(cat $JCG/memory.max 2>/dev/null)" > $MON
mon() { while true; do {
  echo "@ $(date +%H:%M:%S)  node free(GB): $(free -g | awk '/^Mem/{print "total "$2" used "$3" free "$4" avail "$7}')"
  [ -n "$JCG" ] && echo "  cgroup cur $(( $(cat $JCG/memory.current 2>/dev/null || echo 0) / 1073741824 )) GB  events: $(tr '\n' ' ' < $JCG/memory.events 2>/dev/null)"
  ps -u $(id -u) -o pid,rss,etime,comm --sort=-rss 2>/dev/null | sed -n 2,4p | awk '{printf "  %s %.1fGB %s %s\n",$1,$2/1048576,$3,$4}'
  } >> $MON 2>&1; sleep 20; done; }
mon & MP=$!
trap 'echo "!! script received a signal $(date +%H:%M:%S)" | tee -a $MON; kill $MP 2>/dev/null' TERM INT HUP USR1 USR2
trap 'echo "# end $(date +%H:%M:%S) rc=$?" >> $MON; kill $MP 2>/dev/null' EXIT

# starting point: the first time, the current 4_cts.odb (third-round version) is saved as 4_cts_eco4src.odb; on reruns it is put back first
if [ -s $K/4_cts_eco4src.odb ]; then cp -p $K/4_cts_eco4src.odb $S/4_cts.odb; echo "   starting point $K/4_cts_eco4src.odb (saved last time, put back as 4_cts.odb)"
else cp -p $S/4_cts.odb $K/4_cts_eco4src.odb; echo "   current 4_cts.odb saved as $K/4_cts_eco4src.odb"; fi

# ---------------- A) selection ----------------
if [ -s $G/eco4_sel.txt ] && grep -aq "^S4_DONE" $G/eco4sel.out 2>/dev/null && { [ ! -s $S/5_2_route.odb ] || [ $G/eco4_sel.txt -nt $S/5_2_route.odb ]; }; then
  echo "== A) selection: eco4_sel.txt already exists (selected last time), using it directly"
else
  echo "== A) selection (5_2_route.odb + RCX)  $(date +%H:%M)"
  for f in $S/5_2_route.odb $G/5_2_route_rcx.spef; do [ -s $f ] || { echo "   missing $f <<<"; exit 1; }; done
  [ $G/5_2_route_rcx.spef -nt $S/5_2_route.odb ] || { echo "   spef is older than 5_2_route.odb (not the RCX of this routing) <<<"; exit 1; }
  cat > $G/eco4sel.tcl << TCL
set HTSS $HTSS; set HTFF $HTFF; set SUT $SUT; set SUTO $SUTO
TCL
  cat >> $G/eco4sel.tcl << 'TCL'
puts "S4_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc wsl {dly c to} { set w 99999; foreach q [find_timing_paths -path_delay $dly -corner $c -to $to -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $q slack]] }; return $w }
proc wth {dly c th} { set w 99999; foreach q [find_timing_paths -path_delay $dly -corner $c -through $th -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $q slack]] }; return $w }
proc drv {pin} { set net [get_nets -quiet -of_objects $pin]; if {$net eq ""} { return "" }; foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { return [get_cells -of_objects $q] } }; return "" }
proc rtxt {dly c args} { set t ""; if {[catch {sta::redirect_string_begin; report_checks -path_delay $dly -corner $c {*}$args -fields {fanout} -digits 1; set t [sta::redirect_string_end]}]} { catch {sta::redirect_string_end} }; return $t }
set out [open /gds/eco4_sel.txt w]
# 0) measured HB4 delay: the eco3_ HB4 inserted in round 3 (first 6); measure the delay of each HB4 stage on the paths through them
set hbs {}
foreach i [[ord::get_db_block] getInsts] {
  if {[[$i getMaster] getName] eq "HB4xp67_ASAP7_75t_R" && [string match *eco3_* [$i getName]]} { lappend hbs [string map {\\ ""} [$i getName]]; if {[llength $hbs] >= 6} break }
}
puts "S4_HBN [llength $hbs]"
foreach {dly c tag} {max wc HBSS min wc HBSSMIN min bc HBFF} {
  set sum 0.0; set n 0
  foreach h $hbs {
    set p [lindex [get_pins -quiet $h/Y] 0]; if {$p eq ""} continue
    foreach ln [split [rtxt $dly $c -through $p] "\n"] { if {[regexp {^\s+\d+\s+([-\d.]+)\s+[-\d.]+\s+[\^v]\s+\S+\s+\(HB4xp67} $ln -> dl]} { set sum [expr {$sum + $dl}]; incr n } }
  }
  if {$n > 0} { puts $out "M|$tag|[format %.1f [expr {$sum / $n}]]|$n"; puts "S4_HBD $tag [format %.1f [expr {$sum / $n}]] ps ($n stages)" } else { puts "S4_HBD $tag not measured" }
}
# 1) hold: collect endpoint names only first (path objects are freed at the next find_timing_paths)
set EP {}
foreach {c th} [list wc $HTSS bc $HTFF] {
  foreach p [find_timing_paths -path_delay min -corner $c -group_path_count 100000 -endpoint_path_count 1 -slack_max $th] {
    set e [pn [get_property $p endpoint]]; if {[lsearch -exact $EP $e] < 0} { lappend EP $e }
  }
}
set nh 0
foreach e $EP {
  set p [lindex [get_pins -quiet $e] 0]; if {$p eq ""} { puts "S4_SKIP hold is not a pin: $e"; continue }
  set d [drv $p]; set dn [expr {$d eq "" ? "-" : [pn $d]}]; set dr [expr {$d eq "" ? "-" : [get_property $d ref_name]}]
  puts $out "H|$e|[wsl min wc $p]|[wsl min bc $p]|[wsl max wc $p]|$dn|$dr"; incr nh
}
puts "S4_HOLD $nh"
# 2) setup: endpoints < SUT, plus o_rdata endpoints < SUTO
set SE {}
foreach p [find_timing_paths -path_delay max -corner wc -group_path_count 100000 -endpoint_path_count 1 -slack_max $SUT] { lappend SE [pn [get_property $p endpoint]] }
foreach p [find_timing_paths -path_delay max -corner wc -group_path_count 100000 -endpoint_path_count 1 -slack_max $SUTO] { set e [pn [get_property $p endpoint]]; if {[string match o_rdata* $e] && [lsearch -exact $SE $e] < 0} { lappend SE $e } }
array set TH {}; set nu 0; set nx 0
foreach e $SE {
  set p [lindex [get_pins -quiet $e] 0]; if {$p eq ""} continue
  set su [wsl max wc $p]; set hb [wsl min bc $p]
  foreach ln [split [rtxt max wc -to $p] "\n"] {
    if {![regexp {^\s+\d+\s+[-\d.]+\s+[-\d.]+\s+[\^v]\s+(\S+)/(\S+)\s+\((\S+)\)} $ln -> inst pin ref]} continue
    if {$ref eq "HB4xp67_ASAP7_75t_R"} { puts $out "X|$inst|$e|$su|$hb"; incr nx; continue }
    if {![info exists TH($inst)]} {
      set op [lindex [get_pins -quiet $inst/$pin] 0]
      if {$op eq ""} { set TH($inst) "99999|99999" } else { set TH($inst) "[wth min bc $op]|[wth min wc $op]" }
    }
    puts $out "U|$inst|$ref|$e|$su|$TH($inst)"; incr nu
  }
}
close $out
puts "S4_SETUP endpoints [llength $SE] cell lines $nu HB4 lines $nx"
puts "S4_DONE [clock seconds]"
TCL
  apptainer exec --cleanenv -B $G:/gds -B $G/open_nohr.tcl:/OpenROAD-flow-scripts/flow/scripts/open.tcl --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/eco4sel.tcl; exit' | $MK GUI_TIMING=1 open_5_2_route.odb" > $G/eco4sel.out 2>&1
  grep -aE "^S4_" $G/eco4sel.out | grep -v S4_START | head -12 | sed 's/^S4_/   /'
  grep -aq "^S4_DONE" $G/eco4sel.out && [ -s $G/eco4_sel.txt ] || { echo "   selection not finished, last 20 lines: <<<"; tail -20 $G/eco4sel.out | sed 's/^/      /'; exit 1; }
fi
# measured HB4 delay (required; the third round went wrong using the guessed 90 ps)
HBSS=$(awk -F'|' '$1=="M" && $2=="HBSS"{print $3}' $G/eco4_sel.txt); HBSSMIN=$(awk -F'|' '$1=="M" && $2=="HBSSMIN"{print $3}' $G/eco4_sel.txt); HBFF=$(awk -F'|' '$1=="M" && $2=="HBFF"{print $3}' $G/eco4_sel.txt)
[ -n "$HBSS" ] && [ -n "$HBSSMIN" ] && [ -n "$HBFF" ] || { echo "   HB4 delay not measured (HBSS='$HBSS' HBSSMIN='$HBSSMIN' HBFF='$HBFF'), will not insert based on guesses <<<"; exit 1; }
python3 - "$HBSS $HBSSMIN $HBFF" << 'PY' || { echo "   HB4 delay implausible <<<"; exit 1; }
import sys
a, b, c = map(float, sys.argv[1].split())
ok = 20 <= a <= 300 and 10 <= b <= 300 and 3 <= c <= 200
print(f"   HB4 measured: wc setup {a:.1f} ps, wc hold {b:.1f} ps, bc hold {c:.1f} ps  ({'plausible' if ok else 'implausible'})"); sys.exit(0 if ok else 1)
PY
python3 - $G/eco4_sel.txt $HTSS $HTFF $HOLDG $HOLDGS << 'PY'
import sys, collections
L = [l.rstrip("\n").split("|") for l in open(sys.argv[1])]
H = [l for l in L if l[0] == "H"]; U = [l for l in L if l[0] == "U"]; X = [l for l in L if l[0] == "X"]
ht, hf, hg, hgs = map(float, sys.argv[2:6])
if H: print(f"   hold endpoints {len(H)} (SS < {ht:.0f}: {sum(1 for h in H if float(h[2]) < ht)}, FF < {hf:.0f}: {sum(1 for h in H if float(h[3]) < hf)}); worst SS {min(float(h[2]) for h in H):.1f}, FF {min(float(h[3]) for h in H):.1f}; min setup {min(float(h[4]) for h in H):.1f}")
else: print("   hold endpoints 0")
ep = {u[3]: float(u[4]) for u in U + [[x[0], x[1], "", x[2], x[3]] for x in X]}
print(f"   setup endpoints {len(ep)} (o_rdata {sum(1 for e in ep if e.startswith('o_rdata'))}); worst {min(ep.values(), default=0):.1f}; < 0: {sum(1 for v in ep.values() if v < 0)}")
cells = {u[1]: u for u in U}
bad = [u for u in cells.values() if float(u[5]) < hg or float(u[6]) < hgs]
print(f"   cells on the paths {len(cells)} (unique), of which hold through them too tight (not swapped) {len(bad)}; types:", dict(collections.Counter(u[2] for u in cells.values()).most_common(8)))
print(f"   HB4 on the paths {len(X)}, endpoints involved {len(set(x[2] for x in X))}")
PY

# ---------------- B0) baseline: the current 4_cts.odb, placement-estimated parasitics ----------------
cat > $G/eco4meas.tcl << 'TCL'
proc meas {f} {
  set fh [open $f w]
  foreach {dly c lim} {max wc 400 min bc 300 min wc 300} {
    foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 300000 -endpoint_path_count 1 -slack_max $lim] {
      puts $fh "$dly|$c|[get_full_name [get_property $p endpoint]]|[format %.1f [get_property $p slack]]"
    }
  }
  close $fh
}
proc est {} {
  set done 0
  if {[info exists ::env(SET_RC_TCL)] && [file exists $::env(SET_RC_TCL)]} { source $::env(SET_RC_TCL); set done 1 }
  if {!$done && [info exists ::env(PLATFORM_DIR)] && [file exists $::env(PLATFORM_DIR)/setRC.tcl]} { source $::env(PLATFORM_DIR)/setRC.tcl; set done 1 }
  puts "EST_RC $done"
  estimate_parasitics -placement
}
TCL
if [ -s $G/eco4_base.txt ] && [ $G/eco4_base.txt -nt $K/4_cts_eco4src.odb ] && grep -aq "^B0_DONE" $G/eco4base.out 2>/dev/null; then
  echo "== B0) baseline: eco4_base.txt already exists, using it directly"
else
  echo "== B0) baseline (4_cts.odb third-round version, placement-estimated parasitics, read-only)  $(date +%H:%M)"
  cat > $G/eco4base.tcl << 'TCL'
source /gds/eco4meas.tcl
puts "B0_START [clock seconds]"
if {[catch {est} e]} { puts "B0_ERR parasitic estimation: $e"; exit 1 }
if {[catch {meas /gds/eco4_base.txt} e]} { puts "B0_ERR measure: $e"; exit 1 }
puts "B0_DONE [clock seconds]"
TCL
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/eco4base.tcl; exit' | $MK open_cts" > $G/eco4base.out 2>&1
  grep -aq "^B0_DONE" $G/eco4base.out && [ -s $G/eco4_base.txt ] || { echo "   baseline not fully measured, last 20 lines: <<<"; tail -20 $G/eco4base.out | sed 's/^/      /'; exit 1; }
  echo "   baseline endpoint lines $(wc -l < $G/eco4_base.txt)  ($(grep -a 'Peak memory' $G/eco4base.out | tail -1))"
fi

# ---------------- B1) changes on 4_cts ----------------
if [ -s $S/4_cts_eco4.odb ] && [ $S/4_cts_eco4.odb -nt $G/eco4_sel.txt ] && grep -aq "^B2_DONE" $G/eco4apply.out 2>/dev/null; then
  echo "== B1) 4_cts_eco4.odb already exists (modified last time), using it directly"
else
  echo "== B1) insert / swap on 4_cts + legalize + measure again  $(date +%H:%M)"
  cat > $G/eco4apply.tcl << TCL
set HTSS $HTSS; set HTFF $HTFF; set HBSS $HBSS; set HBSSMIN $HBSSMIN; set HBFF $HBFF; set NMAX $NMAX; set SUMARGIN $SUMARGIN; set B4SS $B4SS
set SUT $SUT; set HOLDG $HOLDG; set HOLDGS $HOLDGS; set BUFSS $BUFSS
TCL
  cat >> $G/eco4apply.tcl << 'TCL'
source /gds/eco4meas.tcl
puts "B2_START [clock seconds]"
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]; set n0 [llength [$blk getInsts]]
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc esc {s} { return [string map [list {[} {\[} {]} {\]}] $s] }
proc odbinst {name} { set b [ord::get_db_block]; foreach c [list $name [esc $name]] { set i [$b findInst $c]; if {$i ne "" && $i ne "NULL"} { return $i } }; return "" }
proc drv {pin} { set net [get_nets -quiet -of_objects $pin]; if {$net eq ""} { return "" }; foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { return [get_cells -of_objects $q] } }; return "" }
proc inpin {cell} { foreach q [get_pins -quiet -of_objects $cell] { if {[get_property $q direction] eq "input"} { return $q } }; return "" }
proc cloc {cell} {
  # center of an ordinary cell (um); macro / not found -> ""   (do not use globals other than u in variable names: u is the db unit)
  global u; set i [odbinst [pn $cell]]; if {$i eq "" || [[$i getMaster] getType] eq "BLOCK"} { return "" }
  set b [$i getBBox]; return [list [expr {([$b xMin] + [$b xMax]) / 2.0 / $u}] [expr {([$b yMin] + [$b yMax]) / 2.0 / $u}]]
}
set MAC {}; foreach i [$blk getInsts] { if {[[$i getMaster] getType] eq "BLOCK"} { set b [$i getBBox]; lappend MAC [list [expr {[$b xMin]/double($u)}] [expr {[$b yMin]/double($u)}] [expr {[$b xMax]/double($u)}] [expr {[$b yMax]/double($u)}]] } }
set da [$blk getDieArea]; set DX [expr {[$da xMax] / double($u)}]; set DY [expr {[$da yMax] / double($u)}]
proc snap {x y} {
  global MAC DX DY
  foreach m $MAC { lassign $m x0 y0 x1 y1; if {$x > $x0 - 2 && $x < $x1 + 2 && $y > $y0 - 2 && $y < $y1 + 2} { if {$y - $y0 < $y1 - $y} { set y [expr {$y0 - 3.0}] } else { set y [expr {$y1 + 3.0}] } } }
  return [list [format %.2f [expr {max(1.0, min($DX - 1.0, $x))}]] [format %.2f [expr {max(1.0, min($DY - 1.0, $y))}]]]
}
set LC(HB) [lindex [get_lib_cells */HB4xp67_ASAP7_75t_R] 0]; set LC(B4) [lindex [get_lib_cells */BUFx4_ASAP7_75t_R] 0]
set ID 0; set NERR 0; array set CNT {}
proc ins {t net loads loc} {
  global LC ID NERR CNT; incr ID
  if {[catch {insert_buffer -buffer_cell $LC($t) -net $net -load_pins $loads -location $loc -buffer_name eco4_$ID} e]} { incr NERR; if {$NERR <= 8} { puts "B2_ERR $t [pn [lindex $loads 0]]: $e" }; return "" }
  # new cells get renamed (hierarchy prefix + number): walk back from the load to find it (same as round 3)
  if {[info exists CNT($t)]} { incr CNT($t) } else { set CNT($t) 1 }
  return [drv [lindex $loads 0]]
}
set fh [open /gds/eco4_sel.txt]; set HL {}; set UL {}; set XL {}
while {[gets $fh ln] >= 0} { set f [split $ln "|"]; switch -- [lindex $f 0] { H { lappend HL $f } U { lappend UL $f } X { lappend XL $f } } }
close $fh
puts "B2_READ hold [llength $HL] swap lines [llength $UL] HB4 lines [llength $XL]  (HB4 wc setup $HBSS / wc hold $HBSSMIN / bc hold $HBFF ps)"
# ---- hold (inserted first: swapping cells first makes insert_buffer report EST-0104): driver -> [n HB4] -> BUFx4 -> endpoint, all next to the driver ----
array set HN {}; set nh 0; set nhskip 0; set hist {}
foreach h $HL {
  lassign $h - ep ss ff su - -
  set p [lindex [get_pins -quiet $ep] 0]; if {$p eq ""} { incr nhskip; puts "B2_HSKIP not found $ep"; continue }
  set d [drv $p]; if {$d eq ""} { incr nhskip; puts "B2_HSKIP no driver $ep"; continue }
  set loc [cloc $d]; if {$loc eq ""} { incr nhskip; puts "B2_HSKIP driver is a macro $ep ([pn $d])"; continue }
  set loc [snap {*}$loc]
  set nss [expr {$ss < $HTSS ? int(ceil(($HTSS - $ss) / double($HBSSMIN))) : 0}]
  set nff [expr {$ff < $HTFF ? int(ceil(($HTFF - $ff) / double($HBFF))) : 0}]
  set n [expr {max(1, $nss, $nff)}]
  # setup limit: from the measured HB4 wc delay + one BUFx4 stage
  set ncap [expr {int(floor(($su - $SUMARGIN - $B4SS) / double($HBSS)))}]
  if {$n > $ncap} { puts "B2_HCAP $ep needs $n, setup $su allows only $ncap"; set n $ncap }
  if {$n > $NMAX} { set n $NMAX }
  if {$n < 1} { incr nhskip; puts "B2_HSKIP not enough setup $ep (su $su)"; continue }
  set b [ins B4 [get_nets -of_objects $p] $p $loc]; if {$b eq ""} continue
  set last $b
  for {set k 0} {$k < $n} {incr k} { set a [inpin $last]; set nb [ins HB [get_nets -of_objects $a] $a $loc]; if {$nb eq ""} break; set last $nb }
  set HN($ep) $n; incr nh; lappend hist $n; puts "B2_HN $ep $n"
}
set h1 0; set h2 0; set h3 0; foreach x $hist { if {$x == 1} { incr h1 } elseif {$x <= 3} { incr h2 } else { incr h3 } }
puts "B2_HOLD fixed $nh endpoints (1 HB: $h1, 2~3: $h2, 4 or more: $h3), skipped $nhskip"
# ---- setup 1: ordinary cells on the path swapped one size stronger; not swapped if the worst hold through this cell (bc / wc) is insufficient ----
array set UP {
  INVxp33_ASAP7_75t_R INVxp67_ASAP7_75t_R INVxp67_ASAP7_75t_R INVx1_ASAP7_75t_R INVx1_ASAP7_75t_R INVx2_ASAP7_75t_R INVx2_ASAP7_75t_R INVx3_ASAP7_75t_R
  BUFx2_ASAP7_75t_R BUFx3_ASAP7_75t_R BUFx3_ASAP7_75t_R BUFx4_ASAP7_75t_R DFFHQNx1_ASAP7_75t_R DFFHQNx2_ASAP7_75t_R
  OR2x2_ASAP7_75t_R OR2x4_ASAP7_75t_R AND2x2_ASAP7_75t_R AND2x4_ASAP7_75t_R AO21x1_ASAP7_75t_R AO21x2_ASAP7_75t_R
  NAND2xp33_ASAP7_75t_R NAND2xp5_ASAP7_75t_R NAND2xp5_ASAP7_75t_R NAND2xp67_ASAP7_75t_R NAND2xp67_ASAP7_75t_R NAND2x1_ASAP7_75t_R NAND2x1_ASAP7_75t_R NAND2x1p5_ASAP7_75t_R
  NOR2xp33_ASAP7_75t_R NOR2xp67_ASAP7_75t_R NOR2xp67_ASAP7_75t_R NOR2x1_ASAP7_75t_R NOR2x1_ASAP7_75t_R NOR2x1p5_ASAP7_75t_R
  XOR2xp5_ASAP7_75t_R XOR2x1_ASAP7_75t_R XNOR2xp5_ASAP7_75t_R XNOR2x1_ASAP7_75t_R}
array set SWAPPED {}; set nsw 0; set nguard 0; set nkeep 0; set nserr 0; array set SWC {}
foreach uline $UL {
  lassign $uline - inst ref ep su hbt hbtw
  if {[info exists SWAPPED($inst)]} continue
  if {![info exists UP($ref)]} { set SWAPPED($inst) 1; incr nkeep; continue }
  if {$hbt < $HOLDG || $hbtw < $HOLDGS} { set SWAPPED($inst) 1; incr nguard; puts "B2_UGUARD $inst $ref hold through it bc $hbt / wc $hbtw"; continue }
  set c [lindex [get_cells -quiet $inst] 0]; if {$c eq ""} { incr nserr; if {$nserr <= 5} { puts "B2_ERR cell not found $inst" }; continue }
  if {[get_property $c ref_name] ne $ref} { set SWAPPED($inst) 1; continue }
  set lc [lindex [get_lib_cells */$UP($ref)] 0]
  if {[catch {replace_cell $c $lc} e]} { incr nserr; if {$nserr <= 5} { puts "B2_ERR replace_cell $inst $ref: $e" }; continue }
  set SWAPPED($inst) 1; incr nsw; set k "$ref->$UP($ref)"; if {[info exists SWC($k)]} { incr SWC($k) } else { set SWC($k) 1 }
}
puts "B2_SWAP swapped $nsw cells (not swapped by the hold guard $nguard, not in the table $nkeep, errors $nserr)"
foreach k [lsort [array names SWC]] { puts "B2_SWAPC $k $SWC($k)" }
incr NERR $nserr
# ---- setup 2: endpoint path has HB4 and setup < SUT: swap k HB4 -> BUFx2 (each saves HBSS - BUFSS), endpoint FF hold must stay above HTFF ----
array set XE {}; foreach x $XL { lassign $x - inst ep su hb; lappend XE($ep) $inst; set XS($ep) [list $su $hb] }
set LCB2 [lindex [get_lib_cells */BUFx2_ASAP7_75t_R] 0]; set nxs 0; set nxe 0
foreach ep [array names XE] {
  lassign $XS($ep) su hb; set hbl [lsort -unique $XE($ep)]
  set save [expr {$HBSS - $BUFSS}]; if {$save < 5} { puts "B2_XSKIP $ep swapping HB4 for BUFx2 saves too little ($save)"; continue }
  set k [expr {int(ceil(($SUT - $su) / double($save)))}]
  set kh [expr {int(floor(($hb - $HTFF) / double($HBFF)))}]
  set k [expr {min($k, $kh, [llength $hbl])}]
  if {$k < 1} { puts "B2_XSKIP $ep (setup $su, FF hold $hb: not enough hold to swap)"; continue }
  set did 0
  foreach inst [lrange $hbl 0 [expr {$k - 1}]] {
    set c [lindex [get_cells -quiet $inst] 0]; if {$c eq "" || [get_property $c ref_name] ne "HB4xp67_ASAP7_75t_R"} continue
    if {[catch {replace_cell $c $LCB2} e]} { incr NERR; puts "B2_ERR HB4->BUFx2 $inst: $e"; continue }
    incr did; incr nxs
  }
  incr nxe; puts "B2_XSW $ep swapped $did HB4 -> BUFx2 (setup $su, FF hold $hb)"
}
puts "B2_XSWAP endpoints $nxe swapped $nxs HB4"
foreach t [lsort [array names CNT]] { puts "B2_CELLS $t $CNT($t)" }
puts "B2_ADDED [expr {[llength [$blk getInsts]] - $n0}] (cells $n0 -> [llength [$blk getInsts]]) errors $NERR"
if {$NERR > 0} { puts "B2_STOP errors present, odb not written"; exit 1 }
set t0 [clock seconds]
if {[catch {detailed_placement} e]} { puts "B2_STOP detailed_placement failed: $e"; exit 1 }
puts "B2_DPL [expr {[clock seconds] - $t0}] s"
write_db /gds/orfs/results/asap7/npu_chip/base/4_cts_eco4.odb
puts "B2_WRITTEN"
if {[catch {check_placement -verbose} e]} { puts "B2_STOP check_placement failed: $e"; exit 1 }
puts "B2_CHKPL ok"
# measure again after the changes (placement-estimated parasitics) and compare with B0; failing to measure does not affect the odb already written
set t0 [clock seconds]
if {[catch {est; meas /gds/eco4_after.txt} e]} { puts "B2_MEASERR $e" } else { puts "B2_MEAS [expr {[clock seconds] - $t0}] s" }
puts "B2_DONE [clock seconds]"
TCL
  rm -f $S/4_cts_eco4.odb $G/eco4_after.txt
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/eco4apply.tcl; exit' | $MK open_cts" > $G/eco4apply.out 2>&1
  grep -aE "^B2_" $G/eco4apply.out | grep -vE "^B2_(START|HSKIP|HN|UGUARD|XSW |HCAP)" | head -30 | sed 's/^B2_/   /'
  for t in HSKIP HCAP UGUARD; do n=$(grep -ac "^B2_$t" $G/eco4apply.out); [ "$n" != 0 ] && { echo "   $t $n, first 4:"; grep -a "^B2_$t" $G/eco4apply.out | head -4 | sed "s/^B2_$t/      /"; }; done
  grep -a "Peak memory" $G/eco4apply.out | tail -1 | sed 's/^/   /'
  if ! grep -aq "^B2_DONE" $G/eco4apply.out || [ ! -s $S/4_cts_eco4.odb ]; then
    echo "!! insertion / legalization not finished, last 25 lines:"; tail -25 $G/eco4apply.out | sed 's/^/      /'; echo "   4_cts.odb not swapped <<<"; exit 1
  fi
fi

# ---------------- B2) comparison: did this change make other endpoints worse ----------------
echo "== B2) pre-routing check: before / after comparison (both with placement-estimated parasitics)  $(date +%H:%M)"
if [ ! -s $G/eco4_after.txt ]; then
  echo "   after-change measurement missing ($(grep -a '^B2_MEASERR' $G/eco4apply.out | head -1))"
  [ "$CHKOVR" = 1 ] || { echo "   no routing without the check (to let it through: resubmit with CHKOVR=1, it will use the already written 4_cts_eco4.odb) <<<"; exit 1; }
  echo "   CHKOVR=1: let through"
else
  python3 - $G/eco4_base.txt $G/eco4_after.txt $G/eco4apply.out $HBSS $B4SS << 'PY'
import sys, re
def load(f):
    d = {}
    for l in open(f):
        p = l.rstrip("\n").split("|")
        if len(p) == 4: d[(p[0], p[1], p[2])] = float(p[3])
    return d
B, A = load(sys.argv[1]), load(sys.argv[2]); hbss, b4 = float(sys.argv[4]), float(sys.argv[5])
HN = {m.group(1): int(m.group(2)) for m in re.finditer(r"^B2_HN (\S+) (\d+)$", open(sys.argv[3], errors="replace").read(), re.M)}
XS = {m.group(1) for m in re.finditer(r"^B2_XSW (\S+) swapped [1-9]", open(sys.argv[3], errors="replace").read(), re.M)}
flag = []; nb = 0
for k, s1 in A.items():
    dly, c, ep = k; s0 = B.get(k)
    if dly == "max":
        if ep in HN:   # delay added on purpose: only flag drops more than 40 beyond plan
            if s0 is not None and s1 < s0 - (HN[ep] * hbss + b4) - 40: flag.append((k, s0, s1, "setup dropped more than planned after adding hold"))
            continue
        if s0 is None:
            if s1 < 150: flag.append((k, None, s1, "was > 400, now < 150"))
        elif s1 < s0 - 25 and s1 < 200: flag.append((k, s0, s1, "setup dropped > 25"))
    else:
        lim = 60 if c == "bc" else 40
        if ep in XS:   # HB4 replaced by BUFx2 on purpose (hold decreases a bit): only flag drops below 30
            if s1 < 30: flag.append((k, s0, s1, "hold < 30 after HB4 -> BUFx2"))
            continue
        if s0 is None:
            if s1 < lim: flag.append((k, None, s1, "was > 300, now < %d" % lim))
        elif s1 < s0 - 10 and s1 < (100 if c == "bc" else 60): flag.append((k, s0, s1, "hold dropped > 10"))
for k, s0 in B.items():
    if k in A: continue
    nb += 1   # not on the list after the change = slack now above the list's cutoff (improved)
def cnt(d, dly, c, th): return sum(1 for k, v in d.items() if k[0] == dly and k[1] == c and v < th)
print(f"   (estimated parasitics) setup wc < 0: before {cnt(B,'max','wc',0)} after {cnt(A,'max','wc',0)};  hold bc < 0: before {cnt(B,'min','bc',0)} after {cnt(A,'min','bc',0)};  hold wc < 0: before {cnt(B,'min','wc',0)} after {cnt(A,'min','wc',0)}")
print(f"   on the list before, slack improved and off the list after: {nb}")
print(f"   endpoints made worse by this change (unintended): {len(flag)}")
for k, s0, s1, why in sorted(flag, key=lambda x: x[2])[:15]:
    print(f"      {k[0]} {k[1]} {k[2]}: {('%.1f' % s0) if s0 is not None else '-'} -> {s1:.1f}  ({why})")
sys.exit(2 if flag else 0)
PY
  rc=$?
  if [ $rc = 2 ]; then
    [ "$CHKOVR" = 1 ] && echo "   CHKOVR=1: some endpoints got worse, but let through" || { echo "   some endpoints got worse, not routing (4_cts_eco4.odb already written; after reviewing the list above, resubmit with CHKOVR=1 to let it through) <<<"; exit 1; }
  elif [ $rc != 0 ]; then echo "   comparison script failed <<<"; exit 1
  else echo "   passed: no endpoint got worse from this change"; fi
fi

# ---------------- C) swap files -> routing -> RCX ----------------
echo "== C) swap files  $(date +%H:%M)"
cp -p $S/4_cts_eco4.odb $S/4_cts.odb && echo "   4_cts.odb = fourth-round ECO version"
[ -s $R1/5_2_route.odb ] && [ -s $S/5_2_route.odb ] && { echo "   $R1 already contains 5_2_route.odb, not overwriting the backup (check which round it is before rerunning) <<<"; exit 1; }
mkdir -p $R1
for f in $S/5_2_route.odb $S/5_2_route.sdc $G/5_2_route_rcx.spef $G/rcx5a.txt; do [ -e $f ] && mv $f $R1/ && echo "   $(basename $f) -> $R1/"; done
echo "== global routing + detailed routing (gate 5 glue->core SS setup limit $GATE5IS)  $(date +%H:%M)"
OUT=$G RESUME=grt DRY=6 CHIP_DIAG=1 GATE5=-300 GATE5IS=$GATE5IS ORFSVARS="$VARS" bash $J/step_chip.sh || { echo "step_chip stopped (see above, monitor: $MON) <<<"; exit 1; }
echo "== RCX  $(date +%H:%M)"
OUT=$G bash $J/step_rcx.sh || { echo "RCX not finished <<<"; exit 1; }
grep -a "^RCX5A_VIOL" $G/rcx5a.txt | sed 's/^/   /'
echo "== 5b fourth round all done.  $(date)"
