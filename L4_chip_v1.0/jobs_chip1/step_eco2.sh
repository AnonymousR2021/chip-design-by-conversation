#!/bin/bash
# step_eco2.sh -- 5b second ECO round (one bigmem job):
#   A) selection (on the current 5_2_route.odb + RCX spef, read-only):
#      hold: all endpoints with SS slack < HTSS (40) or FF slack < HTFF (30) (not just the violating ones -- leaving room for variation after rerouting)
#      slew: all pins with slew > SLEWT (300) (limit 320, 20 margin)
#   B) insertion on 4_cts.odb (first round + patch) (walking back via circuit objects only, not relying on new cell names; positions only from ordinary cell coordinates, not macro pin coordinates):
#      hold: driver -> [n HB4] -> BUFx4 -> endpoint; all placed next to the driver cell (HB4 only drives short wires, long wires are driven by BUFx4 -- in the first round HB4 drove long wires directly and slew reached 760)
#            n by deficit: SS about HBSS (90) ps per HB4, FF about HBFF (8) ps; then capped by setup slack
#      slew: driver is an output pin (weak driver, e.g. HB4) -> insert a BUFx4 next to it to drive the whole wire
#            input pins: grouped by net, a BUFx5 every SEG (70) um from the receiver toward the driver; receiver is a macro pin -> insert a BUFx8 next to the driver
#      then detailed_placement -> write to disk -> check_placement
#   C) swap 4_cts.odb -> step_chip RESUME=grt DRY=6 (gate 5 glue->core SS setup limit relaxed to GATE5IS; that is a rough global-route estimate, always pessimistic by ~600 ps) -> step_rcx
#   Backup: the first time, the current 4_cts.odb is saved as keep_pre_eco/4_cts_eco2src.odb and every rerun starts from it; the current 5_2 / spef are moved to keep_eco1_route/
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
J=${JOBS:-$NPU/jobs/chip1}; G=${OUT:-$SCR/chip4}; NC=${SLURM_CPUS_PER_TASK:-8}
HTSS=${HTSS:-40}; HTFF=${HTFF:-30}; HBSS=${HBSS:-90}; HBFF=${HBFF:-8}; NMAX=${NMAX:-6}; SUMARGIN=${SUMARGIN:-150}; SLEWT=${SLEWT:-300}; SEG=${SEG:-70}
GATE5IS=${GATE5IS:--900}
S=$G/orfs/results/asap7/npu_chip/base; K=$G/keep_pre_eco; R1=$G/keep_eco1_route
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
VARS='GPL_ROUTABILITY_DRIVEN=0 SKIP_ANTENNA_REPAIR=1 SKIP_INCREMENTAL_REPAIR=1 SETUP_SLACK_MARGIN=-650'
echo "== 5b second ECO round  $(date)  node $(hostname)  CPU $NC  hold target SS $HTSS / FF $HTFF  slew target $SLEWT  segment length $SEG um"
[ -s $K/4_cts.odb ] && [ -s $K/5_2_route.odb ] || { echo "no originals in keep_pre_eco <<<"; exit 1; }
for f in $J/step_chip.sh $J/step_rcx.sh; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done

# ---------------- A) selection ----------------
if [ -s $G/eco2_sel.txt ] && [ ! -s $S/5_2_route.odb ]; then
  echo "== A) selection: eco2_sel.txt already exists (selected last time, 5_2 already moved away), using it directly"
else
  echo "== A) selection (5_2_route.odb + RCX)  $(date +%H:%M)"
  for f in $S/5_2_route.odb $G/5_2_route_rcx.spef $G/open_nohr.tcl; do [ -s $f ] || { echo "   missing $f <<<"; exit 1; }; done
  [ $G/5_2_route_rcx.spef -nt $S/5_2_route.odb ] || { echo "   spef is older than 5_2_route.odb (not the RCX of this routing) <<<"; exit 1; }
  cat > $G/eco2sel.tcl << TCL
set HTSS $HTSS; set HTFF $HTFF; set SLEWT $SLEWT
TCL
  cat >> $G/eco2sel.tcl << 'TCL'
puts "S2_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc wsl {dly c to} { set w 99999; foreach q [find_timing_paths -path_delay $dly -corner $c -to $to -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $q slack]] }; return $w }
proc drv {pin} { set net [get_nets -quiet -of_objects $pin]; if {$net eq ""} { return "" }; foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { return [get_cells -of_objects $q] } }; return "" }
set out [open /gds/eco2_sel.txt w]
# hold: collect endpoint names only first (path objects are freed at the next find_timing_paths)
set EP {}
foreach {c th} [list wc $HTSS bc $HTFF] {
  foreach p [find_timing_paths -path_delay min -corner $c -group_path_count 100000 -endpoint_path_count 1 -slack_max $th] {
    set e [pn [get_property $p endpoint]]; if {[lsearch -exact $EP $e] < 0} { lappend EP $e }
  }
}
set nh 0
foreach e $EP {
  set p [lindex [get_pins -quiet $e] 0]; if {$p eq ""} { puts "S2_SKIP hold is not a pin: $e"; continue }
  set d [drv $p]; set dn [expr {$d eq "" ? "-" : [pn $d]}]; set dr [expr {$d eq "" ? "-" : [get_property $d ref_name]}]
  puts $out "H|$e|[wsl min wc $p]|[wsl min bc $p]|[wsl max wc $p]|$dn|$dr"; incr nh
}
puts "S2_HOLD $nh"
# slew: limit tightened to SLEWT, violation table written to a file
set_max_transition $SLEWT [current_design]
if {[catch {sta::redirect_file_begin /gds/eco2_slew.txt; report_check_types -max_slew -violators; sta::redirect_file_end} e]} { catch {sta::redirect_file_end}; puts "S2_ERR slew table: $e" }
set fh [open /gds/eco2_slew.txt]; set ns 0
while {[gets $fh ln] >= 0} {
  if {![regexp {^\s*(\S+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)} $ln -> pnm lim sl sk]} continue
  if {$sk >= 0} continue
  set p [lindex [get_pins -quiet $pnm] 0]; if {$p eq ""} { puts "S2_SKIP slew not found: $pnm"; continue }
  set net [get_nets -quiet -of_objects $p]; set d [drv $p]
  puts $out "S|$pnm|$sl|[get_property $p direction]|[expr {$net eq "" ? "-" : [pn $net]}]|[expr {$d eq "" ? "-" : [pn $d]}]|[expr {$d eq "" ? "-" : [get_property $d ref_name]}]"; incr ns
}
close $fh; close $out
puts "S2_SLEW $ns"
puts "S2_DONE [clock seconds]"
TCL
  apptainer exec --cleanenv -B $G:/gds -B $G/open_nohr.tcl:/OpenROAD-flow-scripts/flow/scripts/open.tcl --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/eco2sel.tcl; exit' | $MK GUI_TIMING=1 open_5_2_route.odb" > $G/eco2sel.out 2>&1
  grep -aE "^S2_" $G/eco2sel.out | grep -v S2_START | head -12 | sed 's/^S2_/   /'
  grep -aq "^S2_DONE" $G/eco2sel.out && [ -s $G/eco2_sel.txt ] || { echo "   selection not finished, last 20 lines: <<<"; tail -20 $G/eco2sel.out | sed 's/^/      /'; exit 1; }
fi
python3 - $G/eco2_sel.txt $HTSS $HTFF << 'PY'
import sys, collections
H = [l.rstrip("\n").split("|") for l in open(sys.argv[1]) if l.startswith("H|")]
S = [l.rstrip("\n").split("|") for l in open(sys.argv[1]) if l.startswith("S|")]
ht, hf = float(sys.argv[2]), float(sys.argv[3])
print(f"   hold endpoints {len(H)} (SS < {ht:.0f}: {sum(1 for h in H if float(h[2]) < ht)}, FF < {hf:.0f}: {sum(1 for h in H if float(h[3]) < hf)}); worst SS {min(float(h[2]) for h in H):.1f}, FF {min(float(h[3]) for h in H):.1f}; min setup {min(float(h[4]) for h in H):.1f}" if H else "   hold endpoints 0")
k = collections.Counter(h[1].split("/")[0].split(".")[0] if "/" in h[1] else "top" for h in H); print("   hold by core:", dict(k.most_common(9)))
print(f"   slew pins {len(S)} (output pins {sum(1 for s in S if s[3] == 'output')}); top 8 driver types:", dict(collections.Counter(s[6] for s in S).most_common(8)))
PY

# ---------------- B) insert on 4_cts ----------------
echo "== B) insert on 4_cts + legalize  $(date +%H:%M)"
if [ -s $K/4_cts_eco2src.odb ]; then echo "   starting point $K/4_cts_eco2src.odb (saved last time)"; cp -p $K/4_cts_eco2src.odb $S/4_cts.odb
else cp -p $S/4_cts.odb $K/4_cts_eco2src.odb; echo "   current 4_cts.odb saved as $K/4_cts_eco2src.odb"; fi
cat > $G/eco2apply.tcl << TCL
set HTSS $HTSS; set HTFF $HTFF; set HBSS $HBSS; set HBFF $HBFF; set NMAX $NMAX; set SUMARGIN $SUMARGIN; set SEG $SEG
TCL
cat >> $G/eco2apply.tcl << 'TCL'
puts "B2_START [clock seconds]"
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]; set n0 [llength [$blk getInsts]]
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc esc {s} { return [string map [list {[} {\[} {]} {\]}] $s] }
proc odbinst {name} { set b [ord::get_db_block]; foreach c [list $name [esc $name]] { set i [$b findInst $c]; if {$i ne "" && $i ne "NULL"} { return $i } }; return "" }
proc drv {pin} { set net [get_nets -quiet -of_objects $pin]; if {$net eq ""} { return "" }; foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { return [get_cells -of_objects $q] } }; return "" }
proc inpin {cell} { foreach q [get_pins -quiet -of_objects $cell] { if {[get_property $q direction] eq "input"} { return $q } }; return "" }
proc ref {cell} { return [get_property $cell ref_name] }
proc ismacro {cell} { set i [odbinst [pn $cell]]; if {$i eq ""} { return 0 }; return [expr {[[$i getMaster] getType] eq "BLOCK"}] }
proc cloc {cell} {
  # center of an ordinary cell (um); macro / not found -> ""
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
set LC(B5) [lindex [get_lib_cells */BUFx5_ASAP7_75t_R] 0]; set LC(B8) [lindex [get_lib_cells */BUFx8_ASAP7_75t_R] 0]
set ID 0; set NERR 0; array set CNT {}
proc ins {t net loads loc} {
  global LC ID NERR CNT
  incr ID
  if {[catch {insert_buffer -buffer_cell $LC($t) -net $net -load_pins $loads -location $loc -buffer_name eco2_$ID} e]} { incr NERR; if {$NERR <= 8} { puts "B2_ERR $t [pn [lindex $loads 0]]: $e" }; return "" }
  if {[info exists CNT($t)]} { incr CNT($t) } else { set CNT($t) 1 }
  return [drv [lindex $loads 0]]
}
set fh [open /gds/eco2_sel.txt]; set HL {}; set SL {}
while {[gets $fh ln] >= 0} { set f [split $ln "|"]; if {[lindex $f 0] eq "H"} { lappend HL $f } elseif {[lindex $f 0] eq "S"} { lappend SL $f } }
close $fh
puts "B2_READ hold [llength $HL] slew [llength $SL]"
# ---- hold: driver -> [n HB4] -> BUFx4 -> endpoint, all next to the driver ----
array set DONE {}; set nh 0; set nhskip 0; set hist {}
foreach h $HL {
  lassign $h - ep ss ff su - -
  set p [lindex [get_pins -quiet $ep] 0]; if {$p eq ""} { incr nhskip; puts "B2_HSKIP not found $ep"; continue }
  set d [drv $p]; if {$d eq ""} { incr nhskip; puts "B2_HSKIP no driver $ep"; continue }
  set loc [cloc $d]; if {$loc eq ""} { incr nhskip; puts "B2_HSKIP driver is a macro $ep ([pn $d])"; continue }
  set loc [snap {*}$loc]
  set nss [expr {$ss < $HTSS ? int(ceil(($HTSS - $ss) / double($HBSS))) : 0}]
  set nff [expr {$ff < $HTFF ? int(ceil(($HTFF - $ff) / double($HBFF))) : 0}]
  set n [expr {max(1, $nss, $nff)}]
  set ncap [expr {int(floor(($su - $SUMARGIN) / double($HBSS + 15)))}]
  if {$n > $ncap} { puts "B2_HCAP $ep needs $n, setup $su allows only $ncap"; set n $ncap }
  if {$n > $NMAX} { set n $NMAX }
  if {$n < 1} { incr nhskip; continue }
  set b [ins B4 [get_nets -of_objects $p] $p $loc]; if {$b eq ""} continue
  set last $b
  for {set k 0} {$k < $n} {incr k} { set a [inpin $last]; set nb [ins HB [get_nets -of_objects $a] $a $loc]; if {$nb eq ""} break; set last $nb }
  set DONE($ep) 1; incr nh; lappend hist $n
}
set h1 0; set h2 0; set h3 0; foreach x $hist { if {$x == 1} { incr h1 } elseif {$x <= 3} { incr h2 } else { incr h3 } }
puts "B2_HOLD fixed $nh endpoints (1 HB: $h1, 2~3: $h2, 4 or more: $h3), skipped $nhskip"
# ---- slew ----
set nsb 0; set nsskip 0; array set NETS {}
# first pass: output pins (weak drivers) -> after handling, mark their receivers so the second pass does not fix them again
foreach s $SL {
  lassign $s - pnm sl dir netn dn dr
  if {$dir ne "output"} continue
  set p [lindex [get_pins -quiet $pnm] 0]; if {$p eq ""} { incr nsskip; continue }
  if {1} {
    # weak driver (output-pin slew over the limit): insert a BUFx4 next to it to drive all receivers on this net (not yet replaced by hold)
    set c [get_cells -of_objects $p]; set loc [cloc $c]; if {$loc eq ""} { incr nsskip; continue }
    set net [get_nets -of_objects $p]; set loads {}
    foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "input" && ![info exists DONE([pn $q])]} { lappend loads $q } }
    if {[llength $loads] == 0} continue
    if {[ins B4 $net $loads [snap {*}$loc]] ne ""} { incr nsb; foreach q $loads { set DONE([pn $q]) 1 } }
  }
}
# second pass: input pins, grouped by net
foreach s $SL {
  lassign $s - pnm sl dir netn dn dr
  if {$dir eq "output" || [info exists DONE($pnm)]} continue
  set p [lindex [get_pins -quiet $pnm] 0]; if {$p eq ""} { incr nsskip; continue }
  set net [get_nets -of_objects $p]; lappend NETS([pn $net]) $p
}
set nnet 0; set hseg {}
foreach nn [array names NETS] {
  set loads $NETS($nn); set p0 [lindex $loads 0]; set d [drv $p0]; if {$d eq ""} { incr nsskip; continue }
  set dl [cloc $d]; if {$dl eq ""} { incr nsskip; continue }
  # receiver coordinates (macro pins have no coordinates -> insert a BUFx8 next to the driver)
  set sx 0.0; set sy 0.0; set nm 0; set mac 0
  foreach q $loads { set c [get_cells -of_objects $q]; set l [cloc $c]; if {$l eq ""} { set mac 1; break }; set sx [expr {$sx + [lindex $l 0]}]; set sy [expr {$sy + [lindex $l 1]}]; incr nm }
  incr nnet
  if {$mac} { if {[ins B8 [get_nets -of_objects $p0] $loads [snap {*}$dl]] ne ""} { incr nsb }; lappend hseg 1; continue }
  set sx [expr {$sx / $nm}]; set sy [expr {$sy / $nm}]; lassign $dl dx dy
  set dist [expr {abs($dx - $sx) + abs($dy - $sy)}]; set nseg [expr {max(2, int(ceil($dist / $SEG)))}]; lappend hseg [expr {$nseg - 1}]
  set cur $loads
  for {set k 1} {$k < $nseg} {incr k} {
    set f [expr {double($k) / $nseg}]
    set b [ins B5 [get_nets -of_objects [lindex $cur 0]] $cur [snap [expr {$sx + ($dx - $sx) * $f}] [expr {$sy + ($dy - $sy) * $f}]]]
    if {$b eq ""} break; incr nsb; set cur [list [inpin $b]]
  }
}
set s1 0; set s2 0; set s3 0; foreach x $hseg { if {$x == 1} { incr s1 } elseif {$x <= 3} { incr s2 } else { incr s3 } }
puts "B2_SLEW nets $nnet buffers inserted $nsb (1 per net: $s1, 2~3: $s2, 4 or more: $s3), skipped $nsskip"
foreach t [lsort [array names CNT]] { puts "B2_CELLS $t $CNT($t)" }
puts "B2_ADDED [expr {[llength [$blk getInsts]] - $n0}] (cells $n0 -> [llength [$blk getInsts]]) errors $NERR"
if {$NERR > 0} { puts "B2_STOP errors present, odb not written"; exit 1 }
set t0 [clock seconds]
if {[catch {detailed_placement} e]} { puts "B2_STOP detailed_placement failed: $e"; exit 1 }
puts "B2_DPL [expr {[clock seconds] - $t0}] s"
write_db /gds/orfs/results/asap7/npu_chip/base/4_cts_eco2.odb
puts "B2_WRITTEN"
if {[catch {check_placement -verbose} e]} { puts "B2_STOP check_placement failed: $e"; exit 1 }
puts "B2_CHKPL ok"
puts "B2_DONE [clock seconds]"
TCL
rm -f $S/4_cts_eco2.odb
apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/eco2apply.tcl; exit' | $MK open_cts" > $G/eco2apply.out 2>&1
grep -aE "^B2_" $G/eco2apply.out | grep -vE "^B2_(START|HSKIP)" | head -30 | sed 's/^B2_/   /'
n=$(grep -ac "^B2_HSKIP" $G/eco2apply.out); [ "$n" != 0 ] && { echo "   hold skipped $n, first 5:"; grep -a "^B2_HSKIP" $G/eco2apply.out | head -5 | sed 's/^B2_HSKIP/      /'; }
grep -a "Peak memory" $G/eco2apply.out | tail -1 | sed 's/^/   /'
if ! grep -aq "^B2_DONE" $G/eco2apply.out || [ ! -s $S/4_cts_eco2.odb ]; then
  echo "!! insertion / legalization not finished, last 25 lines:"; tail -25 $G/eco2apply.out | sed 's/^/      /'; echo "   4_cts.odb not swapped <<<"; exit 1
fi

# ---------------- C) swap files -> routing -> RCX ----------------
echo "== C) swap files  $(date +%H:%M)"
mv $S/4_cts_eco2.odb $S/4_cts.odb && echo "   4_cts.odb = second-round ECO version"
mkdir -p $R1
for f in $S/5_2_route.odb $S/5_2_route.sdc $G/5_2_route_rcx.spef $G/rcx5a.txt; do [ -e $f ] && mv $f $R1/ && echo "   $(basename $f) -> $R1/"; done
echo "== global routing + detailed routing (gate 5 glue->core SS setup limit $GATE5IS)  $(date +%H:%M)"
OUT=$G RESUME=grt DRY=6 CHIP_DIAG=1 GATE5=-300 GATE5IS=$GATE5IS ORFSVARS="$VARS" bash $J/step_chip.sh || { echo "step_chip stopped (see above) <<<"; exit 1; }
echo "== RCX  $(date +%H:%M)"
OUT=$G bash $J/step_rcx.sh || { echo "RCX not finished <<<"; exit 1; }
echo "== 5b second round all done.  $(date)"
