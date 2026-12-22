#!/bin/bash
# step_eco5.sh -- v1.1 fifth ECO round: only clears max slew (v1 = fourth round, frozen in frozen/chip_v1, untouched), 700 MHz unchanged
# slew5 check (37634779, fourth-round routing + RCX): 553 pins / 499 nets, limit 320 ps, worst 502 (182 over), median 22 over;
#   almost all single-load nets spanning 100 ~ 300 um (drivers BUFx5 / BUFx3 / BUFx2 / INVx4 ...): ASAP7 lower metals are resistive, so the far end of long wires is slow
#   8 are related to the cores (macros) (7 driven by core outputs, 1 with a core pin as load): the macro pin coordinates read from the odb are wrong (all at the core corner), so they are computed from the LEF pin rectangles + DEF core position / orientation instead
#   (mpin.py), then cross-checked against this net's already routed wires in the DEF (used only if <= 5 um); the repeater goes 3 um outside the core edge, right next to the pin
# Method (industry practice: repeaters on long wires / upsize weak drivers):
#   A) selection (5_2_route.odb + RCX, read-only): each max-slew-violating net -> driver / load count / whether it connects to a core / worst hold through the driver (bc, wc)
#   B0) baseline (4_cts.odb fourth-round version, placement-estimated parasitics): all endpoints with setup < 400 / hold < 300 + slew violation count under estimated parasitics
#   B1) on 4_cts: nets spanning >= SHORT (60 um): insert BUFx4 on the line between driver and load center (span > SEGM (250): 2 of them, evenly spaced),
#       nets spanning < SHORT: upsize the driver one step (only if the hold through the driver bc >= HOLDG / wc >= HOLDGS, otherwise insert BUFx4 too);
#       all insertions first, then cell swaps (swapping first makes insert_buffer report EST-0104) -> DPL -> write 4_cts_eco5.odb -> measure again
#   B2) before / after comparison (same rules as round four): stop if any endpoint got worse, no routing (CHKOVR=1 lets it through)
#   C) swap 4_cts.odb -> global + detailed routing -> RCX; with monitoring
#   A2) mpin.py: core-connected nets -> real core pin coordinates + cross-check (6_final.def is the v1 routing; core positions / orientations same as in 4_cts)
# Backup: 4_cts.odb (fourth-round version) -> keep_pre_eco/4_cts_eco5src.odb; the current 5_2 / spef / rcx5a -> keep_eco4_route/
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
J=${JOBS:-$NPU/jobs/chip1}; G=${OUT:-$SCR/chip4}; NC=${SLURM_CPUS_PER_TASK:-8}
SHORT=${SHORT:-60}; SEGM=${SEGM:-250}; HOLDG=${HOLDG:-100}; HOLDGS=${HOLDGS:-60}
CHKOVR=${CHKOVR:-0}; GATE5IS=${GATE5IS:--900}
S=$G/orfs/results/asap7/npu_chip/base; K=$G/keep_pre_eco; R1=$G/keep_eco4_route
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
VARS='GPL_ROUTABILITY_DRIVEN=0 SKIP_ANTENNA_REPAIR=1 SKIP_INCREMENTAL_REPAIR=1 SETUP_SLACK_MARGIN=-650'
echo "== v1.1 fifth ECO round: clearing max slew (700 MHz)  $(date)  node $(hostname)  CPU $NC"
echo "   short nets < $SHORT um: driver upsized, the rest get BUFx4 (span > $SEGM: 2 of them); driver-swap guard: hold through the driver bc >= $HOLDG, wc >= $HOLDGS"
[ -s $K/4_cts.odb ] || { echo "no original in keep_pre_eco <<<"; exit 1; }
ABS=${ABS:-$SCR/abs_clu_v1}
for f in $J/step_chip.sh $J/step_rcx.sh $J/mpin.py $G/open_nohr.tcl $ABS/npu_array.lef; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
# ---- monitor (every 20 seconds: node memory, this job's cgroup, this user's largest processes) ----
MON=$G/eco5_mon_${SLURM_JOB_ID:-x}.txt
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



# starting point: the first time, the current 4_cts.odb (fourth-round version) is saved as 4_cts_eco5src.odb; on reruns it is put back first
if [ -s $K/4_cts_eco5src.odb ]; then cp -p $K/4_cts_eco5src.odb $S/4_cts.odb; echo "   starting point $K/4_cts_eco5src.odb (saved last time, put back as 4_cts.odb)"
else cp -p $S/4_cts.odb $K/4_cts_eco5src.odb; echo "   current 4_cts.odb saved as $K/4_cts_eco5src.odb"; fi

# ---------------- A) selection ----------------
if [ -s $G/eco5_sel.txt ] && grep -aq "^S5_DONE" $G/eco5sel.out 2>/dev/null && { [ ! -s $S/5_2_route.odb ] || [ $G/eco5_sel.txt -nt $S/5_2_route.odb ]; }; then
  echo "== A) selection: eco5_sel.txt already exists (selected last time), using it directly"
else
  echo "== A) selection (5_2_route.odb + RCX)  $(date +%H:%M)"
  for f in $S/5_2_route.odb $G/5_2_route_rcx.spef; do [ -s $f ] || { echo "   missing $f <<<"; exit 1; }; done
  [ $G/5_2_route_rcx.spef -nt $S/5_2_route.odb ] || { echo "   spef is older than 5_2_route.odb (not the RCX of this routing) <<<"; exit 1; }
  cat > $G/eco5sel.tcl << 'TCL'
puts "S5_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc wth {dly c th} { set w 99999; foreach q [find_timing_paths -path_delay $dly -corner $c -through $th -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $q slack]] }; return $w }
sta::redirect_file_begin /gds/eco5_slewraw.txt
report_check_types -max_slew -violators
sta::redirect_file_end
set fh [open /gds/eco5_slewraw.txt]; set V {}
while {[gets $fh ln] >= 0} { if {[regexp {^\s*(\S+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\(VIOLATED\)} $ln -> pin lim sl sk]} { lappend V [list $pin $lim $sl $sk] } }
close $fh
puts "S5_VIOL [llength $V]"
set out [open /gds/eco5_sel.txt w]; array set SEEN {}; set nn0 0
foreach v $V {
  lassign $v pin lim sl sk
  set p [lindex [get_pins -quiet $pin] 0]; if {$p eq ""} { puts "S5_SKIP not a pin $pin"; continue }
  set net [get_nets -quiet -of_objects $p]; if {$net eq ""} { puts "S5_SKIP no net $pin"; continue }
  set nn [pn $net]; if {[info exists SEEN($nn)]} continue; set SEEN($nn) 1
  set dn "-"; set dr "-"; set dp ""; set nl 0; set dmac 0; set lmac 0; set lp ""
  foreach q [get_pins -quiet -of_objects $net] {
    set qc [get_cells -of_objects $q]; set mac [expr {[get_property $qc ref_name] eq "npu_array"}]
    if {[get_property $q direction] eq "output"} { set dn [pn $qc]; set dr [get_property $qc ref_name]; set dp $q; set dmac $mac } else { incr nl; if {$mac} { set lmac 1 }; if {$lp eq ""} { set lp [pn $q] } }
  }
  if {$dp ne "" && !$dmac} { set th "[wth min bc $dp]|[wth min wc $dp]" } else { set th "99999|99999" }
  # load pin (first input pin): B1 uses it on 4_cts to find this net again (net names are not necessarily the same in another odb)
  if {$lp eq ""} { set lp $pin }
  puts $out "N|$nn|$lp|$lim|$sl|$dn|$dr|$nl|$dmac|$lmac|$th"; incr nn0
}
close $out
puts "S5_NETS $nn0"
puts "S5_DONE [clock seconds]"
TCL
  apptainer exec --cleanenv -B $G:/gds -B $G/open_nohr.tcl:/OpenROAD-flow-scripts/flow/scripts/open.tcl --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/eco5sel.tcl; exit' | $MK GUI_TIMING=1 open_5_2_route.odb" > $G/eco5sel.out 2>&1
  grep -aE "^S5_" $G/eco5sel.out | grep -v S5_START | head -8 | sed 's/^S5_/   /'
  grep -aq "^S5_DONE" $G/eco5sel.out && [ -s $G/eco5_sel.txt ] || { echo "   selection not finished, last 20 lines: <<<"; tail -20 $G/eco5sel.out | sed 's/^/      /'; exit 1; }
fi
python3 - $G/eco5_sel.txt << 'PY'
import sys, collections
N = [l.rstrip("\n").split("|") for l in open(sys.argv[1]) if l.startswith("N|")]
m = [n for n in N if n[8] == "1" or n[9] == "1"]
print(f"   slew-violating nets {len(N)}: connected to cores {len(m)}, ordinary {len(N) - len(m)}")
print("   driver types:", dict(collections.Counter(n[6] for n in N).most_common(8)))
print("   load counts:", dict(collections.Counter(n[7] for n in N).most_common(5)))
PY
echo "== A2) core-connected nets: real core pin coordinates (LEF + DEF) + cross-check against the routed wires  $(date +%H:%M)"
if [ -s $S/6_final.def ]; then
  python3 $J/mpin.py $G/eco5_sel.txt $ABS/npu_array.lef $S/6_final.def $G/eco5_mpin.txt || { echo "   mpin.py failed, core-connected nets left alone this round"; : > $G/eco5_mpin.txt; }
else echo "   no 6_final.def, core-connected nets left alone this round"; : > $G/eco5_mpin.txt; fi

# ---------------- B0) baseline: the current 4_cts.odb, placement-estimated parasitics ----------------
cat > $G/eco5meas.tcl << 'TCL'
proc meas {f} {
  set fh [open $f w]
  foreach {dly c lim} {max wc 400 min bc 300 min wc 300} {
    foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 300000 -endpoint_path_count 1 -slack_max $lim] {
      puts $fh "$dly|$c|[get_full_name [get_property $p endpoint]]|[format %.1f [get_property $p slack]]"
    }
  }
  close $fh
}
proc nslew {f} {
  sta::redirect_file_begin $f; report_check_types -max_slew -violators; sta::redirect_file_end
  set n 0; set fh [open $f]; while {[gets $fh l] >= 0} { if {[string match *VIOLATED* $l]} { incr n } }; close $fh; return $n
}
proc est {} {
  set done 0
  if {[info exists ::env(SET_RC_TCL)] && [file exists $::env(SET_RC_TCL)]} { source $::env(SET_RC_TCL); set done 1 }
  if {!$done && [info exists ::env(PLATFORM_DIR)] && [file exists $::env(PLATFORM_DIR)/setRC.tcl]} { source $::env(PLATFORM_DIR)/setRC.tcl; set done 1 }
  puts "EST_RC $done"
  estimate_parasitics -placement
}
TCL
if [ -s $G/eco5_base.txt ] && [ $G/eco5_base.txt -nt $K/4_cts_eco5src.odb ] && grep -aq "^B0_DONE" $G/eco5base.out 2>/dev/null; then
  echo "== B0) baseline: eco5_base.txt already exists, using it directly"
else
  echo "== B0) baseline (4_cts.odb fourth-round version, placement-estimated parasitics, read-only)  $(date +%H:%M)"
  cat > $G/eco5base.tcl << 'TCL'
source /gds/eco5meas.tcl
puts "B0_START [clock seconds]"
if {[catch {est} e]} { puts "B0_ERR parasitic estimation: $e"; exit 1 }
if {[catch {meas /gds/eco5_base.txt} e]} { puts "B0_ERR measure: $e"; exit 1 }
if {[catch {puts "B0_SLEW [nslew /gds/eco5_slew_base.txt]"}]} { puts "B0_SLEW ?" }
puts "B0_DONE [clock seconds]"
TCL
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/eco5base.tcl; exit' | $MK open_cts" > $G/eco5base.out 2>&1
  grep -aq "^B0_DONE" $G/eco5base.out && [ -s $G/eco5_base.txt ] || { echo "   baseline not fully measured, last 20 lines: <<<"; tail -20 $G/eco5base.out | sed 's/^/      /'; exit 1; }
  echo "   slew violations under estimated parasitics (before): $(grep -a '^B0_SLEW' $G/eco5base.out | awk '{print $2}')"
  echo "   baseline endpoint lines $(wc -l < $G/eco5_base.txt)  ($(grep -a 'Peak memory' $G/eco5base.out | tail -1))"
fi

# ---------------- B1) changes on 4_cts ----------------
if [ -s $S/4_cts_eco5.odb ] && [ $S/4_cts_eco5.odb -nt $G/eco5_sel.txt ] && grep -aq "^B2_DONE" $G/eco5apply.out 2>/dev/null; then
  echo "== B1) 4_cts_eco5.odb already exists (modified last time), using it directly"
else
  echo "== B1) insert repeaters / swap drivers on 4_cts + legalize + measure again  $(date +%H:%M)"
  cat > $G/eco5apply.tcl << TCL
set SHORT $SHORT; set SEGM $SEGM; set HOLDG $HOLDG; set HOLDGS $HOLDGS
TCL
  cat >> $G/eco5apply.tcl << 'TCL'
source /gds/eco5meas.tcl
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
  if {[catch {insert_buffer -buffer_cell $LC($t) -net $net -load_pins $loads -location $loc -buffer_name eco5_$ID} e]} { incr NERR; if {$NERR <= 8} { puts "B2_ERR $t [pn [lindex $loads 0]]: $e" }; return "" }
  # new cells get renamed (hierarchy prefix + number): walk back from the load to find it (same as round 3)
  if {[info exists CNT($t)]} { incr CNT($t) } else { set CNT($t) 1 }
  return [drv [lindex $loads 0]]
}
set fh [open /gds/eco5_sel.txt]; set NL {}
while {[gets $fh ln] >= 0} { set f [split $ln "|"]; if {[lindex $f 0] eq "N"} { lappend NL $f } }
close $fh
array set MP {}
if {[file exists /gds/eco5_mpin.txt]} { set fh [open /gds/eco5_mpin.txt]; while {[gets $fh ln] >= 0} { set f [split $ln "|"]; if {[lindex $f 0] eq "MP" && [lindex $f end] eq "1"} { set MP([lindex $f 1]) $f } }; close $fh }
puts "B2_READ nets with slew violations [llength $NL], of which with core pin coordinates verified [array size MP]"
array set UP {
  INVxp33_ASAP7_75t_R INVxp67_ASAP7_75t_R INVxp67_ASAP7_75t_R INVx1_ASAP7_75t_R INVx1_ASAP7_75t_R INVx2_ASAP7_75t_R INVx2_ASAP7_75t_R INVx3_ASAP7_75t_R INVx3_ASAP7_75t_R INVx4_ASAP7_75t_R INVx4_ASAP7_75t_R INVx5_ASAP7_75t_R
  BUFx2_ASAP7_75t_R BUFx3_ASAP7_75t_R BUFx3_ASAP7_75t_R BUFx4_ASAP7_75t_R BUFx4_ASAP7_75t_R BUFx5_ASAP7_75t_R BUFx5_ASAP7_75t_R BUFx6f_ASAP7_75t_R
  DFFHQNx1_ASAP7_75t_R DFFHQNx2_ASAP7_75t_R DFFHQNx2_ASAP7_75t_R DFFHQNx3_ASAP7_75t_R}
# ---- 1) insert repeaters (insert all first; driver swaps last) ----
set UPL {}; set n1 0; set n2 0; set nmac 0; set nskip 0; set nupc 0; set nmp 0
foreach r $NL {
  lassign $r - nn lp lim sl dn dr nl dmac lmac hbt hbtw
  if {$dmac || $lmac} {
    if {![info exists MP($nn)]} { incr nmac; puts "B2_MSKIP $nn (connects to a core, pin coordinates not verified, left alone)"; continue }
    lassign $MP($nn) - - inst pin io px py bx by
    set mpin [lindex [get_pins -quiet "$inst/$pin"] 0]; if {$mpin eq ""} { incr nskip; puts "B2_SKIP core pin not found $inst/$pin"; continue }
    set net [get_nets -quiet -of_objects $mpin]; if {$net eq ""} { incr nskip; puts "B2_SKIP core pin has no net $inst/$pin"; continue }
    set bl [list [format %.2f $bx] [format %.2f $by]]
    if {$io eq "out"} {
      # core driver: repeater right next to the core pin, driving all loads on the net; if the load center is far (> SEGM) add one more in the middle
      set loads {}; set xs 0.0; set ys 0.0; set ok 1
      foreach q [get_pins -quiet -of_objects $net] {
        if {[get_property $q direction] eq "output"} continue
        set xy [cloc [get_cells -of_objects $q]]; if {$xy eq ""} { set ok 0; break }
        lappend loads $q; set xs [expr {$xs + [lindex $xy 0]}]; set ys [expr {$ys + [lindex $xy 1]}]
      }
      if {!$ok || [llength $loads] == 0} { incr nskip; puts "B2_SKIP loads of a core-driven net include a macro / no loads $nn"; continue }
      set lx [expr {$xs / [llength $loads]}]; set ly [expr {$ys / [llength $loads]}]
      set span [expr {abs($lx - $bx) + abs($ly - $by)}]
      if {$span > $SEGM} {
        set b [ins B4 $net $loads [snap [expr {($bx + $lx) / 2}] [expr {($by + $ly) / 2}]]]; if {$b eq ""} continue
        set a [inpin $b]; set b [ins B4 [get_nets -of_objects $a] $a $bl]; if {$b eq ""} continue
      } else { set b [ins B4 $net $loads $bl]; if {$b eq ""} continue }
    } else {
      # into a core: repeater right next to the core pin, driving only the core pin; if the driver is far (> SEGM) add one more in the middle
      set d [drv $mpin]; if {$d eq ""} { incr nskip; puts "B2_SKIP net into the core has no driver $nn"; continue }
      set dl [cloc $d]; if {$dl eq ""} { incr nskip; puts "B2_SKIP net into the core is driven by a macro $nn"; continue }
      lassign $dl dx dy
      set b [ins B4 $net [list $mpin] $bl]; if {$b eq ""} continue
      set span [expr {abs($bx - $dx) + abs($by - $dy)}]
      if {$span > $SEGM} { set a [inpin $b]; set b [ins B4 [get_nets -of_objects $a] $a [snap [expr {($bx + $dx) / 2}] [expr {($by + $dy) / 2}]]]; if {$b eq ""} continue }
    }
    incr nmp; puts "B2_MP $nn $inst/$pin ($io) repeater $bl span [format %.0f $span]"; continue
  }
  set p [lindex [get_pins -quiet $lp] 0]; if {$p eq ""} { incr nskip; puts "B2_SKIP pin not found $lp"; continue }
  set net [get_nets -quiet -of_objects $p]; if {$net eq ""} { incr nskip; puts "B2_SKIP no net $lp"; continue }
  set d [drv $p]; if {$d eq ""} { incr nskip; puts "B2_SKIP no driver $lp"; continue }
  set dl [cloc $d]; if {$dl eq ""} { incr nskip; puts "B2_SKIP driver is a macro $lp"; continue }
  set loads {}; set xs 0.0; set ys 0.0; set ok 1
  foreach q [get_pins -quiet -of_objects $net] {
    if {[get_property $q direction] eq "output"} continue
    set xy [cloc [get_cells -of_objects $q]]; if {$xy eq ""} { set ok 0; break }
    lappend loads $q; set xs [expr {$xs + [lindex $xy 0]}]; set ys [expr {$ys + [lindex $xy 1]}]
  }
  if {!$ok || [llength $loads] == 0} { incr nskip; puts "B2_SKIP loads include a macro / no loads $nn"; continue }
  set lx [expr {$xs / [llength $loads]}]; set ly [expr {$ys / [llength $loads]}]; lassign $dl dx dy
  set span [expr {abs($lx - $dx) + abs($ly - $dy)}]
  if {$span < $SHORT} {
    set ref [get_property $d ref_name]
    if {[info exists UP($ref)] && $hbt >= $HOLDG && $hbtw >= $HOLDGS} { lappend UPL [list [pn $d] $ref]; incr nupc; continue }
  }
  set k [expr {$span > $SEGM ? 2 : 1}]
  # insert at the point nearest the loads first (driving all loads), then toward the driver
  set f [expr {double($k) / ($k + 1)}]
  set b [ins B4 $net $loads [snap [expr {$dx + ($lx - $dx) * $f}] [expr {$dy + ($ly - $dy) * $f}]]]; if {$b eq ""} continue
  for {set i [expr {$k - 1}]} {$i >= 1} {incr i -1} {
    set f [expr {double($i) / ($k + 1)}]; set a [inpin $b]
    set b [ins B4 [get_nets -of_objects $a] $a [snap [expr {$dx + ($lx - $dx) * $f}] [expr {$dy + ($ly - $dy) * $f}]]]; if {$b eq ""} break
  }
  if {$k == 1} { incr n1 } else { incr n2 }
  puts "B2_RP $nn span [format %.0f $span] inserted $k"
}
puts "B2_REP nets with 1 inserted $n1, nets with 2 inserted $n2; nets connected to cores (inserted next to the core pin) $nmp; short nets driver swap (pending) $nupc; core nets not verified, left alone $nmac; skipped $nskip"
# ---- 2) short nets: driver one size stronger ----
set nsw 0; set nserr 0; array set SWC {}; array set DONE {}
foreach x $UPL {
  lassign $x inst ref; if {[info exists DONE($inst)]} continue; set DONE($inst) 1
  set c [lindex [get_cells -quiet $inst] 0]; if {$c eq "" || [get_property $c ref_name] ne $ref} { incr nserr; puts "B2_ERR driver to swap not found / type changed $inst"; continue }
  if {[catch {replace_cell $c [lindex [get_lib_cells */$UP($ref)] 0]} e]} { incr nserr; puts "B2_ERR replace_cell $inst: $e"; continue }
  incr nsw; set k "$ref->$UP($ref)"; if {[info exists SWC($k)]} { incr SWC($k) } else { set SWC($k) 1 }
}
puts "B2_SWAP swapped $nsw drivers, errors $nserr"
foreach k [lsort [array names SWC]] { puts "B2_SWAPC $k $SWC($k)" }
incr NERR $nserr
foreach t [lsort [array names CNT]] { puts "B2_CELLS $t $CNT($t)" }
puts "B2_ADDED [expr {[llength [$blk getInsts]] - $n0}] (cells $n0 -> [llength [$blk getInsts]]) errors $NERR"
if {$NERR > 0} { puts "B2_STOP errors present, odb not written"; exit 1 }
set t0 [clock seconds]
if {[catch {detailed_placement} e]} { puts "B2_STOP detailed_placement failed: $e"; exit 1 }
puts "B2_DPL [expr {[clock seconds] - $t0}] s"
write_db /gds/orfs/results/asap7/npu_chip/base/4_cts_eco5.odb
puts "B2_WRITTEN"
if {[catch {check_placement -verbose} e]} { puts "B2_STOP check_placement failed: $e"; exit 1 }
puts "B2_CHKPL ok"
# measure again after the changes (placement-estimated parasitics) and compare with B0; failing to measure does not affect the odb already written
set t0 [clock seconds]
if {[catch {est; meas /gds/eco5_after.txt} e]} { puts "B2_MEASERR $e" } else { puts "B2_MEAS [expr {[clock seconds] - $t0}] s" }
if {[catch {puts "B2_SLEWEST [nslew /gds/eco5_slew_after.txt]"}]} { puts "B2_SLEWEST ?" }
puts "B2_DONE [clock seconds]"
TCL
  rm -f $S/4_cts_eco5.odb $G/eco5_after.txt
  apptainer exec --cleanenv -B $G:/gds --pwd /gds $SIF bash -c "$ORFS0 && echo 'source /gds/eco5apply.tcl; exit' | $MK open_cts" > $G/eco5apply.out 2>&1
  grep -aE "^B2_" $G/eco5apply.out | grep -vE "^B2_(START|RP|MP |MSKIP|SKIP)" | head -30 | sed 's/^B2_/   /'
  for t in SKIP MSKIP; do n=$(grep -ac "^B2_$t" $G/eco5apply.out); [ "$n" != 0 ] && { echo "   $t $n, first 4:"; grep -a "^B2_$t" $G/eco5apply.out | head -4 | sed "s/^B2_$t/      /"; }; done
  grep -a "Peak memory" $G/eco5apply.out | tail -1 | sed 's/^/   /'
  if ! grep -aq "^B2_DONE" $G/eco5apply.out || [ ! -s $S/4_cts_eco5.odb ]; then
    echo "!! insertion / legalization not finished, last 25 lines:"; tail -25 $G/eco5apply.out | sed 's/^/      /'; echo "   4_cts.odb not swapped <<<"; exit 1
  fi
fi

# ---------------- B2) comparison: did this change make other endpoints worse ----------------
echo "== B2) pre-routing check: before / after comparison (both with placement-estimated parasitics)  $(date +%H:%M)"
if [ ! -s $G/eco5_after.txt ]; then
  echo "   after-change measurement missing ($(grep -a '^B2_MEASERR' $G/eco5apply.out | head -1))"
  [ "$CHKOVR" = 1 ] || { echo "   no routing without the check (to let it through: resubmit with CHKOVR=1, it will use the already written 4_cts_eco5.odb) <<<"; exit 1; }
  echo "   CHKOVR=1: let through"
else
  python3 - $G/eco5_base.txt $G/eco5_after.txt $G/eco5apply.out 0 0 << 'PY'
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
    [ "$CHKOVR" = 1 ] && echo "   CHKOVR=1: some endpoints got worse, but let through" || { echo "   some endpoints got worse, not routing (4_cts_eco5.odb already written; after reviewing the list above, resubmit with CHKOVR=1 to let it through) <<<"; exit 1; }
  elif [ $rc != 0 ]; then echo "   comparison script failed <<<"; exit 1
  else echo "   passed: no endpoint got worse from this change"; fi
fi

# ---------------- C) swap files -> routing -> RCX ----------------
echo "== C) swap files  $(date +%H:%M)"
cp -p $S/4_cts_eco5.odb $S/4_cts.odb && echo "   4_cts.odb = fifth-round ECO version (v1.1)"
[ -s $R1/5_2_route.odb ] && [ -s $S/5_2_route.odb ] && { echo "   $R1 already contains 5_2_route.odb, not overwriting the backup (check which round it is before rerunning) <<<"; exit 1; }
mkdir -p $R1
for f in $S/5_2_route.odb $S/5_2_route.sdc $G/5_2_route_rcx.spef $G/rcx5a.txt; do [ -e $f ] && mv $f $R1/ && echo "   $(basename $f) -> $R1/"; done
echo "== global routing + detailed routing (gate 5 glue->core SS setup limit $GATE5IS)  $(date +%H:%M)"
OUT=$G RESUME=grt DRY=6 CHIP_DIAG=1 GATE5=-300 GATE5IS=$GATE5IS ORFSVARS="$VARS" bash $J/step_chip.sh || { echo "step_chip stopped (see above, monitor: $MON) <<<"; exit 1; }
echo "== RCX  $(date +%H:%M)"
OUT=$G bash $J/step_rcx.sh || { echo "RCX not finished <<<"; exit 1; }
grep -aE "^RCX5A_(VIOL|DRV)" $G/rcx5a.txt | sed 's/^/   /'
echo "== 5b v1.1 fifth round all done.  $(date)"
