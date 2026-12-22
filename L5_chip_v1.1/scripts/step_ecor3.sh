#!/bin/bash
# step_ecor3.sh -- third ECO routing round ("do no harm" version, copied from step_ecor2.sh). Based on the lessons of round two:
#   - the 300 ps margin of round two broke 3 nets (wire127483: 316 -> 540 ps): at 94% utilization, the inserted buffers / upsized drivers were pushed far away by legalization.
#   - the other 5 were disturbance from "every detailed routing reroutes everything" (all < 300 ps before the fix); every round has a few.
# This round: source = the result of round one (er/, 7 violations, all disturbance, none broken by us); only violations against the library limit are fixed (THR = 0, no margin);
#   snapshot of all cells before and after legalization: report the number of moved cells and the max displacement; stop if a changed cell moved > DMAX um (no routing, saves 3 hours);
#   after incremental global routing, estimate the slew of changed nets with global-route parasitics (reported only, stops only above 400 ps); buffer name prefix ecor3.
#   Conclusion of round one: incremental global routing kept the guides; detailed routing rerouted everything but the disturbance was small: slew 286 -> 7, setup / hold / DRC still 0.
#   This round: source = $SRCODB (the previous round's 5_2_route_ecor.odb) + its RCX spef; fixes all nets with slew > THR (default 300, leaving margin for rerouting); new buffer name prefix $BPFX.
# Original note of step_ecor.sh: chip4 read-only: all outputs go to $ER (default $SCR/v11/er); chip4 / frozen / release_v1 unchanged.
# Why: the seventh-round what-if experiment showed that rerouting everything from 4_cts every round makes some nets' slew rise by 70 ~ 170 ps (94% utilization, detours / layer changes),
#   so "fix -> reroute everything" is endless whack-a-mole. Instead fix directly on the sixth-round routed design and reroute only the changed nets.
# Method (in one OpenROAD session):
#   1) copy the sixth-round 5_2_route.odb / sdc to $ER/res, open it, read the sixth-round RCX spef, list max slew violations (library limit)
#   2) record the route length of every net (before)
#   3) global_route -start_incremental (if that fails, run global_route once then start; if both fail, stop and report)
#   4) violating nets: upsize the driver two steps + insert BUFx4 in between (span > SEGM: 2 of them); core / IO-driven nets: one BUFx4 every SEGL um from the pin
#      -> detailed_placement (moves only the cells that are overlapped) -> check_placement
#   5) global_route -end_incremental -> detailed_route (same arguments as ORFS)
#   6) route lengths after: how many unchanged nets had their routing changed (to see whether only the changed nets were really rerouted)
#   7) RCX extraction + measurement: slew / setup / hold violations, DRC; writes $ER/res/5_2_route_ecor.odb and the spef
# Usage: sbatch -p bigmem -c 8 --mem=1200G -t 12:00:00 -J ecor3 -o $SCR/v11/ecor3.out --wrap "bash $NPU/v2/v11/step_ecor3.sh"
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
G=$SCR/chip4; ER=${ER:-$SCR/v11/er3}; NC=${SLURM_CPUS_PER_TASK:-8}; SEGM=${SEGM:-250}; SEGL=${SEGL:-400}
SRCODB=${SRCODB:-$SCR/v11/er/res/5_2_route_ecor.odb}; SRCSPEF=${SRCSPEF:-$SCR/v11/er/5_2_route_ecor_rcx.spef}; THR=${THR:-0}; BPFX=${BPFX:-ecor3}; DMAX=${DMAX:-10}
ORFS0="cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }"
MK="make -C flow DESIGN_CONFIG=/gds/config.mk WORK_HOME=/gds/orfs NUM_CORES=$NC"
S=$G/orfs/results/asap7/npu_chip/base
echo "== v1.1 third ECO routing round ("do no harm": only violations fixed, displacement checked, chip4 read-only)  $(date)  node $(hostname)  CPU $NC"
for f in $SRCODB $SRCSPEF $S/5_2_route.sdc $G/open_nohr.tcl $G/config.mk; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
[ $SRCSPEF -nt $SRCODB ] || { echo "spef is older than the source odb <<<"; exit 1; }
echo "   source: $SRCODB  spef: $SRCSPEF  threshold $THR ps (0 = only violations against the library limit)  buffer prefix $BPFX  max displacement of changed cells $DMAX um"
mkdir -p $ER/res
md5sum $S/5_2_route.odb > $ER/odb_md5_chip4.txt
if [ ! -s $ER/res/5_2_route.odb ] || ! cmp -s $ER/res/5_2_route.odb $SRCODB; then cp -p $SRCODB $ER/res/5_2_route.odb; fi
cp -p $S/5_2_route.sdc $ER/res/5_2_route.sdc; cp -p $SRCSPEF $ER/src_rcx.spef
md5sum $SRCODB > $ER/odb_md5_src.txt
echo "   copied to $ER/res ($(du -sh $ER/res | cut -f1))"
{ echo "set SEGM $SEGM"; echo "set SEGL $SEGL"; echo "set THR $THR"; echo "set BPFX $BPFX"; echo "set DMAX $DMAX"; } > $ER/ecor.tcl
cat >> $ER/ecor.tcl << 'TCL'
puts "ER_START [clock seconds]"
proc T {} { return "t=[clock seconds]" }   ;# OpenROAD's Tcl has no time-zone library, so clock format cannot be used (the first run died here)
read_spef /er/src_rcx.spef
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]; set n0 [llength [$blk getInsts]]
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc esc {s} { return [string map [list {[} {\[} {]} {\]}] $s] }
proc odbinst {name} { set b [ord::get_db_block]; foreach c [list $name [esc $name]] { set i [$b findInst $c]; if {$i ne "" && $i ne "NULL"} { return $i } }; return "" }
proc drv {pin} { set net [get_nets -quiet -of_objects $pin]; if {$net eq ""} { return "" }; foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { return [get_cells -of_objects $q] } }; return "" }
proc inpin {cell} { foreach q [get_pins -quiet -of_objects $cell] { if {[get_property $q direction] eq "input"} { return $q } }; return "" }
proc cloc {cell} {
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
  global LC ID NERR CNT BPFX; incr ID
  if {[catch {insert_buffer -buffer_cell $LC($t) -net $net -load_pins $loads -location $loc -buffer_name ${BPFX}_$ID} e]} { incr NERR; if {$NERR <= 8} { puts "B2_ERR $t [pn [lindex $loads 0]]: $e" }; return "" }
  if {[info exists CNT($t)]} { incr CNT($t) } else { set CNT($t) 1 }
  return [drv [lindex $loads 0]]
}
# a chain of repeaters: from (sx, sy) to the load center, k of them, the 0th at the start; those near the load inserted first, then toward the start
proc chain {net loads sx sy k {off 0}} {
  set xs 0.0; set ys 0.0
  foreach q $loads { set xy [cloc [get_cells -of_objects $q]]; set xs [expr {$xs + [lindex $xy 0]}]; set ys [expr {$ys + [lindex $xy 1]}] }
  set lx [expr {$xs / [llength $loads]}]; set ly [expr {$ys / [llength $loads]}]
  set j [expr {$k - 1}]
  set b [ins B4 $net $loads [snap [expr {$sx + ($lx - $sx) * ($j + $off) / double($k + $off)}] [expr {$sy + ($ly - $sy) * ($j + $off) / double($k + $off)}]]]; if {$b eq ""} { return 0 }
  for {set j [expr {$k - 2}]} {$j >= 0} {incr j -1} {
    set a [inpin $b]
    set b [ins B4 [get_nets -of_objects $a] $a [snap [expr {$sx + ($lx - $sx) * ($j + $off) / double($k + $off)}] [expr {$sy + ($ly - $sy) * ($j + $off) / double($k + $off)}]]]; if {$b eq ""} { return 0 }
  }
  return 1
}
proc cellloads {net} {
  set loads {}
  foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} continue; if {[cloc [get_cells -of_objects $q]] eq ""} { return "" }; lappend loads $q }
  return $loads
}
proc lspan {loads sx sy} {
  set xs 0.0; set ys 0.0; foreach q $loads { set xy [cloc [get_cells -of_objects $q]]; set xs [expr {$xs + [lindex $xy 0]}]; set ys [expr {$ys + [lindex $xy 1]}] }
  return [expr {abs($xs / [llength $loads] - $sx) + abs($ys / [llength $loads] - $sy)}]
}
# size ladder (same as the what-if experiment)
set LAD(BUF) {BUFx2 BUFx3 BUFx4 BUFx4f BUFx5 BUFx6f BUFx8 BUFx10 BUFx12 BUFx12f BUFx16f}
set LAD(INV) {INVxp33 INVxp67 INVx1 INVx2 INVx3 INVx4 INVx5 INVx6 INVx8 INVx11 INVx13}
set LAD(DFF) {DFFHQNx1 DFFHQNx2 DFFHQNx3}
foreach k [array names LAD] { set L {}; foreach c $LAD($k) { if {[llength [get_lib_cells -quiet */${c}_ASAP7_75t_R]]} { lappend L $c } }; set LAD($k) $L }
proc target {ref step} {
  global LAD; set f ""; foreach k {BUF INV DFF} { if {[string match ${k}* $ref]} { set f $k } }; if {$f eq ""} { return "" }
  set b [string map {_ASAP7_75t_R ""} $ref]; set i [lsearch -exact $LAD($f) $b]; if {$i < 0} { return "" }
  set j [expr {min([llength $LAD($f)] - 1, $i + $step)}]; if {$j == $i} { return "" }; return "[lindex $LAD($f) $j]_ASAP7_75t_R"
}

proc rep {f} {
  sta::redirect_file_begin $f; report_check_types -max_slew -violators; sta::redirect_file_end
  set V {}; set fh [open $f]
  while {[gets $fh ln] >= 0} { if {[regexp {^\s*(\S+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\(VIOLATED\)} $ln -> pin lim sl sk]} { lappend V [list $pin $sl] } }
  close $fh; return $V
}
proc wl {f} {
  set fh [open $f w]; set n 0
  foreach net [[ord::get_db_block] getNets] {
    if {[$net getSigType] ne "SIGNAL"} continue
    set w [$net getWire]; if {$w eq "NULL" || $w eq ""} { set l -1 } elseif {[catch {set l [$w getLength]}]} { if {[catch {set bb [$w getBBox]; set l "[$bb xMin],[$bb yMin],[$bb xMax],[$bb yMax]"}]} { set l -2 } }
    puts $fh "[$net getName]|$l"; incr n
  }
  close $fh; return $n
}
proc nviol {dly c} {
  set n 0; set w none
  foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 200000 -endpoint_path_count 1 -slack_max 0.0] { set s [get_property $p slack]; incr n; if {$w eq "none" || $s < $w} { set w [format %.1f $s] } }
  return "$n $w"
}
proc wsall {dly c} { set w none; foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $p slack]] }; return $w }
# ---- 1) violations (library limit)
set V [rep /er/slew_before.txt]; puts "ER_V0 [llength $V] (previous-round RCX, library limit)"
# margin: tighten the design-level max_transition to THR and fix all pins with slew > THR as well; then restore it (the design-level value is set very large, i.e. library limits only)
if {$THR > 0} {
  set_max_transition $THR [current_design]
  set VT [rep /er/slew_thr.txt]
  set V {}; foreach v $VT { if {[lindex $v 1] > $THR} { lappend V $v } }
  set_max_transition 100000 [current_design]
}
puts "ER_VSEL threshold $THR: pins to fix [llength $V]"
foreach v $V { puts "ER_VPIN [lindex $v 0] [lindex $v 1]" }
puts "ER_TIM0 setup wc [wsall max wc] hold bc [wsall min bc]"
# ---- 2) routing before the change
puts "ER_WL0 [wl /er/wl_before.txt] nets [T]"
set fh [open /er/wl_before.txt]; set nr 0; set nn 0; set nb 0; while {[gets $fh l] >= 0} { set v [lindex [split $l |] end]; if {$v eq "-1"} { incr nn } elseif {$v eq "-2"} { incr nb } else { incr nr } }; close $fh
puts "ER_WL0S with route length $nr, unrouted $nn, length unavailable $nb"
# ---- 3) start incremental global routing
set GRTFULL 0
if {[catch {global_route -start_incremental} e]} {
  puts "ER_GRT start_incremental not usable directly: $e -> running global_route once first [T]"
  if {[catch {global_route -congestion_iterations 30 -allow_congestion} e2]} { puts "ER_STOP global_route failed: $e2"; exit 1 }
  set GRTFULL 1
  if {[catch {global_route -start_incremental} e3]} { puts "ER_STOP start_incremental still fails: $e3"; exit 1 }
}
puts "ER_GRT start_incremental ok (full global_route run first: $GRTFULL) [T]"
# ---- 4) fix
set n0 [llength [$blk getInsts]]
array set DRV {}; array set NETS {}; set nmac 0; set nio 0; set nnf 0
foreach v $V {
  set p [lindex [get_pins -quiet [lindex $v 0]] 0]; if {$p eq ""} { incr nnf; continue }
  set net [get_nets -quiet -of_objects $p]; if {$net eq ""} { incr nnf; continue }
  set NETS([pn $net]) $net
}
set nrep 0; set nmp 0; set nskip 0
foreach nn [array names NETS] {
  set net $NETS($nn); set d ""; set dpin ""
  foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { set dpin $q; set d [get_cells -of_objects $q] } }
  set loads [cellloads $net]; if {[llength $loads] == 0} { incr nskip; puts "ER_SKIP macro among loads / no loads $nn"; continue }
  if {$d eq ""} {
    set port ""; foreach q [get_ports -quiet -of_objects $net] { if {[get_property $q direction] eq "input"} { set port $q } }
    if {$port eq ""} { incr nskip; puts "ER_SKIP no driver $nn"; continue }
    set bt [$blk findBTerm [get_full_name $port]]; if {$bt eq "NULL" || $bt eq ""} { incr nskip; puts "ER_SKIP IO not found $nn"; continue }
    set bb [$bt getBBox]; set sx [expr {([$bb xMin] + [$bb xMax]) / 2.0 / $u}]; set sy [expr {([$bb yMin] + [$bb yMax]) / 2.0 / $u}]
    set k [expr {max(1, int(ceil([lspan $loads $sx $sy] / double($SEGL))))}]
    if {[chain $net $loads $sx $sy $k]} { incr nio; puts "ER_IO $nn inserted $k" }
    continue
  }
  if {[get_property $d ref_name] eq "npu_array"} {
    set i [odbinst [pn $d]]; set it [$i findITerm [lindex [split [pn $dpin] /] end]]
    if {$it eq "" || $it eq "NULL"} { incr nskip; puts "ER_SKIP core pin not found $nn"; continue }
    set ib [$it getBBox]; set px [expr {([$ib xMin] + [$ib xMax]) / 2.0 / $u}]; set py [expr {([$ib yMin] + [$ib yMax]) / 2.0 / $u}]
    set bb [$i getBBox]; set x0 [expr {[$bb xMin] / double($u)}]; set y0 [expr {[$bb yMin] / double($u)}]; set x1 [expr {[$bb xMax] / double($u)}]; set y1 [expr {[$bb yMax] / double($u)}]
    set m [tcl::mathfunc::min [expr {$px - $x0}] [expr {$x1 - $px}] [expr {$py - $y0}] [expr {$y1 - $py}]]
    if {$m == $px - $x0} { set bx [expr {$x0 - 3.0}]; set by $py } elseif {$m == $x1 - $px} { set bx [expr {$x1 + 3.0}]; set by $py } elseif {$m == $py - $y0} { set bx $px; set by [expr {$y0 - 3.0}] } else { set bx $px; set by [expr {$y1 + 3.0}] }
    set k [expr {max(1, int(ceil([lspan $loads $bx $by] / double($SEGL))))}]
    if {[chain $net $loads $bx $by $k]} { incr nmp; puts "ER_MP $nn inserted $k" }
    continue
  }
  set dl [cloc $d]; if {$dl eq ""} { incr nskip; continue }
  set DRV([pn $d]) [get_property $d ref_name]
  lassign $dl dx dy; set span [lspan $loads $dx $dy]
  set k [expr {$span > $SEGM ? 2 : 1}]
  if {[chain $net $loads $dx $dy $k 1]} { incr nrep }
}
puts "ER_FIX nets [array size NETS]: repeaters inserted $nrep, core-driven $nmp, IO-driven $nio, skipped $nskip, pin not found $nnf"
set nsw 0; set nserr 0
foreach {inst ref} [array get DRV] {
  set t [target $ref 2]; if {$t eq ""} continue
  set c [lindex [get_cells -quiet $inst] 0]; if {$c eq ""} { incr nserr; continue }
  if {[catch {replace_cell $c [lindex [get_lib_cells */$t] 0]} e]} { incr nserr; puts "ER_ERR replace_cell $inst: $e"; continue }
  incr nsw
}
foreach t [lsort [array names CNT]] { puts "ER_CELLS $t $CNT($t)" }
puts "ER_SWAP drivers upsized two steps $nsw, errors $nserr; new cells [expr {[llength [$blk getInsts]] - $n0}], insertion errors $NERR"
if {$NERR > 0 || $nserr > 0} { puts "ER_STOP errors occurred"; exit 1 }
# ---- snapshot before and after legalization ("do no harm": changed cells must not be pushed far away)
proc snap_locs {} { set d [dict create]; foreach i [[ord::get_db_block] getInsts] { dict set d [$i getName] [$i getLocation] }; return $d }
set TOUCH {}
foreach i [[ord::get_db_block] getInsts] { if {[string match "${BPFX}_*" [$i getName]]} { lappend TOUCH [$i getName] } }   ;# new buffers: odb name = sta name
foreach {inst ref} [array get DRV] { lappend TOUCH $inst }                                                                     ;# upsized drivers: sta names
set L0 [snap_locs]
set t0 [clock seconds]
if {[catch {detailed_placement} e]} { puts "ER_STOP detailed_placement: $e"; exit 1 }
if {[catch {check_placement} e]} { puts "ER_STOP check_placement: $e"; exit 1 }
puts "ER_DPL [expr {[clock seconds] - $t0}] s [T]"
set nmv 0; set dmx 0.0
foreach i [[ord::get_db_block] getInsts] {
  set n [$i getName]; if {![dict exists $L0 $n]} continue
  lassign [dict get $L0 $n] x0 y0; lassign [$i getLocation] x1 y1
  if {$x0 != $x1 || $y0 != $y1} { incr nmv; set dd [expr {(abs($x1 - $x0) + abs($y1 - $y0)) / double($u)}]; if {$dd > $dmx} { set dmx $dd } }
}
puts "ER_MOVE cells moved by legalization $nmv, max displacement [format %.2f $dmx] um"
set bad 0; set tmx 0.0
foreach n $TOUCH {
  set i [odbinst $n]; if {$i eq "" || ![dict exists $L0 [$i getName]]} continue; set n [$i getName]
  lassign [dict get $L0 $n] x0 y0; lassign [$i getLocation] x1 y1
  set dd [expr {(abs($x1 - $x0) + abs($y1 - $y0)) / double($u)}]; if {$dd > $tmx} { set tmx $dd }
  if {$dd > $DMAX} { incr bad; puts "ER_FAR $n displacement [format %.2f $dd] um" }
}
puts "ER_TOUCH changed cells [llength $TOUCH], max displacement [format %.2f $tmx] um (limit $DMAX)"
if {$bad > 0} { puts "ER_STOP $bad changed cells were pushed too far (> $DMAX um), not routing"; exit 1 }
# ---- 5) end incremental global routing + detailed routing
set t0 [clock seconds]
if {[catch {global_route -end_incremental -congestion_iterations 30 -allow_congestion} e]} { puts "ER_GRT end_incremental with arguments failed: $e -> retrying without arguments"; if {[catch {global_route -end_incremental} e2]} { puts "ER_STOP end_incremental: $e2"; exit 1 } }
puts "ER_GRT end_incremental [expr {[clock seconds] - $t0}] s [T]"
# ---- estimate before routing: slew on the nets of the changed cells (global-route parasitics, reference only; RCX recomputes everything later)
if {[catch {estimate_parasitics -global_routing} e]} { puts "ER_EST parasitic estimation failed: $e" } else {
  set TP [dict create]
  foreach n $TOUCH { foreach p [get_pins -quiet -of_objects [get_cells -quiet $n]] { set net [get_nets -quiet -of_objects $p]; if {$net eq ""} continue
    foreach q [get_pins -quiet -of_objects $net] { dict set TP [get_full_name $q] 1 } } }
  set_max_transition 250 [current_design]
  set E [rep /er/slew_est.txt]
  set_max_transition 100000 [current_design]
  set emx 0.0; set ebad 0
  foreach v $E { lassign $v p sl; if {[dict exists $TP $p]} { if {$sl > $emx} { set emx $sl }; if {$sl > 400} { incr ebad; puts "ER_EBAD $p $sl" } } }
  puts "ER_EST global-route estimated parasitics: chip-wide pins > 250 ps [llength $E]; pins on changed nets [dict size $TP], max of those > 250 ps [expr {$emx == 0.0 ? "(none)" : $emx}]"
  if {$ebad > 0} { puts "ER_STOP changed nets estimated at slew > 400 ps, not routing"; exit 1 }
}
set da {}
set LMIN [expr {[info exists ::env(MIN_ROUTING_LAYER)] ? $::env(MIN_ROUTING_LAYER) : "M2"}]; set LMAX [expr {[info exists ::env(MAX_ROUTING_LAYER)] ? $::env(MAX_ROUTING_LAYER) : "M7"}]
foreach {ev opt} {dbProcessNode -db_process_node OR_SEED -or_seed OR_K -or_k DETAILED_ROUTE_END_ITERATION -droute_end_iter VIA_IN_PIN_MIN_LAYER -via_in_pin_bottom_layer VIA_IN_PIN_MAX_LAYER -via_in_pin_top_layer} {
  if {[info exists ::env($ev)] && $::env($ev) ne ""} { lappend da $opt $::env($ev) }
}
# this version of detailed_route no longer accepts -bottom/-top_routing_layer (DRT-0509; the third run died here): routing layers are set with set_routing_layers (as ORFS does anyway)
if {[catch {set_routing_layers -signal ${LMIN}-${LMAX}} e]} { puts "ER_WARN set_routing_layers: $e (keeping the routing layers already in the session)" }
puts "ER_DRT_ARGS routing layers ${LMIN}-${LMAX} (set_routing_layers) $da"
set t0 [clock seconds]
if {[catch {detailed_route -output_drc /er/drc_ecor.rpt -save_guide_updates -verbose 1 {*}$da} e]} { puts "ER_STOP detailed_route: $e"; exit 1 }
puts "ER_DRT [expr {[clock seconds] - $t0}] s [T]"
write_db /er/res/5_2_route_ecor.odb
puts "ER_WRITTEN [T]"
# ---- 6) routing after the change
puts "ER_WL1 [wl /er/wl_after.txt] nets [T]"
# ---- 7) RCX
set t0 [clock seconds]
catch {define_process_corner -ext_model_index 0 X}
extract_parasitics -ext_model_file $::env(RCX_RULES)
write_spef /er/5_2_route_ecor_rcx.spef
read_spef /er/5_2_route_ecor_rcx.spef
puts "ER_RCX [expr {[clock seconds] - $t0}] s [T]"
set V1 [rep /er/slew_after.txt]
puts "ER_V1 max_slew [llength $V1]"
foreach c {wc bc} { puts "ER_TIM1 $c setup [nviol max $c] hold [nviol min $c]" }
puts "ER_TIM1 worst setup wc [wsall max wc] hold bc [wsall min bc]"
foreach k {max_capacitance max_fanout} { if {[catch {set v [sta::${k}_violation_count]}]} { set v "?" }; puts "ER_DRV $k $v" }
puts "ER_DONE [clock seconds]"
TCL
apptainer exec --cleanenv -B $G:/gds -B $ER:/er -B $G/open_nohr.tcl:/OpenROAD-flow-scripts/flow/scripts/open.tcl --pwd /er $SIF \
  bash -c "$ORFS0 && echo 'source /er/ecor.tcl; exit' | $MK RESULTS_DIR=/er/res GUI_TIMING=1 open_5_2_route.odb" > $ER/ecor_run.out 2>&1
grep -a "read_db" $ER/ecor_run.out | head -1 | sed 's/^/   /'
grep -aE "^ER_" $ER/ecor_run.out | grep -vE "^ER_(START|IO|MP|SKIP)" | sed 's/^ER_/   /'
n=$(grep -ac "^ER_SKIP" $ER/ecor_run.out); [ "$n" != 0 ] && { echo "   skipped $n, first 4:"; grep -a "^ER_SKIP" $ER/ecor_run.out | head -4 | sed 's/^/      /'; }
grep -a "DRT-0199\|ANT-000\|GRT-0018" $ER/ecor_run.out | tail -6 | sed 's/^/   /'
grep -a "Peak memory\|Elapsed" $ER/ecor_run.out | tail -2 | sed 's/^/   /'
if [ -s $ER/wl_before.txt ] && [ -s $ER/wl_after.txt ]; then
python3 - $ER/wl_before.txt $ER/wl_after.txt << 'PY'
import sys
def ld(f): return dict(l.rstrip("\n").rsplit("|", 1) for l in open(f) if "|" in l)
a, b = ld(sys.argv[1]), ld(sys.argv[2])
same = sum(1 for k in a if k in b and a[k] == b[k]); chg = sum(1 for k in a if k in b and a[k] != b[k])
print(f"   -- routing comparison: before {len(a)} nets, after {len(b)} nets; among nets present in both, routing unchanged {same}, changed {chg}, new nets {sum(1 for k in b if k not in a)}")
print(f"      (few changed = really only the changed nets were rerouted; hundreds of thousands changed = everything was effectively rerouted)")
PY
fi
md5sum -c $ER/odb_md5_chip4.txt > /dev/null && echo "== chip4's odb was not modified (same md5)" || echo "!! chip4 odb md5 changed <<<"
md5sum -c $ER/odb_md5_src.txt > /dev/null && echo "== the previous round's result (source odb) was not modified" || echo "!! source odb md5 changed <<<"
grep -aq "^ER_DONE" $ER/ecor_run.out || { echo "!! not finished, last 25 lines:"; tail -25 $ER/ecor_run.out | sed 's/^/      /'; exit 1; }
echo "== trial done.  $(date)"
