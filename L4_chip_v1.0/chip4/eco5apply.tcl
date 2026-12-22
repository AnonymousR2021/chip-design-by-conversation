set SHORT 60; set SEGM 250; set HOLDG 100; set HOLDGS 60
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
