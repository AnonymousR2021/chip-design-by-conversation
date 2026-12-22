set SEGM 250
source /gds/eco6meas.tcl
puts "B2_START [clock seconds]"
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
  global LC ID NERR CNT; incr ID
  if {[catch {insert_buffer -buffer_cell $LC($t) -net $net -load_pins $loads -location $loc -buffer_name eco6_$ID} e]} { incr NERR; if {$NERR <= 8} { puts "B2_ERR $t [pn [lindex $loads 0]]: $e" }; return "" }
  if {[info exists CNT($t)]} { incr CNT($t) } else { set CNT($t) 1 }
  return [drv [lindex $loads 0]]
}
proc readpins {f} {
  set V {}; set fh [open $f]
  while {[gets $fh ln] >= 0} { if {[regexp {^\s*(\S+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\(VIOLATED\)} $ln -> pin]} { lappend V $pin } }
  close $fh; return $V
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
# ---- lists (from the what-if experiment on 5_2_route; pin name = load pin, same name in 4_cts)
set PB [readpins /w6/w6_base.txt]; set PU [readpins /w6/w6_U2.txt]
puts "B2_READ baseline violating pins [llength $PB], pins still violating after upsizing two steps [llength $PU]"
array set DRV {}; set nmac 0; set nnf 0
foreach pin $PB {
  set p [lindex [get_pins -quiet $pin] 0]; if {$p eq ""} { incr nnf; continue }
  set d [drv $p]; if {$d eq ""} { incr nnf; continue }
  set r [get_property $d ref_name]; if {$r eq "npu_array"} { incr nmac; continue }
  set DRV([pn $d]) $r
}
puts "B2_DRV drivers to swap [array size DRV]; core drivers not swapped $nmac; not found in 4_cts $nnf"
# ---- 1) repeaters
array set DONE {}; set n1 0; set n2 0; set nskip 0
foreach pin $PU {
  set p [lindex [get_pins -quiet $pin] 0]; if {$p eq ""} { incr nskip; puts "B2_SKIP pin not found $pin"; continue }
  set net [get_nets -quiet -of_objects $p]; if {$net eq ""} { incr nskip; puts "B2_SKIP no net $pin"; continue }
  set nn [pn $net]; if {[info exists DONE($nn)]} continue; set DONE($nn) 1
  set d [drv $p]; if {$d eq ""} { incr nskip; puts "B2_SKIP no driver $pin"; continue }
  set dl [cloc $d]; if {$dl eq ""} { incr nskip; puts "B2_SKIP driver is a macro $nn"; continue }
  set loads {}; set xs 0.0; set ys 0.0; set ok 1
  foreach q [get_pins -quiet -of_objects $net] {
    if {[get_property $q direction] eq "output"} continue
    set xy [cloc [get_cells -of_objects $q]]; if {$xy eq ""} { set ok 0; break }
    lappend loads $q; set xs [expr {$xs + [lindex $xy 0]}]; set ys [expr {$ys + [lindex $xy 1]}]
  }
  if {!$ok || [llength $loads] == 0} { incr nskip; puts "B2_SKIP loads include a macro / no loads $nn"; continue }
  set lx [expr {$xs / [llength $loads]}]; set ly [expr {$ys / [llength $loads]}]; lassign $dl dx dy
  set span [expr {abs($lx - $dx) + abs($ly - $dy)}]
  set k [expr {$span > $SEGM ? 2 : 1}]
  set f [expr {double($k) / ($k + 1)}]
  set b [ins B4 $net $loads [snap [expr {$dx + ($lx - $dx) * $f}] [expr {$dy + ($ly - $dy) * $f}]]]; if {$b eq ""} continue
  for {set i [expr {$k - 1}]} {$i >= 1} {incr i -1} {
    set f [expr {double($i) / ($k + 1)}]; set a [inpin $b]
    set b [ins B4 [get_nets -of_objects $a] $a [snap [expr {$dx + ($lx - $dx) * $f}] [expr {$dy + ($ly - $dy) * $f}]]]; if {$b eq ""} break
  }
  if {$k == 1} { incr n1 } else { incr n2 }
  puts "B2_RP $nn span [format %.0f $span] inserted $k"
}
puts "B2_REP nets with 1 inserted $n1, nets with 2 inserted $n2, skipped $nskip"
# ---- 1b) core-driven nets: repeater right next to the core pin (3 um outside the core edge), driving all loads on the net; if the load center is far (> SEGM) add one more in the middle (same as round 5)
set nmp 0
if {[file exists /gds/eco6_mpin.txt]} {
  set fh [open /gds/eco6_mpin.txt]
  while {[gets $fh ln] >= 0} {
    set f [split $ln "|"]; if {[lindex $f 0] ne "MP" || [lindex $f end] ne "1" || [lindex $f 4] ne "out"} continue
    lassign $f - nn inst pin io px py bx by
    set mpin [lindex [get_pins -quiet "$inst/$pin"] 0]; if {$mpin eq ""} { puts "B2_SKIP core pin not found $inst/$pin"; continue }
    set net [get_nets -quiet -of_objects $mpin]; if {$net eq ""} { puts "B2_SKIP core pin has no net $inst/$pin"; continue }
    set bl [list [format %.2f $bx] [format %.2f $by]]
    set loads {}; set xs 0.0; set ys 0.0; set ok 1
    foreach q [get_pins -quiet -of_objects $net] {
      if {[get_property $q direction] eq "output"} continue
      set xy [cloc [get_cells -of_objects $q]]; if {$xy eq ""} { set ok 0; break }
      lappend loads $q; set xs [expr {$xs + [lindex $xy 0]}]; set ys [expr {$ys + [lindex $xy 1]}]
    }
    if {!$ok || [llength $loads] == 0} { puts "B2_SKIP loads of a core-driven net include a macro / no loads $nn"; continue }
    set lx [expr {$xs / [llength $loads]}]; set ly [expr {$ys / [llength $loads]}]
    set span [expr {abs($lx - $bx) + abs($ly - $by)}]
    if {$span > $SEGM} {
      set b [ins B4 $net $loads [snap [expr {($bx + $lx) / 2}] [expr {($by + $ly) / 2}]]]; if {$b eq ""} continue
      set a [inpin $b]; set b [ins B4 [get_nets -of_objects $a] $a $bl]; if {$b eq ""} continue
    } else { set b [ins B4 $net $loads $bl]; if {$b eq ""} continue }
    incr nmp; puts "B2_MP $nn $inst/$pin repeater $bl span [format %.0f $span]"
  }
  close $fh
}
puts "B2_MPN core-driven nets with repeaters inserted: $nmp"
# ---- 2) hold: insert 1 HB4xp67 before the endpoint D pin, placed next to the endpoint cell
set HP {K[3].u_r/q[638]$_DFF_P_/D}
set hp [lindex [get_pins -quiet $HP] 0]
if {$hp eq ""} { incr NERR; puts "B2_ERR hold endpoint not found $HP" } else {
  set hl [cloc [get_cells -of_objects $hp]]
  set b [ins HB [get_nets -of_objects $hp] [list $hp] [snap [lindex $hl 0] [lindex $hl 1]]]
  if {$b ne ""} { puts "B2_HOLD inserted HB4xp67 before $HP ($hl)" }
}
# ---- 3) drivers up two sizes (swapped after insertion)
set nsw 0; set nserr 0; array set SWC {}
foreach {inst ref} [array get DRV] {
  set t [target $ref 2]; if {$t eq ""} continue
  set c [lindex [get_cells -quiet $inst] 0]; if {$c eq "" || [get_property $c ref_name] ne $ref} { incr nserr; puts "B2_ERR driver to swap not found / type changed $inst"; continue }
  if {[catch {replace_cell $c [lindex [get_lib_cells */$t] 0]} e]} { incr nserr; puts "B2_ERR replace_cell $inst: $e"; continue }
  incr nsw; set k "$ref->$t"; if {[info exists SWC($k)]} { incr SWC($k) } else { set SWC($k) 1 }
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
write_db /gds/orfs/results/asap7/npu_chip/base/4_cts_eco6.odb
puts "B2_WRITTEN"
if {[catch {check_placement -verbose} e]} { puts "B2_STOP check_placement failed: $e"; exit 1 }
puts "B2_CHKPL ok"
set t0 [clock seconds]
if {[catch {est; meas /gds/eco6_after.txt} e]} { puts "B2_MEASERR $e" } else { puts "B2_MEAS [expr {[clock seconds] - $t0}] s" }
if {[catch {puts "B2_SLEWEST [nslew /gds/eco6_slew_after.txt]"}]} { puts "B2_SLEWEST ?" }
puts "B2_DONE [clock seconds]"
