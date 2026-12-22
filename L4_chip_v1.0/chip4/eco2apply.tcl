set HTSS 40; set HTFF 30; set HBSS 90; set HBFF 8; set NMAX 6; set SUMARGIN 150; set SEG 70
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
