set HTSS 40; set HTFF 80; set HBSS 79.6; set HBSSMIN 92.7; set HBFF 36.7; set NMAX 10; set SUMARGIN 150; set B4SS 55
set SUT 150; set HOLDG 100; set HOLDGS 60; set BUFSS 75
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
