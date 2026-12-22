set NADD [list {K[4].u_r/q[18]$_DFF_P_/D} 5 {K[4].u_r/q[156]$_DFF_P_/D} 4]
puts "E10_START [clock seconds]"
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]; set n0 [llength [$blk getInsts]]
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc esc {s} { return [string map [list {[} {\[} {]} {\]}] $s] }
proc odbinst {name} { set b [ord::get_db_block]; foreach c [list $name [esc $name]] { set i [$b findInst $c]; if {$i ne "" && $i ne "NULL"} { return $i } }; return "" }
proc drv {pin} {
  # driver cell object of the net a pin is on (none / a port -> "")
  set net [get_nets -quiet -of_objects $pin]; if {$net eq ""} { return "" }
  foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { return [get_cells -of_objects $q] } }
  return ""
}
proc inpin {cell} { foreach q [get_pins -quiet -of_objects $cell] { if {[get_property $q direction] eq "input"} { return $q } }; return "" }
proc xy {cell} { global u; set i [odbinst [pn $cell]]; if {$i eq ""} { return "" }; set b [$i getBBox]; return [list [format %.2f [expr {[$b xMin] / double($u)}]] [format %.2f [expr {[$b yMin] / double($u)}]]] }
proc ref {cell} { return [get_property $cell ref_name] }
set lc_hb [lindex [get_lib_cells */HB4xp67_ASAP7_75t_R] 0]; set lc_bf [lindex [get_lib_cells */BUFx5_ASAP7_75t_R] 0]
set nid 0; set nerr 0
# ---- hold: walk to the front of the HB chain and chain more at its input ----
foreach {ep n} $NADD {
  set p [lindex [get_pins -quiet $ep] 0]; if {$p eq ""} { puts "E10_ERR not found $ep"; incr nerr; continue }
  set added 0
  for {set k 0} {$k < $n} {incr k} {
    set cur $p; set first ""
    for {set g 0} {$g < 30} {incr g} { set c [drv $cur]; if {$c eq "" || ![string match HB* [ref $c]]} break; set first $c; set cur [inpin $c] }
    if {$first eq ""} { puts "E10_ERR $ep has no HB in front"; incr nerr; break }
    set a [inpin $first]; set loc [xy $first]; set net [get_nets -of_objects $a]
    incr nid
    if {[catch {insert_buffer -buffer_cell $lc_hb -net $net -load_pins $a -location $loc -buffer_name ecofix_h$nid} e]} { puts "E10_ERR $ep inserting #[expr {$k + 1}]: $e"; incr nerr; break }
    incr added
  }
  set cur $p; set nh 0; for {set g 0} {$g < 30} {incr g} { set c [drv $cur]; if {$c eq "" || ![string match HB* [ref $c]]} break; incr nh; set cur [inpin $c] }
  puts "E10_HOLD {$ep} added $added, now $nh HB chained in front"
}
# ---- slew: commands in eco_cmds following eco_slew -> find their previous stage (one stage back from that command's receiving pin) ----
set fh [open /gds/eco_cmds.tcl]; array set LOADOF {}; set CH {}
while {[gets $fh ln] >= 0} {
  if {[regexp {get_pins \{\{([^\}]+)\}\}\] -location \{[\d.]+ [\d.]+\} -buffer_name (eco_slew_\d+)} $ln -> ld nm]} { set LOADOF($nm) $ld }
  if {[regexp {get_pins (eco_slew_\d+)/A\] -location \{([\d.]+) ([\d.]+)\} -buffer_name (eco_slew_\d+)} $ln -> prev x y nm]} { lappend CH [list $prev $x $y $nm] }
}
close $fh
puts "E10_SLEWCHAIN [llength $CH]"
foreach c $CH {
  lassign $c prev x y nm
  if {![info exists LOADOF($prev)]} { puts "E10_ERR $nm: receiving pin of $prev not found"; incr nerr; continue }
  set p [lindex [get_pins -quiet $LOADOF($prev)] 0]; set b [expr {$p eq "" ? "" : [drv $p]}]
  if {$b eq "" || [ref $b] ne "BUFx5_ASAP7_75t_R" || [string first eco_slew [pn $b]] < 0} { puts "E10_ERR $nm: driver of $LOADOF($prev) is not an eco_slew BUFx5 ([expr {$b eq "" ? "none" : [pn $b]}])"; incr nerr; continue }
  set a [inpin $b]; set net [get_nets -of_objects $a]; incr nid
  if {[catch {insert_buffer -buffer_cell $lc_bf -net $net -load_pins $a -location [list $x $y] -buffer_name ecofix_s$nid} e]} { puts "E10_ERR $nm: $e"; incr nerr; continue }
  set b2 [drv $a]; puts "E10_SLEW $LOADOF($prev): [expr {$b2 eq "" ? "?" : [ref $b2]}] added in front of [pn $b] at $x $y"
}
puts "E10_ADDED [expr {[llength [$blk getInsts]] - $n0}] (cells $n0 -> [llength [$blk getInsts]]) errors $nerr"
if {$nerr > 0} { puts "E10_STOP errors present, odb not written"; exit 1 }
set t0 [clock seconds]
if {[catch {detailed_placement} e]} { puts "E10_STOP detailed_placement failed: $e"; exit 1 }
puts "E10_DPL [expr {[clock seconds] - $t0}] s"
write_db /gds/orfs/results/asap7/npu_chip/base/4_cts_fix.odb
puts "E10_WRITTEN"
if {[catch {check_placement -verbose} e]} { puts "E10_STOP check_placement failed: $e"; exit 1 }
puts "E10_CHKPL ok"
puts "E10_DONE [clock seconds]"
