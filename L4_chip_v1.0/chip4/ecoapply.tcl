set TOPUP 4
puts "E8_START [clock seconds]"
set blk [ord::get_db_block]; set u [$blk getDbUnitsPerMicron]
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc esc {s} { return [string map [list {[} {\[} {]} {\]}] $s] }
proc odbinst {name} { set b [ord::get_db_block]; foreach c [list $name [esc $name]] { set i [$b findInst $c]; if {$i ne "" && $i ne "NULL"} { return $i } }; return "" }
set n0 [llength [$blk getInsts]]
set fh [open /gds/eco_cmds.tcl]; set ok 0; set bad 0
while {[gets $fh ln] >= 0} {
  if {[string trim $ln] eq ""} continue
  if {[catch {eval $ln} e]} { incr bad; if {$bad <= 5} { puts "E8_REPLAYERR $e :: [string range $ln 0 160]" } } else { incr ok }
}
close $fh
puts "E8_REPLAY ok $ok bad $bad"
if {$bad > 0} { puts "E8_STOP replay had failures, odb not written"; exit 1 }
# the two glue FF hold endpoints: walk along the inserted eco_hold chain to the farthest one and chain TOPUP more HB4 in front of it (placed next to it)
set nt 0
foreach ep [list {K[4].u_r/q[18]$_DFF_P_/D} {K[4].u_r/q[156]$_DFF_P_/D}] {
  set cur [lindex [get_pins -quiet $ep] 0]
  if {$cur eq ""} { puts "E8_TOPUPERR not found $ep"; continue }
  set last ""
  for {set g 0} {$g < 20} {incr g} {
    set net [get_nets -quiet -of_objects $cur]; set drv ""
    foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { set drv $q } }
    if {$drv eq ""} break
    set c [pn [get_cells -of_objects $drv]]
    if {![string match eco_hold_* $c]} break
    set last $c; set cur [lindex [get_pins $c/A] 0]
  }
  if {$last eq ""} { puts "E8_TOPUPERR $ep has no eco_hold in front"; continue }
  set i [odbinst $last]; set bb [$i getBBox]
  set xy [list [format %.2f [expr {[$bb xMin] / double($u)}]] [format %.2f [expr {[$bb yMin] / double($u)}]]]
  set net [get_nets -of_objects $cur]
  for {set k 1} {$k <= $TOPUP} {incr k} {
    incr nt; set nm eco_hold_t$nt
    if {[catch {insert_buffer -buffer_cell [lindex [get_lib_cells */HB4xp67_ASAP7_75t_R] 0] -net $net -load_pins $cur -location $xy -buffer_name $nm} e]} { puts "E8_TOPUPERR $nm $e"; break }
    set cur [lindex [get_pins $nm/A] 0]
  }
  puts "E8_TOPUP $ep chain tail $last extended to $nm at $xy"
}
set ne 0; foreach i [$blk getInsts] { if {[string match eco_* [$i getName]]} { incr ne } }
puts "E8_ECOCELLS $ne (total cells $n0 -> [llength [$blk getInsts]])"
set t0 [clock seconds]
if {[catch {detailed_placement} e]} { puts "E8_STOP detailed_placement failed: $e"; exit 1 }
puts "E8_DPL [expr {[clock seconds] - $t0}] s"
# write to disk first (check_placement may also need ~400 GB; if it gets killed, the legalized result is still there and can be used directly next time)
write_db /gds/orfs/results/asap7/npu_chip/base/4_cts_eco.odb
puts "E8_WRITTEN"
if {[catch {check_placement -verbose} e]} { puts "E8_STOP check_placement failed: $e"; exit 1 }
puts "E8_CHKPL ok"
set mv {}
set fh [open /gds/eco_cmds.tcl]
while {[gets $fh ln] >= 0} {
  if {[regexp {\-location \{([\d.]+) ([\d.]+)\} -buffer_name (\S+)} $ln -> x y nm]} {
    set i [odbinst $nm]; if {$i ne ""} { set b [$i getBBox]; lappend mv [expr {abs([$b xMin] / double($u) - $x) + abs([$b yMin] / double($u) - $y)}] }
  }
}
close $fh
if {[llength $mv]} { set mv [lsort -real $mv]; puts [format "E8_MOVE %d, distance from the requested position median %.1f um, max %.1f um" [llength $mv] [lindex $mv [expr {[llength $mv] / 2}]] [lindex $mv end]] }
puts "E8_DONE [clock seconds]"
