# tile h2 clock-tree diagnosis: full clock paths of the earliest / latest two chain registers + count of chain registers per region (left / right / top / bottom channel)
source $::env(PLATFORM_DIR)/setRC.tcl
if {[file exists /gds/clkrc.tcl]} { source /gds/clkrc.tcl }
estimate_parasitics -placement
set_propagated_clock [get_clocks clk]
set blk [ord::get_db_block]; set u [expr double([[[ord::get_db] getTech] getDbUnitsPerMicron])]
set m [[$blk findInst u] getBBox]
set mx0 [expr [$m xMin]/$u]; set mx1 [expr [$m xMax]/$u]; set my0 [expr [$m yMin]/$u]; set my1 [expr [$m yMax]/$u]
array set N {}
foreach i [$blk getInsts] {
  if {![regexp {DFF} [[$i getMaster] getName]]} continue
  set b [$i getBBox]; set x [expr ([$b xMin]+[$b xMax])/2.0/$u]; set y [expr ([$b yMin]+[$b yMax])/2.0/$u]
  if {$x < $mx0} { set r left } elseif {$x > $mx1} { set r right } elseif {$y < $my0} { set r bottom } elseif {$y > $my1} { set r top } else { set r in_macro? }
  regexp {^([A-Za-z_.]+)} [$i getName] -> g
  if {[info exists N($r,$g)]} { incr N($r,$g) } else { set N($r,$g) 1 }
}
foreach k [lsort [array names N]] { puts "REGION $k $N($k)" }
set ck [[$blk findBTerm clk] getBPins]; set cb [[lindex $ck 0] getBBox]
puts "CLKPIN [expr ([$cb xMin]+[$cb xMax])/2.0/$u] [expr ([$cb yMin]+[$cb yMax])/2.0/$u]  macro $mx0 $my0 $mx1 $my1"
foreach p {{DREP.u_dm/q[234]$_DFF_P_} {u_dq/q[1194]$_DFF_P_}} {
  set i [$blk findInst $p]
  if {$i ne "NULL" && $i ne ""} { set b [$i getBBox]; puts "==PATH $p  location [expr [$b xMin]/$u] [expr [$b yMin]/$u]==" } else { puts "==PATH $p (instance not found)==" }
  set pp [string map {[ ? ] ?} $p]   ;# replace square brackets with the ? wildcard so they are not taken as a character set
  if {[catch {report_checks -path_delay min -to [get_pins "$pp/D"] -format full_clock_expanded -fields {cap fanout} -digits 1} e]} { puts "RCERR $e" }
}
puts "==END=="
