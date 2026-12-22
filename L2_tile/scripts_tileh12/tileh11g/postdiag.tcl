# tile post-route diagnosis (read-only): (1) with the post-route SPEF, compare the clock arrival of register groups in the same corner (2) write out DEF to see which layers the clock nets actually use
if {[file exists $::env(RESULTS_DIR)/6_final.spef]} { read_spef $::env(RESULTS_DIR)/6_final.spef; puts "PARA SPEF" } else { puts "PARA no SPEF" }
set_propagated_clock [get_clocks clk]
set blk [ord::get_db_block]; array set C {}; set m [[$blk findInst u] getBBox]
foreach i [$blk getInsts] {
  if {![regexp {DFF} [[$i getMaster] getName]]} continue
  set b [$i getBBox]; set x [expr ([$b xMin]+[$b xMax])/2]; set y [expr ([$b yMin]+[$b yMax])/2]
  if {$x < [$m xMin]} { set s L } elseif {$x > [$m xMax]} { set s R } elseif {$y > [$m yMax]} { set s T } else { set s B }
  regexp {^([A-Za-z_.]+)} [$i getName] -> g; set g "$s:$g"
  if {[info exists C($g)] && $C($g) >= 2} continue
  if {[info exists C($g)]} { incr C($g) } else { set C($g) 1 }
  set pn [string map {[ ? ] ? \\ {}} "[$i getName]/D"]
  foreach c {wc bc} {
    puts "==LAT $c $g [$i getName]=="
    if {[catch {report_checks -path_delay min -corner $c -to [get_pins $pn] -format full_clock_expanded -digits 1} e]} { puts "LERR $e" }
  }
}
puts "==END=="
write_def /gds/postdiag.def
puts "DEF_OK"
