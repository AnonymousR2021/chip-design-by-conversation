set ::env(CHIPTRUNK_NODPL) 1
source /gds/chiptrunk.tcl
# output net names of the trunk cells should still be the ones chiptrunk gave (those cloned by repair_clock_inverters get new nets)
proc trunkchk {tag} {
  set blk [ord::get_db_block]; set n 0; set bad 0; set ex {}
  foreach i [$blk getInsts] {
    set nm [$i getName]
    if {![regexp {^[cg]trunk} $nm]} continue
    incr n
    set o ""; foreach it [$i getITerms] { if {[$it isOutputSignal]} { set o [$it getNet]; break } }
    if {$o eq "" || $o eq "NULL"} { incr bad; if {[llength $ex] < 5} { lappend ex "$nm:no_output_net" }; continue }
    set on [$o getName]
    if {[regexp {^gtrunk_L(\d|M)$} $nm -> g]} { set want "clk_G$g" } elseif {[regexp {^ctrunk_t(\d+)$} $nm -> k]} { set want "clk_T$k" } else { set want "${nm}_n" }
    if {$on ne $want} { incr bad; if {[llength $ex] < 5} { lappend ex "$nm->$on" } }
  }
  puts "TRUNKCHK $tag: trunk cells $n, wrong output net names $bad [join $ex { }]"
}
set blk [ord::get_db_block]
set n0 [llength [$blk getInsts]]
repair_clock_inverters
set n1 [llength [$blk getInsts]]
puts "CTTEST_RCI cell count $n0 -> $n1"
trunkchk after_RCI
set miss {}
foreach g {0 1 2 3 4 5 6 7 M} { if {[$blk findNet clk_G$g] eq "NULL"} { lappend miss clk_G$g } }
for {set k 0} {$k < 8} {incr k} { if {[$blk findNet clk_T$k] eq "NULL"} { lappend miss clk_T$k } }
puts "CTTEST_NETS missing [llength $miss] [join $miss { }]"
catch {set_dont_use $::env(DONT_USE_CELLS)}
if {[catch {clock_tree_synthesis {*}$::env(CTS_ARGS)} e]} { puts "CTTEST_CTS_FAIL $e" } else { puts "CTTEST_CTS_DONE cell count $n1 -> [llength [$blk getInsts]]" }
trunkchk after_CTS_report_only
exit
