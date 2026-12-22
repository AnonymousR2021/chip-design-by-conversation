read_db [lindex [lsort [glob /gds/orfs/results/asap7/gemm16x16x8/base/2_*floorplan*.odb]] end]
set blk [ord::get_db_block]; set bad {}
foreach n [$blk getNets] { set t [$n getSigType]; if {$t in {POWER GROUND} && ![string match -nocase *VDD* [$n getName]] && ![string match -nocase *VSS* [$n getName]]} { lappend bad "[$n getName]($t)" } }
set nh 0; set nl 0
foreach i [$blk getInsts] { set m [[$i getMaster] getName]; if {$m eq "TIEHIx1_ASAP7_75t_R"} { incr nh } elseif {$m eq "TIELOx1_ASAP7_75t_R"} { incr nl } }
puts "PWRNET TIEHI $nh TIELO $nl; other power / ground nets [llength $bad]: [lrange $bad 0 4]"
