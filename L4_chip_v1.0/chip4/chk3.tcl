puts "C3_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
proc nv {dly c th} { return [llength [find_timing_paths -path_delay $dly -corner $c -group_path_count 100000 -endpoint_path_count 1 -slack_max $th]] }
# 3) endpoints with tight margin
foreach {dly c th} {max wc 10 max wc 30 max wc 50 max wc 100 max bc 50 min wc 30 min bc 0 min bc 30 min bc 50} { puts "C3_N $dly $c < $th : [nv $dly $c $th]" }
# 4) tools
puts "C3_CMD replace_cell [expr {[llength [info commands replace_cell]] ? "yes" : "no"}]"
puts "C3_HELP_BEGIN"; catch {help replace_cell}; puts "C3_HELP_END"
foreach lib [[ord::get_db] getLibs] { foreach m [$lib getMasters] { set n [$m getName]
  if {[regexp {^(DFFHQN|DFFHQ|DFFLQN|INVx|BUFx|AND2x|OR2x|NAND2x|NOR2x|AO21x|OA21x|XOR2x|XNOR2x)} $n]} { puts "C3_CELL $n [expr {[$m getWidth]/1000.0}]" } } }
# 1) FF hold violating paths (collect endpoint names first)
set EP {}; foreach p [find_timing_paths -path_delay min -corner bc -group_path_count 100 -endpoint_path_count 1 -slack_max 0.0] { lappend EP [get_full_name [get_property $p endpoint]] }
foreach e $EP { puts "C3_PATH_BEGIN hold bc $e"; catch {report_checks -path_delay min -corner bc -to [get_pins $e] -fields {slew cap fanout} -digits 1}; puts "C3_PATH_END" }
# 2) worst 8 setup endpoints
set EP {}; foreach p [find_timing_paths -path_delay max -corner wc -group_path_count 8 -endpoint_path_count 1] { lappend EP [get_full_name [get_property $p endpoint]] }
foreach e $EP { puts "C3_PATH_BEGIN setup wc $e"; catch {report_checks -path_delay max -corner wc -to [get_pins $e] -fields {slew cap fanout} -digits 1}; puts "C3_PATH_END" }
puts "C3_DONE [clock seconds]"
