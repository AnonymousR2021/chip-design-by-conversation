set HTSS 40; set HTFF 60; set SUT 120
puts "S2_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc wsl {dly c to} { set w 99999; foreach q [find_timing_paths -path_delay $dly -corner $c -to $to -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $q slack]] }; return $w }
proc drv {pin} { set net [get_nets -quiet -of_objects $pin]; if {$net eq ""} { return "" }; foreach q [get_pins -quiet -of_objects $net] { if {[get_property $q direction] eq "output"} { return [get_cells -of_objects $q] } }; return "" }
set out [open /gds/eco3_sel.txt w]
# hold: collect endpoint names only first (path objects are freed at the next find_timing_paths)
set EP {}
foreach {c th} [list wc $HTSS bc $HTFF] {
  foreach p [find_timing_paths -path_delay min -corner $c -group_path_count 100000 -endpoint_path_count 1 -slack_max $th] {
    set e [pn [get_property $p endpoint]]; if {[lsearch -exact $EP $e] < 0} { lappend EP $e }
  }
}
set nh 0
foreach e $EP {
  set p [lindex [get_pins -quiet $e] 0]; if {$p eq ""} { puts "S2_SKIP hold is not a pin: $e"; continue }
  set d [drv $p]; set dn [expr {$d eq "" ? "-" : [pn $d]}]; set dr [expr {$d eq "" ? "-" : [get_property $d ref_name]}]
  puts $out "H|$e|[wsl min wc $p]|[wsl min bc $p]|[wsl max wc $p]|$dn|$dr"; incr nh
}
puts "S2_HOLD $nh"
# setup: endpoints with slack < SUT -> take each stage's driver cell (instance / type) from the report text of the worst path, together with the endpoint's SS setup and FF hold
close $out
set out [open /gds/eco3_sel.txt a]
set SE {}; foreach p [find_timing_paths -path_delay max -corner wc -group_path_count 100000 -endpoint_path_count 1 -slack_max $SUT] { lappend SE [pn [get_property $p endpoint]] }
set nu 0
foreach e $SE {
  set p [lindex [get_pins -quiet $e] 0]; if {$p eq ""} continue
  set su [wsl max wc $p]; set hb [wsl min bc $p]
  set txt ""
  if {[catch {sta::redirect_string_begin; report_checks -path_delay max -corner wc -to $p -fields {fanout} -digits 1; set txt [sta::redirect_string_end]}]} { catch {sta::redirect_string_end}; continue }
  foreach ln [split $txt "\n"] {
    # the line of the driver's output pin (has a fanout count): "  fanout  delay  time ^/v instance/pin (type)"
    if {[regexp {^\s+\d+\s+[-\d.]+\s+[-\d.]+\s+[\^v]\s+(\S+)/(\S+)\s+\((\S+)\)} $ln -> inst pin ref]} { puts $out "U|$inst|$ref|$e|$su|$hb"; incr nu }
  }
}
close $out
puts "S2_SETUP endpoints [llength $SE] cell lines $nu"
puts "S2_DONE [clock seconds]"
