puts "S5_START [clock seconds]"
read_spef /gds/5_2_route_rcx.spef
proc pn {p} { if {[catch {set n [get_full_name $p]}]} { set n "?" }; return $n }
proc wth {dly c th} { set w 99999; foreach q [find_timing_paths -path_delay $dly -corner $c -through $th -group_path_count 1 -endpoint_path_count 1] { set w [format %.1f [get_property $q slack]] }; return $w }
sta::redirect_file_begin /gds/eco5_slewraw.txt
report_check_types -max_slew -violators
sta::redirect_file_end
set fh [open /gds/eco5_slewraw.txt]; set V {}
while {[gets $fh ln] >= 0} { if {[regexp {^\s*(\S+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\(VIOLATED\)} $ln -> pin lim sl sk]} { lappend V [list $pin $lim $sl $sk] } }
close $fh
puts "S5_VIOL [llength $V]"
set out [open /gds/eco5_sel.txt w]; array set SEEN {}; set nn0 0
foreach v $V {
  lassign $v pin lim sl sk
  set p [lindex [get_pins -quiet $pin] 0]; if {$p eq ""} { puts "S5_SKIP not a pin $pin"; continue }
  set net [get_nets -quiet -of_objects $p]; if {$net eq ""} { puts "S5_SKIP no net $pin"; continue }
  set nn [pn $net]; if {[info exists SEEN($nn)]} continue; set SEEN($nn) 1
  set dn "-"; set dr "-"; set dp ""; set nl 0; set dmac 0; set lmac 0; set lp ""
  foreach q [get_pins -quiet -of_objects $net] {
    set qc [get_cells -of_objects $q]; set mac [expr {[get_property $qc ref_name] eq "npu_array"}]
    if {[get_property $q direction] eq "output"} { set dn [pn $qc]; set dr [get_property $qc ref_name]; set dp $q; set dmac $mac } else { incr nl; if {$mac} { set lmac 1 }; if {$lp eq ""} { set lp [pn $q] } }
  }
  if {$dp ne "" && !$dmac} { set th "[wth min bc $dp]|[wth min wc $dp]" } else { set th "99999|99999" }
  # load pin (first input pin): B1 uses it on 4_cts to find this net again (net names are not necessarily the same in another odb)
  if {$lp eq ""} { set lp $pin }
  puts $out "N|$nn|$lp|$lim|$sl|$dn|$dr|$nl|$dmac|$lmac|$th"; incr nn0
}
close $out
puts "S5_NETS $nn0"
puts "S5_DONE [clock seconds]"
