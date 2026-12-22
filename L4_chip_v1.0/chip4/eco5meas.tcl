proc meas {f} {
  set fh [open $f w]
  foreach {dly c lim} {max wc 400 min bc 300 min wc 300} {
    foreach p [find_timing_paths -path_delay $dly -corner $c -group_path_count 300000 -endpoint_path_count 1 -slack_max $lim] {
      puts $fh "$dly|$c|[get_full_name [get_property $p endpoint]]|[format %.1f [get_property $p slack]]"
    }
  }
  close $fh
}
proc nslew {f} {
  sta::redirect_file_begin $f; report_check_types -max_slew -violators; sta::redirect_file_end
  set n 0; set fh [open $f]; while {[gets $fh l] >= 0} { if {[string match *VIOLATED* $l]} { incr n } }; close $fh; return $n
}
proc est {} {
  set done 0
  if {[info exists ::env(SET_RC_TCL)] && [file exists $::env(SET_RC_TCL)]} { source $::env(SET_RC_TCL); set done 1 }
  if {!$done && [info exists ::env(PLATFORM_DIR)] && [file exists $::env(PLATFORM_DIR)/setRC.tcl]} { source $::env(PLATFORM_DIR)/setRC.tcl; set done 1 }
  puts "EST_RC $done"
  estimate_parasitics -placement
}
