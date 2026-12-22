# gdiag.tcl (12-13, gate 5 diagnosis; read-only, does not change the design)
#   Cause: 37081383 gate 5 glue s3 -> core SS setup -349 / SS hold -283 / FF setup -287 / FF hold +295,
#   which cannot be explained by the per-pin setup / hold of the core .lib (one pin in one corner cannot be this negative for both setup and hold) -> look at the worst path per core, per pin, per corner.
#   Run in the grtchk hook (global-route parasitics, same session as gate 5):
#     GDIAG COMP  k rise n fall n other n | sample names           (flip-flop kinds in each core's u_s2; to check why the duty-cycle check is "none")
#     GDIAG CORE  corner check k endpoints worst endpoint start               (glue s3 -> core, per core)
#     GDIAG PIN   corner check k pin_group count worst                      (by pin group of the core, per core)
#     GDIAG CLK   corner check k launch_edge capture_edge launch_clock_arrival capture_clock_arrival slack lib_check CRPR  (read from the full clock report of each core's worst path)
#     GDIAG DCD   corner k fall_insertion rise_insertion difference                  (one rising-edge + one falling-edge flip-flop in the same core's u_s2)
#     GDIAG_REP name ... GDIAG_REP_END                          (full clock-expansion reports of a few worst paths)
#   Every section is wrapped in catch: errors only print GDIAG_ERR and do not affect 5_1 writing the odb.

proc gd_rep {args} {
  # text of report_checks: first try sta::redirect_string, otherwise a file
  set s ""
  if {![catch {sta::redirect_string_begin; report_checks {*}$args; set s [sta::redirect_string_end]} e]} { return $s }
  catch {sta::redirect_string_end}
  set f /gds/gdiag_tmp.txt
  if {[catch {sta::redirect_file_begin $f; report_checks {*}$args; sta::redirect_file_end} e2]} {
    catch {sta::redirect_file_end}; return "GD_REPERR $e / $e2"
  }
  set fh [open $f]; set s [read $fh]; close $fh
  return $s
}

# read from one full clock-expansion report: launch / capture edge times, clock pin arrival at the start point (launch part), clock pin arrival at the end point (capture part), slack, lib check value, CRPR
proc gd_parse {txt} {
  set sp ""; set ep ""; set edges {}; set la ""; set ca ""; set slack ""; set lib ""; set crpr 0.0
  set sec 0
  foreach ln [split $txt "\n"] {
    if {[regexp {^Startpoint: (\S+)} $ln -> x]} { set sp $x; continue }
    if {[regexp {^Endpoint: (\S+)} $ln -> x]} { set ep $x; continue }
    if {[regexp {^\s*(-?[0-9.]+)\s+(-?[0-9.]+)\s+clock \S+ \((rise|fall) edge\)} $ln -> d t rf]} { lappend edges $t; continue }
    if {[regexp {data arrival time} $ln]} { set sec 1; continue }
    if {[regexp {^\s*(-?[0-9.]+)\s+(-?[0-9.]+)\s+clock reconvergence pessimism} $ln -> d t]} { set crpr $d; continue }
    if {[regexp {^\s*(-?[0-9.]+)\s+(-?[0-9.]+)\s+library (setup|hold) time} $ln -> d t]} { set lib $d; continue }
    if {[regexp {^\s*(-?[0-9.]+)\s+slack \(} $ln -> x]} { set slack $x; continue }
    if {[regexp {^\s*(-?[0-9.]+)\s+(-?[0-9.]+)\s+[v^]\s+(\S+)} $ln -> d t pn]} {
      if {$sec == 0 && $la eq "" && ($pn eq "$sp/CLK" || $pn eq "$sp/clk")} { set la $t }
      if {$sec == 1 && $ca eq "" && ($pn eq "$ep/CLK" || $pn eq "$ep/clk")} { set ca $t }
    }
  }
  set le [lindex $edges 0]; set ce [lindex $edges 1]
  foreach v {le ce la ca slack lib} { if {[set $v] eq ""} { set $v none } }
  return [list $sp $ep $le $ce $la $ca $slack $lib $crpr]
}

proc gd_grp {pn} {
  set b [lindex [split $pn /] end]
  regsub {\\?\[[0-9]+\\?\]$} $b {} b
  return $b
}

# glue s3 -> core: per core per corner per check, the worst per pin (summarized by pin group) + worst per core
proc gd_i2c {tag CC S2name} {
  upvar 1 $S2name S2
  set worst {}
  foreach c {wc bc} {
    foreach chk {max min} {
      set wk ""; set ws ""
      for {set k 0} {$k < [llength $CC]} {incr k} {
        if {[catch {
          set ps [find_timing_paths -path_delay $chk -corner $c -from $S2($k) -to [lindex $CC $k] -group_path_count 5000 -endpoint_path_count 1]
          array unset G; set n 0; set m ""; set mep ""; set msp ""
          foreach p $ps {
            set s [get_property $p slack]; set epn [get_full_name [get_property $p endpoint]]
            set g [gd_grp $epn]; incr n
            if {![info exists G($g)]} { set G($g) [list 0 $s] }
            lassign $G($g) gn gm; incr gn; if {$s < $gm} { set gm $s }; set G($g) [list $gn $gm]
            if {$m eq "" || $s < $m} { set m $s; set mep $epn; set msp [get_full_name [get_property $p startpoint]] }
          }
          if {$m eq ""} { set m none }
          puts "$tag CORE $c $chk $k $n $m $mep $msp"
          foreach g [lsort [array names G]] { lassign $G($g) gn gm; puts "$tag PIN $c $chk $k $g $gn $gm" }
          if {$m ne "none" && ($ws eq "" || $m < $ws)} { set ws $m; set wk $k }
        } e]} { puts "${tag}_ERR i2c $c $chk $k: $e" }
        # clocks of the worst path per core (launch / capture clock arrival)
        if {[catch {
          set t [gd_rep -path_delay $chk -corner $c -from $S2($k) -to [lindex $CC $k] -format full_clock_expanded -digits 1]
          if {[string match "GD_REPERR*" $t]} { puts "${tag}_ERR rep i2c $c $chk $k: $t" } else {
            lassign [gd_parse $t] sp ep le ce la ca sl lib crpr
            puts "$tag CLK $c $chk $k $le $ce $la $ca $sl $lib $crpr $sp $ep"
          }
        } e]} { puts "${tag}_ERR clk $c $chk $k: $e" }
      }
      lappend worst [list $c $chk $wk]
    }
  }
  return $worst
}

proc gdiag {tag} {
  puts "${tag}_BEGIN"
  # same grouping as tchk (cores / u_s2 per core / all glue flip-flops)
  set CO {}; foreach i [[ord::get_db_block] getInsts] { if {[[$i getMaster] getName] eq "npu_array"} { regexp {K\\?\[(\d+)\\?\]} [$i getName] -> k; lappend CO [list $k [$i getName]] } }
  set CC {}; foreach c [lsort -integer -index 0 $CO] { lappend CC [get_cells [lindex $c 1]] }
  array set S2 {}; set ALLG {}
  foreach c [all_registers -cells] {
    if {[get_property $c ref_name] eq "npu_array"} continue
    set fn [get_full_name $c]; lappend ALLG $c
    if {[regexp {K\\?\[(\d+)\\?\]\.} $fn -> k] && [regexp {\.u_s2/} $fn]} { lappend S2($k) $c }
  }
  puts "$tag GROUPS cores [llength $CC] glue [llength $ALLG] u_s2 [lmap k [lsort -integer [array names S2]] {llength $S2($k)}]"
  # 1) flip-flop kinds in each core's u_s2
  set PR {}; set NR {}
  for {set k 0} {$k < [llength $CC]} {incr k} {
    if {[catch {
      set np 0; set nn 0; set no 0; set sp {}; set sn {}; set so {}; set pr ""; set nr ""
      foreach r $S2($k) {
        set rn [get_property $r ref_name]; set fn [get_full_name $r]
        if {[string match "DFFH*" $rn]} { incr np; if {[llength $sp] < 2} { lappend sp "$fn=$rn" }; if {$pr eq ""} { set pr $r } } elseif {[string match "DFFL*" $rn]} { incr nn; if {[llength $sn] < 2} { lappend sn "$fn=$rn" }; if {$nr eq ""} { set nr $r } } else { incr no; if {[llength $so] < 2} { lappend so "$fn=$rn" } }
      }
      lappend PR $pr; lappend NR $nr
      puts "$tag COMP $k rise $np fall $nn other $no | [join [concat $sp $sn $so] { }]"
    } e]} { puts "${tag}_ERR comp $k: $e"; lappend PR ""; lappend NR "" }
  }
  # 2) glue s3 -> core
  set worst {}
  if {[catch {set worst [gd_i2c $tag $CC S2]} e]} { puts "${tag}_ERR gd_i2c: $e" }
  # 3) duty-cycle distortion: clock pin arrival of one rising-edge + one falling-edge flip-flop in the same core (read from the full clock report)
  foreach c {wc bc} {
    for {set k 0} {$k < [llength $CC]} {incr k} {
      if {[catch {
        set pr [lindex $PR $k]; set nr [lindex $NR $k]
        # (no continue inside catch: it would be treated as an error)
        if {$pr eq "" || $nr eq ""} { puts "$tag DCD $c $k none none none no rising-edge or falling-edge flip-flop" } else {
          lassign [gd_parse [gd_rep -path_delay max -corner $c -from $pr -format full_clock_expanded -digits 1]] - - lep - lap
          lassign [gd_parse [gd_rep -path_delay max -corner $c -from $nr -format full_clock_expanded -digits 1]] - - len - lan
          if {"none" in [list $lep $lap $len $lan]} { puts "$tag DCD $c $k none none none not readable (rise $lep/$lap fall $len/$lan)" } else {
            set ifa [expr {$lan - $len}]; set ira [expr {$lap - $lep}]
            puts [format "%s DCD %s %d %.1f %.1f %.1f" $tag $c $k $ifa $ira [expr {$ifa - $ira}]]
          }
        }
      } e]} { puts "${tag}_ERR dcd $c $k: $e" }
    }
  }
  # 4) full reports: for each (corner, check) the worst core of glue s3 -> core; glue <-> glue SS setup / SS hold / FF hold
  foreach w $worst {
    lassign $w c chk k
    if {$k eq ""} continue
    if {[catch {
      puts "${tag}_REP i2c_${c}_${chk}_K$k"
      puts [gd_rep -path_delay $chk -corner $c -from $S2($k) -to [lindex $CC $k] -format full_clock_expanded -digits 1]
      puts "${tag}_REP_END"
    } e]} { puts "${tag}_ERR rep i2c $c $chk $k: $e" }
  }
  foreach {c chk} {wc max wc min bc min} {
    if {[catch {
      puts "${tag}_REP g2g_${c}_${chk}"
      puts [gd_rep -path_delay $chk -corner $c -from $ALLG -to $ALLG -format full_clock_expanded -digits 1]
      puts "${tag}_REP_END"
    } e]} { puts "${tag}_ERR rep g2g $c $chk: $e" }
  }
  puts "${tag}_DONE"
}
