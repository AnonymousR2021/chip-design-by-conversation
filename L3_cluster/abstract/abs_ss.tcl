read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_AO_RVT_SS_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_INVBUF_RVT_SS_nldm_220122.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_OA_RVT_SS_nldm_211120.lib.gz
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SEQ_RVT_SS_nldm_220123.lib
read_liberty /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM/asap7sc7p5t_SIMPLE_RVT_SS_nldm_211120.lib.gz
read_liberty /gds/macro/npu_tile_ss.lib
read_db /gds/orfs/results/asap7/npu_clu/base/6_final.odb
create_clock -name clk -period 1429 [get_ports clk]
read_spef /gds/orfs/results/asap7/npu_clu/base/6_final.spef
set_propagated_clock [all_clocks]
puts "LOAD_OK"
if {[catch {write_abstract_lef -bloat_occupied_layers /out/npu_array.lef} e]} {
  puts "LEF_BLOAT_FAIL: $e"
  if {[catch {write_abstract_lef /out/npu_array.lef} e2]} { puts "LEF_FAIL: $e2" } else { puts "LEF_OK (plain)" }
} else { puts "LEF_OK (bloat_occupied_layers)" }
set blk [ord::get_db_block]; set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
set d [$blk getDieArea]; set dx0 [expr {[$d xMin]/$u}]; set dy0 [expr {[$d yMin]/$u}]; set dx1 [expr {[$d xMax]/$u}]; set dy1 [expr {[$d yMax]/$u}]
puts "DIE [format %.3f [expr {$dx1-$dx0}]] x [format %.3f [expr {$dy1-$dy0}]] um"
set nsig 0
foreach t [$blk getBTerms] {
  set st [$t getSigType]
  if {$st eq "POWER" || $st eq "GROUND"} {
    set L {}; array unset XS; array set XS {}
    foreach bp [$t getBPins] { foreach b [$bp getBoxes] {
      set ln [[$b getTechLayer] getName]; lappend L $ln
      if {$ln eq "M9"} { set xc [format %.3f [expr {([$b xMin]+[$b xMax])/2.0/$u}]]
        set y0 [expr {[$b yMin]/$u}]; set y1 [expr {[$b yMax]/$u}]
        if {[info exists XS($xc)]} { set XS($xc) [list [expr {min([lindex $XS($xc) 0],$y0)}] [expr {max([lindex $XS($xc) 1],$y1)}]] } else { set XS($xc) [list $y0 $y1] } } } }
    set cnt {}; foreach l [lsort -unique $L] { lappend cnt "$l x[llength [lsearch -all $L $l]]" }
    puts "PWRPIN [$t getName] $st [join $cnt {, }]"
    set n [array size XS]
    if {$n} { set b0 1e9; set b1 -1e9; set t0 1e9; set t1 -1e9; set xs [lsort -real [array names XS]]
      foreach x $xs { set y0 [lindex $XS($x) 0]; set y1 [lindex $XS($x) 1]; set b0 [expr {min($b0,$y0)}]; set b1 [expr {max($b1,$y0)}]; set t0 [expr {min($t0,$y1)}]; set t1 [expr {max($t1,$y1)}] }
      puts "PWRM9 [$t getName] stripes $n  x [lindex $xs 0] ~ [lindex $xs end]  bottom end y [format %.3f $b0] ~ [format %.3f $b1]  top end y [format %.3f $t0] ~ [format %.3f $t1]  (die y $dy0 ~ $dy1)" }
    continue
  }
  incr nsig
  set bp [lindex [$t getBPins] 0]; set b [lindex [$bp getBoxes] 0]
  set ln [[$b getTechLayer] getName]; set x0 [expr {[$b xMin]/$u}]; set x1 [expr {[$b xMax]/$u}]; set y0 [expr {[$b yMin]/$u}]; set y1 [expr {[$b yMax]/$u}]
  if {$x0 <= $dx0 + 1} { set e left } elseif {$x1 >= $dx1 - 1} { set e right } elseif {$y0 <= $dy0 + 1} { set e bottom } elseif {$y1 >= $dy1 - 1} { set e top } else { set e inside }
  set k "$e $ln"; if {[info exists SIG($k)]} { incr SIG($k) } else { set SIG($k) 1 }
  set p [expr {$e eq "left" || $e eq "right" ? ($y0+$y1)/2 : ($x0+$x1)/2}]
  if {![info exists SR($e)]} { set SR($e) [list $p $p] } else { set SR($e) [list [expr {min([lindex $SR($e) 0],$p)}] [expr {max([lindex $SR($e) 1],$p)}]] }
}
puts "NSIG $nsig"
foreach k [lsort [array names SIG]] { puts "SIG $k $SIG($k)" }
foreach e [lsort [array names SR]] { puts "SIGRANGE $e [format %.1f [lindex $SR($e) 0]] ~ [format %.1f [lindex $SR($e) 1]]" }
if {[catch {write_timing_model -library_name npu_array_ss -cell_name npu_array /out/npu_array_ss.lib} e]} { puts "LIB_FAIL: $e" } else { puts "LIB_OK" }
puts "==END=="
