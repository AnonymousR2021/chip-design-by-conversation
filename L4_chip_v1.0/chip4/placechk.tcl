read_db /gds/orfs/results/asap7/npu_chip/base/3_place.odb
set blk [ord::get_db_block]; set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
array set N {}; array set SY {}; array set MX {}; array set YN {}; array set YX {}
foreach i [$blk getInsts] {
  set m [$i getMaster]; if {[$m getType] ne "CORE"} continue
  set n [$i getName]
  if {[regexp {K\\?\[(\d+)\\?\]\.(?:[A-Z]+\.)*u_(s2|loc|r|cr|m|cm)/} $n -> k gg]} { set g "${gg}_$k" } elseif {[regexp {^s1_} $n]} { set g s1 } else { continue }
  if {![string match *DFF* [$m getName]]} continue
  lassign [$i getLocation] x y
  if {[info exists N($g)]} { incr N($g); set SY($g) [expr {$SY($g) + $y}]; set MX($g) [expr {max($MX($g), $x)}]; set YN($g) [expr {min($YN($g), $y)}]; set YX($g) [expr {max($YX($g), $y)}] } else { set N($g) 1; set SY($g) $y; set MX($g) $x; set YN($g) $y; set YX($g) $y }
}
foreach g [lsort [array names N]] { puts "GLUEPOS $g $N($g) flip-flops, mean y [format %.1f [expr {$SY($g) / $N($g) / $u}]] um, y [format %.1f [expr {$YN($g) / $u}]] ~ [format %.1f [expr {$YX($g) / $u}]], max x [format %.1f [expr {$MX($g) / $u}]] um" }
# chip I/O (placed by 3_2 place_pins per io_pins.tcl): x / y / layer of each pin
set d [$blk getDieArea]
foreach t [$blk getBTerms] { if {[$t getSigType] eq "POWER" || [$t getSigType] eq "GROUND"} continue
  set bp [lindex [$t getBPins] 0]
  if {$bp eq "" || [llength [$bp getBoxes]] == 0} { puts "IOP [$t getName] NONE"; continue }
  set b [lindex [$bp getBoxes] 0]
  puts "IOP [$t getName] [expr {([$b xMin] - [$d xMin]) / $u}] [expr {([$b yMin] + [$b yMax]) / 2.0 / $u}] [[$b getTechLayer] getName]" }
