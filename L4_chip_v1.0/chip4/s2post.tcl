# s2post.tcl -- after ORFS 3_3 global placement (POST_GLOBAL_PLACE_TCL). v2 (12-10).
# the per-core glue cells fixed (FIRM) by s2pre.tcl are set back to PLACED so 3_4 / 3_5 handle them normally. Only the cells that were fixed are counted
# (lesson from 36724256: repeaters newly inserted by timing-driven GPL also carry K[k].u_s2 in their names, and mixing them into the statistics skews the mean y).
# Prints "S2POST core k group: n, y a ~ b, mean c um" and "S2POST_DONE".
set blk [ord::get_db_block]
set u [expr {double([[[ord::get_db] getTech] getDbUnitsPerMicron])}]
array set N {}; array set MN {}; array set MX {}; array set SY {}
set nf 0
foreach i [$blk getInsts] {
  if {[$i getPlacementStatus] ne "FIRM"} continue
  if {[[$i getMaster] getType] ne "CORE"} continue
  if {[regexp {K\\?\[(\d+)\\?\]\.(?:[A-Z]+\.)*(u_s2|u_loc|u_r|u_cr|u_m|u_cm)/} [$i getName] -> k g]} {
  } elseif {![regexp {K\\?\[} [$i getName]] && [string match "*DFF*" [[$i getMaster] getName]]} { set k -1; set g MID } else { continue }
  $i setPlacementStatus PLACED; incr nf
  set key "$k $g"; set y [expr {[lindex [$i getLocation] 1] / $u}]
  if {[info exists N($key)]} { incr N($key); set SY($key) [expr {$SY($key) + $y}]; set MN($key) [expr {min($MN($key), $y)}]; set MX($key) [expr {max($MX($key), $y)}] } else { set N($key) 1; set SY($key) $y; set MN($key) $y; set MX($key) $y }
}
foreach key [lsort -dictionary [array names N]] { lassign $key k g; puts [format "S2POST core %d %s: %d, y %.1f ~ %.1f, mean %.1f um" $k $g $N($key) $MN($key) $MX($key) [expr {$SY($key) / $N($key)}]] }
puts "S2POST_DONE set back to PLACED $nf"
