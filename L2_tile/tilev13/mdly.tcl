# tile v9: chain a delay into the hard-block clk branch (industry practice: add insertion delay to a macro's clock branch) so the chain registers' clocks fall within the window given by the hard-block port checks
#   (registers are about 1.34 ~ 1.85 ns later than the hard-block clk pin, SS). After clktrunk moved the registers onto clk_L / R / T / B, CTS no longer balances between the hard block and the registers,
#   so the hard-block clk pin stays at ~66 ps (SS) and the registers at ~2.6 ns -> internal setup -942 / hard block to register hold also poor.
#   macro_clk_delay n cell: chain n cells next to the hard-block clk pin (in the bottom channel), placed in rows of 20.
proc macro_clk_delay {n cell} {
  set db [ord::get_db]; set blk [ord::get_db_block]; set u [expr {double([[$db getTech] getDbUnitsPerMicron])}]
  if {$n <= 0} { puts "MDLY 0 stages (none added)"; return }
  set m [$db findMaster $cell]; if {$m eq "NULL"} { puts "MDLY_FAIL no $cell"; return }
  set ui [$blk findInst u]; set mit [$ui findITerm clk]; set src [$mit getNet]
  set b [$mit getBBox]; set px [expr {([$b xMin] + [$b xMax]) / 2}]
  set py0 [expr {[[$ui getBBox] yMin] - int(6.0 * $u)}]
  set pin_a ""; set pin_y ""
  foreach mt [$m getMTerms] { if {[$mt getIoType] eq "INPUT" && [$mt getSigType] eq "SIGNAL"} { set pin_a [$mt getName] }; if {[$mt getIoType] eq "OUTPUT"} { set pin_y [$mt getName] } }
  $mit disconnect
  for {set k 0} {$k < $n} {incr k} {
    set i [odb::dbInst_create $blk $m "cmdly_$k"]
    $i setLocation [expr {$px - int(6.0 * $u) + ($k % 20) * int(0.6 * $u)}] [expr {$py0 - ($k / 20) * int(0.54 * $u)}]
    $i setPlacementStatus PLACED
    [$i findITerm $pin_a] connect $src
    set nn [odb::dbNet_create $blk "cmdly_n$k"]; $nn setSigType CLOCK; [$i findITerm $pin_y] connect $nn; set src $nn
  }
  $mit connect $src
  puts "MDLY $n stages $cell, next to the hard-block clk pin ([expr {$px / $u}], [expr {$py0 / $u}]) um"
}
