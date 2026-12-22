# the 8 cores ordered by K[k] (numeric sort); core k at (302.400, 43.200 + k x 1002.240), R0, fixed. All coordinates are integer multiples of 8.64 (and of 0.048, so place_macro will not move them)
set T {}
foreach i [[ord::get_db_block] getInsts] { if {[[$i getMaster] getName] eq "npu_array"} { regexp {K\\?\[(\d+)\\?\]} [$i getName] -> k; lappend T [list $k [$i getName]] } }
set T [lsort -integer -index 0 $T]
if {[llength $T] != 8} { puts "MACROPLACE_FAIL [llength $T] core instances"; error "core instance count is not 8" }
foreach t $T { lassign $t k n; place_macro -macro_name $n -location [list 302.400 [expr {43.200 + $k * 1002.240}]] -orientation R0 }
foreach t $T { set i [[ord::get_db_block] findInst [lindex $t 1]]; puts "MACROPLACE [lindex $t 1] [expr {[[$i getBBox] xMin] / 1000.0}] [expr {[[$i getBBox] yMin] / 1000.0}] [$i getPlacementStatus]" }
