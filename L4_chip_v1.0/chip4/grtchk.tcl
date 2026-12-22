source /gds/tchk.tcl; tchk GRTCHK; if {[catch {source /gds/gdiag.tcl; gdiag GDIAG} e]} { puts "GDIAG_ERR top level: $e" }; puts GRTCHK_DONE
