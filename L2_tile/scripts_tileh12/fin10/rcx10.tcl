# fin10: OpenRCX extraction on 6_final.odb, writes 6_final.spef (ORFS's final_report stopped on LEC and never got here). Does not write back the odb.
if {[catch {
  define_process_corner -ext_model_index 0 X
  if {[catch {set_extraction_rules_file $::env(RCX_RULES); extract_parasitics} e]} {
    puts "RCX10 set_extraction_rules_file did not work ($e), using -ext_model_file instead"
    extract_parasitics -ext_model_file $::env(RCX_RULES)
  }
  write_spef /gds/orfs/results/asap7/npu_tile/base/6_final.spef
} e]} { puts "RCX10ERR $e" } else { puts "RCX10 wrote 6_final.spef" }
puts "==END=="
