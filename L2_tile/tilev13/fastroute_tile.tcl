set_global_routing_layer_adjustment \
  $::env(MIN_ROUTING_LAYER)-$::env(MAX_ROUTING_LAYER) \
  $::env(ROUTING_LAYER_ADJUSTMENT)
set_routing_layers -clock $::env(MIN_CLK_ROUTING_LAYER)-$::env(MAX_ROUTING_LAYER)
set_routing_layers -signal $::env(MIN_ROUTING_LAYER)-$::env(MAX_ROUTING_LAYER)

# tile h2: clock nets only on M8 and above (crossing the hard block)
set_routing_layers -clock M8-M9
# tile v8: estimates after global routing (with real layers) also use the calibrated per-layer RC
source /gds/rccal.tcl
