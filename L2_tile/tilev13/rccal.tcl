# tile v8: parasitic estimation calibrated against the measured post-route SPEF of tilev7f (diag8c, 43273 nets; only nets >= 85% on one layer and >= 50 um, median).
#   The platform setRC.tcl differs from measurement by < 20% for M2 ~ M5, left as is; M6 / M7 are about 1.2 ~ 1.3x too small, and M8 / M9 capacitance is only half of the measured value (incl. coupling).
#   Units as in setRC.tcl: resistance kohm/um, capacitance fF/um. (smoke8 check: with wire RC 9.6e-3 / 0.195, clk_R estimate 78.5 fF, SPEF 83.1 fF)
#   Per-layer values are for estimation after global routing; wire RC (-clock / -signal) is for estimation during placement / buffering / CTS (long wires mainly on M8 / M9).
set_layer_rc -layer M6 -resistance 1.51e-02 -capacitance 0.231
set_layer_rc -layer M7 -resistance 1.44e-02 -capacitance 0.198
set_layer_rc -layer M8 -resistance 9.60e-03 -capacitance 0.196
set_layer_rc -layer M9 -resistance 1.03e-02 -capacitance 0.203
set_wire_rc -clock  -resistance 9.6e-3 -capacitance 0.195
set_wire_rc -signal -resistance 9.6e-3 -capacitance 0.195
puts "RCCAL calibration: per-layer RC for M6 ~ M9 + wire RC 9.6e-3 kohm/um / 0.195 fF/um"
