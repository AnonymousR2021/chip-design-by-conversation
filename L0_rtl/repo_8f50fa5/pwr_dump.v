`timescale 1ns/1ps
// For power simulation: records all signal toggles of the three compute units in dec_core (vector unit / GEMV / attention) into the VCD (storage arrays not recorded)
module pwr_dump;
    initial begin
        $dumpfile("pwr/pwr_dc.vcd");
        $dumpvars(0, dec_core.vu);
        $dumpvars(0, dec_core.gv);
        $dumpvars(0, dec_core.da);
    end
endmodule
