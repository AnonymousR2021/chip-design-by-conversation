// For synthesis only (used only in syn/run_syn.py, not in simulation): replaces sync_ram (behavioral RAM) inside gemm_top5.v with SRAM macros (sram_1r1w black box).
//   Read with read_verilog -overwrite after gemm_top5.v, overriding the original module of the same name.
//   The original model clears the read port when rst=1: here a registered rst forces the read data to 0 (for synthesis estimates; area / timing comparable to the real approach).
`include "sram_1r1w.v"
module sync_ram #(parameter W = 8, parameter DEPTH = 1024) (
    input clk, input rst,
    input we, input [$clog2(DEPTH)-1:0] waddr, input [W-1:0] wdata,
    input re, input [$clog2(DEPTH)-1:0] raddr, output [W-1:0] rdata
);
    wire [15:0] ra16 = raddr, wa16 = waddr;
    wire [W-1:0] rd;
    reg rz;
    always @(posedge clk) rz <= rst;
    sram_1r1w #(.W(W), .D(DEPTH), .MW(W)) u (.clk(clk), .re(re), .ra(ra16), .rd(rd), .we(we), .wa(wa16), .wd(wdata), .wm(1'b1));
    assign rdata = rz ? {W{1'b0}} : rd;
endmodule
