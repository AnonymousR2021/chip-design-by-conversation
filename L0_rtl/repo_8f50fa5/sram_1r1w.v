`ifndef SRAM_1R1W_V
`define SRAM_1R1W_V
`timescale 1ns/1ps
// sram_1r1w: behavioral model of an on-chip SRAM macro (one synchronous read port + one synchronous write port, independent addresses).
//   Read: when re = 1 the clock edge loads mem[ra] into rd (usable the next cycle); when re = 0 rd holds. Reading and writing the same address in the same cycle reads the old value (read before write).
//   Write: when we = 1, each bit of wm writes the corresponding MW-bit segment (byte / half-word write enables).
// This model is used in simulation; in synthesis (SRAM_MACRO defined) it becomes a black box replaced by the process's SRAM macro (lib / lef generated per W x D).
`ifdef SRAM_MACRO
(* blackbox *)
`endif
module sram_1r1w #(
    parameter W = 32,           // word width (bits)
    parameter D = 16,           // depth (words)
    parameter MW = 32           // write-enable granularity (bits), W must be an integer multiple of MW
) (
    input clk,
    input re, input [15:0] ra, output reg [W-1:0] rd,
    input we, input [15:0] wa, input [W-1:0] wd, input [W/MW-1:0] wm
);
`ifndef SRAM_MACRO
    reg [W-1:0] mem [0:D-1];
    reg [W-1:0] t;
    integer i;
    always @(posedge clk) begin
        if (re) rd <= mem[ra];
        if (we) begin
            t = mem[wa];
            for (i = 0; i < W / MW; i = i + 1)
                if (wm[i]) t[i*MW +: MW] = wd[i*MW +: MW];
            mem[wa] <= t;
        end
    end
`endif
endmodule
`endif
