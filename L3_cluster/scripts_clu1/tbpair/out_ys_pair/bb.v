(* blackbox *) module npu_tile #(
    parameter NB = 16, parameter C = 16, parameter S = 8,
    parameter AW8 = C * 8, parameter WW = S * C * 4, parameter OW = C * 16,
    parameter CR = 16,                                 // initial credits = depth of the cluster-head request FIFO
    parameter REP = 2,                                 // 0: no repeaters; 1 (v5): one stage each downstream / upstream; 2 (v8): one more stage each downstream / upstream / local
    parameter CFGW = 16*4 + 5 + 3 + 32 + 16 + 1 + 2 + 2 + 16 + 16 + 1,
    parameter DW = 1 + 1 + 8 + 4 + 32 + 16 + 1 + WW + 1 + 16 + 8 + CFGW,
    parameter BW = DW + NB + 4 + 1 + 1 + WW,            // downstream fields (same as npu_array v2b)
    parameter UW = OW + 1 + 20 + OW + 1 + 1             // upstream fields
) (
    input clk,
    input [7:0] tile_id,
    input  [BW-1:0] dn_in, output [BW-1:0] dn_out,
    input  [UW-1:0] up_in, output [UW-1:0] up_out,
    output reg mr_v_o, output reg mr_src_o, output reg [31:0] mr_addr_o   // read request handed over (only block 0 of each cluster is connected)
); endmodule
