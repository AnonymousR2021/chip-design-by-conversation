`timescale 1ns/1ps
// tile5 = tile3 with the output fusion replaced by outfuse3 (13 stages, INT16 residual/output, two-level scaling: column multiplier mult + row scale rscale).
// The array part (array_sk3 + column alignment) is identical to tile3, so row_valid / row_idx timing is unchanged.
// resid / rscale must be given in the same cycle as their row (same requirement as tile3's resid).
// y_o / yv_o / yrow_o : outfuse3 outputs (16 bits per element, valid, row index), 13 cycles after row_valid.
module tile5 #(parameter R = 4, C = 4, S = 2, parameter GATE = 0) (
    input clk, input rst, input en,
    input [S*R*8-1:0] a_in, input [R-1:0] f_in, input [R-1:0] v_in,
    input [S*C*5-1:0] b_in, input pass2,
    input [C*16-1:0] mult, input [C*16-1:0] bias, input [15:0] rscale,
    input [4:0] shift1, input [4:0] shift2,  // shift2 per row, same cycle as rscale
    input out8, input gelu_en, input res_en,
    input [C*16-1:0] resid,
    input lut_we, input [7:0] lut_waddr, input [15:0] lut_wdata, input lut16,   // activation-table write port, passed straight to outfuse3 (N1a: 16-bit entries + mode)
    output row_valid, output [7:0] row_idx,
    output [C*16-1:0] y_o, output yv_o, output [7:0] yrow_o
);
    wire [C*32-1:0] sk_y;
    wire [C-1:0] sk_yv;
    wire [C*8-1:0] sk_yrow;
    array_sk3 #(.R(R), .C(C), .S(S), .GATE(GATE)) sk (
        .clk(clk), .rst(rst), .en(en), .a_in(a_in), .f_in(f_in), .v_in(v_in), .b_in(b_in), .pass2(pass2),
        .y(sk_y), .yv(sk_yv), .yrow(sk_yrow)
    );

    wire [C*32-1:0] dk;
    genvar j, q;
    generate
        for (j = 0; j < C; j = j + 1) begin : GD
            localparam D = C - 1 - j;
            if (D == 0) begin : D0
                assign dk[j*32 +: 32] = sk_y[j*32 +: 32];
            end else begin : DN
                reg [31:0] sh [0:D-1];
                always @(posedge clk) if (!GATE || en) sh[0] <= sk_y[j*32 +: 32];
                for (q = 1; q < D; q = q + 1) begin : GQ
                    always @(posedge clk) if (!GATE || en) sh[q] <= sh[q-1];
                end
                assign dk[j*32 +: 32] = sh[D-1];
            end
        end
    endgenerate

    assign row_valid = sk_yv[C-1];
    assign row_idx = sk_yrow[(C-1)*8 +: 8];

    outfuse3 #(.C(C), .GATE(GATE)) of (
        .clk(clk), .rst(rst), .en(en), .valid_in(row_valid), .acc(dk), .mult(mult), .bias(bias), .rscale(rscale),
        .shift1(shift1), .shift2(shift2), .out8(out8), .gelu_en(gelu_en), .res_en(res_en),
        .resid(resid), .lut_we(lut_we), .lut_waddr(lut_waddr), .lut_wdata(lut_wdata), .lut16(lut16), .valid_out(yv_o), .y(y_o)
    );

    reg [7:0] rr [0:12];                       // row index follows outfuse3's 13-stage pipeline
    integer ri;
    always @(posedge clk) if (!GATE || en) begin
        rr[0] <= row_idx;
        for (ri = 1; ri < 13; ri = ri + 1) rr[ri] <= rr[ri-1];
    end
    assign yrow_o = rr[12];
endmodule
