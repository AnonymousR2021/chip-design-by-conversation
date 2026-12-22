`timescale 1ns/1ps
// F2-g: local copy of the clock-gate enable (keep_hierarchy: each instance stays separate in synthesis, not merged by opt_merge -> clockgate makes a gate per copy;
//   run_syn.py flattens after clockgate). Several files carry this definition; a macro prevents duplicates.
`ifndef EN_REP_DEFINED
`define EN_REP_DEFINED
(* keep_hierarchy *)
module en_rep (input clk, input d, output reg q);
    always @(posedge clk) q <= d;
endmodule
`endif
// Second version of array_ov: INT8 activation x INT4 weight, two-stage PE pipeline (multiply | accumulate), plus one output register stage after each column readout.
// Timing difference from v1: block boundary captured 1 cycle later inside the PE, output register 1 more cycle -> row 0 of column j comes out at cycle start+R+j+2.
// Minimum block length is still K>=R.  Input convention as in v1 (a/f/v skewed by row, b skewed by column; send one flush element at the end; the first output block is garbage).
module pe_w5 #(parameter AW = 26, parameter GATE = 0) (
    input clk, input rst, input en,
    input signed [7:0] a_i, input signed [4:0] b_i, input f_i, input v_i,
    output reg signed [7:0] a_o, output reg signed [4:0] b_o, output reg f_o, output reg v_o,
    output cap,                                   // res will be updated this cycle (block boundary)
    output reg signed [AW-1:0] res
);
    // F2-i: en / rst already registered once per row by array_ov3 (en_r / rst_r); the PE uses them directly (previously each PE registered its own, 2048 copies)
    wire en_l = en;
    reg signed [AW-1:0] acc;
    reg signed [12:0] prod;
    wire signed [AW-1:0] prod_x = prod;   // F2-n: sign-extend to AW bits
    reg pf, pv;
    assign cap = pf & pv;
    // F1c-c: only control bits (f / v / pf / pv) have reset; data registers (a / b / prod / acc / res) have none.
    //   Previously reset rst_q went to about 80 flip-flops in every PE (about 80,000 at 16x16x4); it was the slowest path of sg_r16c16s4 (gemm_top5.v:92).
    //   Data are used only when v is valid (the first element of each block, acc <= prod, overwrites the old value), consistent with the data registers of later stages such as output fusion.
    //   In simulation data registers start at 0 so X does not enter the first output block (which is discarded anyway).
    always @(posedge clk) begin
        if (rst) begin
            f_o <= 0; v_o <= 0; pf <= 0; pv <= 0;
        end else if (!GATE || en_l) begin
            f_o <= f_i; v_o <= v_i; pf <= f_i; pv <= v_i;
        end
    end
    always @(posedge clk) if (!GATE || en_l) begin
        a_o <= a_i; b_o <= b_i;
        prod <= a_i * b_i;                                     // stage 1: multiply
        // F2-n: accumulate no longer uses pv as an enable (previously every PE generated its own clock gate, 4,096 of them); when pv = 0 add 0, value unchanged, result bit-identical
        acc <= (pv & pf) ? prod_x : acc + (prod_x & {AW{pv}});   // stage 2: accumulate
        if (pv & pf) res <= acc;                                // res is still gated per PE (updated once at the block boundary)
    end
`ifndef SYNTHESIS
    initial begin a_o = 0; b_o = 0; prod = 0; acc = 0; res = 0; end
`endif
endmodule

module array_ov3 #(parameter R = 4, C = 4, AW = 26, parameter GATE = 0) (
    input clk, input rst, input en,
    input [R*8-1:0] a_in, input [R-1:0] f_in, input [R-1:0] v_in,
    input [C*5-1:0] b_in,
    output [C*AW-1:0] y,
    output [C-1:0] yv,
    output [C*8-1:0] yrow
);
    // F2-f / F2-g: clock-gate enable registered locally (input en is next cycle's enable, see gemm_top5 F2-f); en_rep prevents merging in synthesis
    wire en_l;
    en_rep u_en_l (.clk(clk), .d(en), .q(en_l));
    wire [R*(C+1)*8-1:0] a_h;
    wire [R*(C+1)-1:0] f_h, v_h;
    wire [(R+1)*C*5-1:0] b_v;
    wire [R*C*AW-1:0] res_w;
    wire [R*C-1:0] cap_w;

    genvar i, j, rq;
    generate
        for (i = 0; i < R; i = i + 1) begin : GR
            // F2-i: one local enable / reset per row (en is next cycle's enable, rst is the raw reset; after one register they align with the PE-local en_l / rst_q of F2-h)
            wire en_r, rst_r;
            en_rep u_en_r (.clk(clk), .d(en), .q(en_r));
            en_rep u_rst_r (.clk(clk), .d(rst), .q(rst_r));
            assign a_h[(i*(C+1))*8 +: 8] = a_in[i*8 +: 8];
            assign f_h[i*(C+1)] = f_in[i];
            assign v_h[i*(C+1)] = v_in[i];
            for (j = 0; j < C; j = j + 1) begin : GC
                if (i == 0) assign b_v[j*5 +: 5] = b_in[j*5 +: 5];
                pe_w5 #(.AW(AW), .GATE(GATE)) u (
                    .clk(clk), .rst(rst_r), .en(en_r),
                    .a_i(a_h[(i*(C+1)+j)*8 +: 8]), .b_i(b_v[(i*C+j)*5 +: 5]),
                    .f_i(f_h[i*(C+1)+j]), .v_i(v_h[i*(C+1)+j]),
                    .a_o(a_h[(i*(C+1)+j+1)*8 +: 8]), .b_o(b_v[((i+1)*C+j)*5 +: 5]),
                    .f_o(f_h[i*(C+1)+j+1]), .v_o(v_h[i*(C+1)+j+1]),
                    .cap(cap_w[i*C+j]),
                    .res(res_w[(i*C+j)*AW +: AW])
                );
            end
        end
        for (j = 0; j < C; j = j + 1) begin : GD
            wire cap_last = cap_w[(R-1)*C+j];
            wire rst_c;                                   // F2-i: one local reset per column readout (= rst_q timing)
            en_rep u_rst_c (.clk(clk), .d(rst), .q(rst_c));
            reg act; reg [7:0] idx;
            reg [R-1:0] oh;                                    // T1e-3: one-hot form of idx (always = 1 << idx)
            reg [AW-1:0] y_r; reg yv_r; reg [7:0] yrow_r;     // output register: isolates the R:1 selector in its own cycle
            // T1e-3: static wiring of the R results of this column + one-hot AND-OR select. Previously res_w[(idx*C+j)*AW +: AW] was a variable-index slice of the whole result bus (R*C*AW bits);
            //   AW=26 is not a power of 2, so it synthesized into "multiply-add offset + barrel shifter over the whole bus", one per column: slow (694 MHz) and large.
            wire [R*AW-1:0] colv;
            for (rq = 0; rq < R; rq = rq + 1) begin : CV
                assign colv[rq*AW +: AW] = res_w[(rq*C+j)*AW +: AW];
            end
            reg [AW-1:0] ysel; integer ro;
            always @* begin
                ysel = {AW{1'b0}};
                for (ro = 0; ro < R; ro = ro + 1) ysel = ysel | (colv[ro*AW +: AW] & {AW{oh[ro]}});
            end
            always @(posedge clk) begin
                if (rst_c) begin act <= 0; idx <= 0; oh <= 1; y_r <= 0; yv_r <= 0; yrow_r <= 0; end
                else if (!GATE || en_l) begin
                    if (cap_last) begin act <= 1; idx <= 0; oh <= 1; end
                    else if (act) begin
                        if (idx == R-1) begin act <= 0; idx <= 0; oh <= 1; end
                        else begin idx <= idx + 1; oh <= oh << 1; end
                    end
                    y_r <= ysel;
                    yv_r <= act;
                    yrow_r <= idx;
                end
            end
            assign y[j*AW +: AW] = y_r;
            assign yv[j] = yv_r;
            assign yrow[j*8 +: 8] = yrow_r;
        end
    endgenerate
endmodule
