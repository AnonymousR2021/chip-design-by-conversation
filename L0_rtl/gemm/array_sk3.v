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
// K-split top: S array_ov2 instances compute different K slices of the same output block in parallel; each column output is merged by a registered pipelined adder tree.
// All arrays start together (shared f/v), so outputs are naturally aligned; extra latency = ceil(log2 S) cycles. S must be a power of 2.
// Inputs: a_in concatenated per array [s*R*8 +: R*8], b_in concatenated per array [s*C*4 +: C*4]; f_in/v_in shared by all arrays.
// Outputs: y is OW=32 bits per column (26 bits plus log2 S bits, S<=64); yv/yrow delayed by the same LV cycles.
module array_sk3 #(parameter R = 4, C = 4, S = 2, AW = 26, parameter GATE = 0) (
    input clk, input rst, input en,
    input [S*R*8-1:0] a_in, input [R-1:0] f_in, input [R-1:0] v_in,
    input [S*C*5-1:0] b_in,
    input pass2,          // 1: two adjacent arrays are the high/low 4-bit planes of the same K slice; level 0 computes 16*left + right
    input p14,            // N1b: 1 = softmax 14-bit probability in two planes (lower arrays = high 7 bits, upper = low 7 bits); last level computes 128*lower + upper (S >= 4; unconnected = 0)
    output [C*32-1:0] y,
    output [C-1:0] yv,
    output [C*8-1:0] yrow
);
    // F2-f / F2-g: clock-gate enable registered locally (input en is next cycle's enable, see gemm_top5 F2-f); en_rep prevents merging in synthesis
    wire en_l;
    en_rep u_en_l (.clk(clk), .d(en), .q(en_l));
    function integer clog2(input integer n);
        integer i;
        begin clog2 = 0; for (i = 1; i < n; i = i * 2) clog2 = clog2 + 1; end
    endfunction
    localparam LV = clog2(S);
    localparam OW = 32;

    wire [S*C*AW-1:0] ys;
    wire [S*C-1:0] yvs;
    wire [S*C*8-1:0] yrs;

    genvar s, j, l, k;
    generate
        for (s = 0; s < S; s = s + 1) begin : GA
            array_ov3 #(.R(R), .C(C), .AW(AW), .GATE(GATE)) u (
                .clk(clk), .rst(rst), .en(en),
                .a_in(a_in[s*R*8 +: R*8]), .f_in(f_in), .v_in(v_in),
                .b_in(b_in[s*C*5 +: C*5]),
                .y(ys[s*C*AW +: C*AW]), .yv(yvs[s*C +: C]), .yrow(yrs[s*C*8 +: C*8])
            );
        end

        for (j = 0; j < C; j = j + 1) begin : GJ
            wire signed [OW-1:0] v0 [0:S-1];
            // F1c-d: one local copy of pass2 / p14 per column (keep prevents merging). Previously one pass2 drove the select gates of all columns and all level-0 adders,
            //   one of the slowest paths of sg_r16c16s4 (gemm_top5.v:166 -> array_sk3.v:49). Configuration is stable before the GEMM starts, and data reach the adder tree
            //   after more than R + C cycles, so one extra cycle of latency is harmless; busy clears only after all outputs of the previous GEMM are collected, so mode switches are unaffected too.
            wire pass2_c, p14_c;                          // F2-i: truly one copy per column (the F1c-d keep regs were merged back to 1 copy by opt_merge)
            en_rep u_p2 (.clk(clk), .d(pass2), .q(pass2_c));
            en_rep u_p14 (.clk(clk), .d(p14 === 1'b1), .q(p14_c));
            wire en_c;                                    // F2-f / F2-g: one clock-gate enable per column (next cycle's en, registered once)
            en_rep u_en_c (.clk(clk), .d(en), .q(en_c));
            for (s = 0; s < S; s = s + 1) begin : GV
                assign v0[s] = $signed(ys[(s*C+j)*AW +: AW]);
            end
            for (l = 0; l < LV; l = l + 1) begin : GL
                reg signed [OW-1:0] r [0:(S>>(l+1))-1];
                for (k = 0; k < (S >> (l + 1)); k = k + 1) begin : GK
                    if (l == 0) begin : F0
                        always @(posedge clk) if (!GATE || en_c) r[k] <= pass2_c ? ((v0[2*k] <<< 4) + v0[2*k+1]) : (v0[2*k] + v0[2*k+1]);
                    end else if (l == LV - 1) begin : FL
                        always @(posedge clk) if (!GATE || en_c) r[k] <= p14_c ? ((GJ[j].GL[l-1].r[2*k] <<< 7) + GJ[j].GL[l-1].r[2*k+1])
                                                                          : (GJ[j].GL[l-1].r[2*k] + GJ[j].GL[l-1].r[2*k+1]);
                    end else begin : FN
                        always @(posedge clk) if (!GATE || en_c) r[k] <= GJ[j].GL[l-1].r[2*k] + GJ[j].GL[l-1].r[2*k+1];
                    end
                end
            end
            if (LV == 0) begin : OUT0
                assign y[j*OW +: OW] = v0[0];
            end else begin : OUTN
                assign y[j*OW +: OW] = GJ[j].GL[LV-1].r[0];
            end
        end

        // yv / yrow: taken from array 0 (identical in all arrays), delayed LV cycles
        if (LV == 0) begin : DV0
            assign yv = yvs[0 +: C];
            assign yrow = yrs[0 +: C*8];
        end else begin : DVN
            reg [9*C-1:0] sh [0:LV-1];
            for (l = 0; l < LV; l = l + 1) begin : GS
                if (l == 0) begin : S0
                    always @(posedge clk) if (!GATE || en_l) sh[0] <= {yrs[0 +: C*8], yvs[0 +: C]};
                end else begin : SN
                    always @(posedge clk) if (!GATE || en_l) sh[l] <= sh[l-1];
                end
            end
            assign yv = sh[LV-1][C-1:0];
            assign yrow = sh[LV-1][9*C-1:C];
        end
    endgenerate
endmodule
