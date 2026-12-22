`timescale 1ns/1ps
// output-stage fusion v3 of the array = v2 + per-row shift2 (13-stage pipeline, one row of C values per cycle); shift2 given in the same cycle as the row (like rscale):
//   y = sat( gelu?( sat( round( round(acc * mult_col >> shift1) * rscale >> shift2 ) ) ) + resid )
//   stages 1~5: radix-4 partial products + 3:2 compression give the 50-bit product p
//   stage 6: t = (2p) >>> shift1, pre-saturate        stage 7: (t+1)>>>1, saturate to 24-bit signed -> m
//   stage 8: m times low/high 8 bits of rscale             stage 9: add -> 40-bit product
//   stage 10: t = (2p2) >>> shift2 (per row), pre-saturate    stage 11: (t+1)>>>1, saturate to INT16 (INT8 when out8=1)
//   stage 12: activation lookup (only with out8 and gelu_en; the table can be rewritten via lut_we, e.g. SiLU)    stage 13: add residual + saturate
// R1: per-column bias (INT16, given in the same cycle as mult, pipelined with the row for 10 stages): stage 11 q = sat( round(... >> shift2) + bias ), before activation and residual.
//   With bias = 0 the result is bit-identical to before (stage-10 pre-saturation widened to +-131076, which only affects values that saturate anyway).
// N1a: each activation-table entry is 16 bits. lut16 = 0: only the low 8 bits of each entry are used (same as before); lut16 = 1 (with out8 / gelu_en): stage 12 outputs the 16-bit entry,
//   stage 13 saturates to INT16 (no longer to INT8). Table input is still INT8 (stage 11 saturates to INT8). Table initial values still come from LUTFILE (2 hex digits, high 8 bits 0).
module outfuse3 #(parameter C = 8, parameter LUTFILE = "gelu_lut.hex", parameter GATE = 0) (
    input  clk,
    input  rst,
    input  en,           // GATE=1: pipeline registers update only when en=1 (T1d-2); unused when GATE=0
    input  valid_in,
    input  [C*32-1:0] acc,
    input  [C*16-1:0] mult,
    input  [C*16-1:0] bias,         // R1: per-column bias (same cycle as mult)
    input  [15:0]     rscale,
    input  [4:0]      shift1,
    input  [4:0]      shift2,
    input             out8,
    input             gelu_en,
    input             res_en,
    input  [C*16-1:0] resid,
    input             lut_we,       // activation-table write port: lut[lut_waddr] <= lut_wdata (index = q + 128); initial values still from LUTFILE
    input  [7:0]      lut_waddr,
    input  [15:0]     lut_wdata,    // N1a: 16 bits (only the low 8 bits used when lut16 = 0)
    input             lut16,        // N1a: 1 = activation table outputs 16 bits
    output reg        valid_out,
    output [C*16-1:0] y
);
    reg [15:0] lut [0:255];
    initial $readmemh(LUTFILE, lut);
    always @(posedge clk) if (lut_we) lut[lut_waddr] <= lut_wdata;

    function [99:0] csa(input [49:0] x, input [49:0] y, input [49:0] z);
        csa = { (((x & y) | (x & z) | (y & z)) << 1), (x ^ y ^ z) };
    endfunction

    reg [12:1] v;
    reg [15:0] rs1, rs2, rs3, rs4, rs5, rs6, rs7;
    reg [4:0]  sr1, sr2, sr3, sr4, sr5, sr6, sr7, sr8, sr9;
    always @(posedge clk) if (!GATE || en || rst) begin
        rs1 <= rscale; rs2 <= rs1; rs3 <= rs2; rs4 <= rs3; rs5 <= rs4; rs6 <= rs5; rs7 <= rs6;
        sr1 <= shift2; sr2 <= sr1; sr3 <= sr2; sr4 <= sr3; sr5 <= sr4; sr6 <= sr5; sr7 <= sr6; sr8 <= sr7; sr9 <= sr8;
        if (rst) begin v <= 0; valid_out <= 0; end
        else begin v <= {v[11:1], valid_in}; valid_out <= v[12]; end
    end

    genvar i;
    generate
        for (i = 0; i < C; i = i + 1) begin : lane
            wire signed [31:0] a_i = acc[i*32 +: 32];
            wire signed [33:0] ax  = a_i;

            reg signed [31:0] a1;
            reg signed [33:0] a3;
            reg        [15:0] md;
            reg [49:0] a2s, a2c, b2s, b2c;
            reg [49:0] s3, c3;
            reg [24:0] lo4, sh4, ch4;
            reg        cy4;
            reg [49:0] p5;

            wire signed [33:0] a1x = a1;
            wire signed [33:0] a2x = a1x <<< 1;
            wire [49:0] pw [0:7];
            genvar k;
            for (k = 0; k < 8; k = k + 1) begin : PP
                wire [1:0] d = md[2*k +: 2];
                wire [33:0] sl = (d == 2'd0) ? 34'd0 : (d == 2'd1) ? a1x : (d == 2'd2) ? a2x : a3;
                assign pw[k] = {{16{sl[33]}}, sl} << (2*k);
            end
            wire [49:0] z50 = 50'd0;
            wire [99:0] L1a = csa(pw[0], pw[1], pw[2]);
            wire [99:0] L1b = csa(pw[3], pw[4], pw[5]);
            wire [99:0] L1c = csa(pw[6], pw[7], z50);
            wire [99:0] L2a = csa(L1a[49:0], L1a[99:50], L1b[49:0]);
            wire [99:0] L2b = csa(L1b[99:50], L1c[49:0], L1c[99:50]);
            wire [99:0] L3  = csa(a2s, a2c, b2s);
            wire [99:0] L4  = csa(L3[49:0], L3[99:50], b2c);

            reg signed [25:0] t6;
            reg signed [23:0] m7;
            wire signed [50:0] pe  = {p5, 1'b0};
            wire signed [50:0] tsh = pe >>> shift1;
            wire signed [26:0] tt  = t6 + 27'sd1;
            wire signed [26:0] hv  = tt >>> 1;
            wire signed [23:0] sat7 = (hv > 27'sd8388607) ? 24'sd8388607 :
                                      (hv < -27'sd8388608) ? -24'sd8388608 : hv[23:0];

            reg signed [32:0] pa8, pb8;
            reg signed [40:0] p9;
            wire signed [32:0] pa = m7 * $signed({1'b0, rs7[7:0]});
            wire signed [32:0] pb = m7 * $signed({1'b0, rs7[15:8]});
            wire signed [40:0] pbs = $signed({{8{pb8[32]}}, pb8}) <<< 8;
            wire signed [40:0] pas = $signed({{8{pa8[32]}}, pa8});

            reg signed [18:0] t10;
            reg signed [15:0] q11;
            reg signed [15:0] bb1, bb2, bb3, bb4, bb5, bb6, bb7, bb8, bb9, bb10;   // R1: bias pipelined with the row
            wire signed [41:0] pe2  = {p9, 1'b0};
            wire signed [41:0] tsh2 = pe2 >>> sr9;
            wire signed [19:0] tt2  = t10 + 20'sd1 + $signed({{3{bb10[15]}}, bb10, 1'b0});     // round(t/2) + bias = (t + 1 + 2*bias) >>> 1
            wire signed [19:0] hv2  = tt2 >>> 1;
            wire signed [15:0] sat11 = out8
                ? ((hv2 > 20'sd127) ? 16'sd127 : (hv2 < -20'sd128) ? -16'sd128 : hv2[15:0])
                : ((hv2 > 20'sd32767) ? 16'sd32767 : (hv2 < -20'sd32768) ? -16'sd32768 : hv2[15:0]);

            reg signed [15:0] g12, o13;
            reg signed [15:0] r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12;
            wire [15:0]        lw = lut[{~q11[7], q11[6:0]}];
            wire signed [7:0]  lv = lw[7:0];
            wire l16 = (lut16 === 1'b1);
            wire signed [15:0] g  = (gelu_en & out8) ? (l16 ? lw : {{8{lv[7]}}, lv}) : q11;
            wire signed [16:0] s13 = $signed({g12[15], g12}) + (res_en ? $signed({r12[15], r12}) : 17'sd0);
            wire signed [15:0] sat13 = (out8 && !(gelu_en && l16))
                ? ((s13 > 17'sd127) ? 16'sd127 : (s13 < -17'sd128) ? -16'sd128 : s13[15:0])
                : ((s13 > 17'sd32767) ? 16'sd32767 : (s13 < -17'sd32768) ? -16'sd32768 : s13[15:0]);

            always @(posedge clk) if (!GATE || en) begin
                a1 <= a_i;
                a3 <= ax + (ax <<< 1);
                md <= mult[i*16 +: 16];
                a2s <= L2a[49:0];  a2c <= L2a[99:50];
                b2s <= L2b[49:0];  b2c <= L2b[99:50];
                s3 <= L4[49:0];    c3 <= L4[99:50];
                {cy4, lo4} <= s3[24:0] + c3[24:0];
                sh4 <= s3[49:25];
                ch4 <= c3[49:25];
                p5 <= { (sh4 + ch4 + cy4), lo4 };

                t6 <= (tsh > 51'sd16777220) ? 26'sd16777220 : (tsh < -51'sd16777220) ? -26'sd16777220 : tsh[25:0];
                m7 <= sat7;

                pa8 <= pa; pb8 <= pb;
                p9 <= pas + pbs;

                t10 <= (tsh2 > 42'sd131076) ? 19'sd131076 : (tsh2 < -42'sd131076) ? -19'sd131076 : tsh2[18:0];
                bb1 <= bias[i*16 +: 16]; bb2 <= bb1; bb3 <= bb2; bb4 <= bb3; bb5 <= bb4;
                bb6 <= bb5; bb7 <= bb6; bb8 <= bb7; bb9 <= bb8; bb10 <= bb9;
                q11 <= sat11;

                g12 <= g;
                o13 <= sat13;

                r1 <= resid[i*16 +: 16];
                r2 <= r1; r3 <= r2; r4 <= r3; r5 <= r4; r6 <= r5; r7 <= r6;
                r8 <= r7; r9 <= r8; r10 <= r9; r11 <= r10; r12 <= r11;
            end
            assign y[i*16 +: 16] = o13;
        end
    endgenerate
endmodule
