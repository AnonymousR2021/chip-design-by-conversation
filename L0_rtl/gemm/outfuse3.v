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
// Array output-stage fusion v3 = v2 + per-row shift2 (14-stage pipeline -- F2-k: was 13 stages, table lookup split into two cycles; one row of C values per cycle); shift2 given in the same cycle as its row (like rscale):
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
    // R3: accumulate mode (partial sums of the down projection when the MLP is tiled along F): acc_mode 0 = original (also when unconnected); 1 = first block: y24 = w; 2 = middle block: y24 = w + accin;
    //   3 = last block: y = sat16(w + accin + (res_en ? resid : 0)).  w = value before the stage-11 saturation, round(... >> shift2) + bias (20 bits);
    //   accin (24 bits, value written to the accumulation buffer by the previous block) is given in the same cycle as resid; y24 saturates to 24 bits. out8 / activation are not used in accumulate mode.
    input  [1:0]      acc_mode,
    input  [C*24-1:0] accin,
    output [C*24-1:0] y24,
    output reg        valid_out,
    output [C*16-1:0] y
);
    // F2-f / F2-g: clock-gate enable registered locally (input en is next cycle's enable, see gemm_top5 F2-f); en_rep prevents merging in synthesis
    wire en_l;
    en_rep u_en_l (.clk(clk), .d(en), .q(en_l));
    wire rst_l;                                   // F2-i: local reset (raw rst registered once = rst_q timing)
    en_rep u_rst_l (.clk(clk), .d(rst), .q(rst_l));
    reg [15:0] lut [0:255];
    wire [1:0] am = {acc_mode[1] === 1'b1, acc_mode[0] === 1'b1};
    initial $readmemh(LUTFILE, lut);
    always @(posedge clk) if (lut_we) lut[lut_waddr] <= lut_wdata;

    function [99:0] csa(input [49:0] x, input [49:0] y, input [49:0] z);
        csa = { (((x & y) | (x & z) | (y & z)) << 1), (x ^ y ^ z) };
    endfunction
    function [81:0] csa41(input [40:0] x, input [40:0] y, input [40:0] z);   // F2-m: 41-bit 3:2 compressor {carry << 1, sum}
        csa41 = { (((x & y) | (x & z) | (y & z)) << 1), (x ^ y ^ z) };
    endfunction

    reg [13:1] v;   // F2-k: 14 stages (table lookup split into two cycles)
    reg [15:0] rs1, rs2, rs3, rs4, rs5, rs6, rs7;
    reg [4:0]  sr1, sr2, sr3, sr4, sr5, sr6, sr7, sr8, sr9;
    // F2: saturation thresholds precomputed; the saturation test runs in parallel with the shift (previously shift then compare, the deepest logic in one cycle).
    //   stage 6: overflow <=> pe >= 16777221 * 2^shift1, underflow <=> pe <= -16777220 * 2^shift1 - 1 (shift1 constant during a run)
    //   stage 10: overflow <=> pe2 >= 131077 * 2^sr9, underflow <=> pe2 <= -131076 * 2^sr9 - 1 (thresholds computed from sr8, same cycle as sr9)
    //   Equivalent to the original form: checked in Python for all 32 shift amounts with about 40,000 values each (including the boundaries on both sides of the thresholds)
    reg signed [56:0] th1h, th1l;
    reg signed [49:0] th2h, th2l;
    always @(posedge clk) if (!GATE || en_l || rst_l) begin
        rs1 <= rscale; rs2 <= rs1; rs3 <= rs2; rs4 <= rs3; rs5 <= rs4; rs6 <= rs5; rs7 <= rs6;
        sr1 <= shift2; sr2 <= sr1; sr3 <= sr2; sr4 <= sr3; sr5 <= sr4; sr6 <= sr5; sr7 <= sr6; sr8 <= sr7; sr9 <= sr8;
        th1h <= 57'sd16777221 <<< shift1; th1l <= -(57'sd16777220 <<< shift1) - 57'sd1;
        th2h <= 50'sd131077 <<< sr8;      th2l <= -(50'sd131076 <<< sr8) - 50'sd1;
        if (rst_l) begin v <= 0; valid_out <= 0; end
        else begin v <= {v[12:1], valid_in}; valid_out <= v[13]; end
    end

    genvar i;
    generate
        for (i = 0; i < C; i = i + 1) begin : lane
            wire en_ln;                                   // F2-h: one clock-gate enable per lane (en registered once; en_rep prevents merging in synthesis)
            en_rep u_en_ln (.clk(clk), .d(en), .q(en_ln));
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
            wire signed [56:0] pe57 = $signed({{6{pe[50]}}, pe});
            wire ov6h = (pe57 >= th1h), ov6l = (pe57 <= th1l);   // F2: in parallel with the shift
            wire signed [26:0] tt  = t6 + 27'sd1;
            wire signed [26:0] hv  = tt >>> 1;
            wire signed [23:0] sat7 = (hv > 27'sd8388607) ? 24'sd8388607 :
                                      (hv < -27'sd8388608) ? -24'sd8388608 : hv[23:0];

            // F2-m: stage 8 = partial-product compression of m7 * rs7 (rs7 16-bit unsigned), stage 9 a single addition (previously stage 8 had two 24x8 multipliers, 25 levels at SS)
            //   p9 = sext(m7 * rs7[7:0]) + (sext(m7 * rs7[15:8]) << 8) = (m7 * rs7) mod 2^41, bit-identical to before
            reg [40:0] s8, c8;
            reg signed [40:0] p9;
            wire signed [40:0] m41 = m7;   // sign-extend to 41 bits
            wire [40:0] pq [0:15];
            genvar kq;
            for (kq = 0; kq < 16; kq = kq + 1) begin : PQ
                assign pq[kq] = rs7[kq] ? (m41 << kq) : 41'd0;
            end
            wire [81:0] q1_0 = csa41(pq[0], pq[1], pq[2]);
            wire [81:0] q1_1 = csa41(pq[3], pq[4], pq[5]);
            wire [81:0] q1_2 = csa41(pq[6], pq[7], pq[8]);
            wire [81:0] q1_3 = csa41(pq[9], pq[10], pq[11]);
            wire [81:0] q1_4 = csa41(pq[12], pq[13], pq[14]);
            wire [81:0] q2_0 = csa41(q1_0[40:0], q1_0[81:41], q1_1[40:0]);
            wire [81:0] q2_1 = csa41(q1_1[81:41], q1_2[40:0], q1_2[81:41]);
            wire [81:0] q2_2 = csa41(q1_3[40:0], q1_3[81:41], q1_4[40:0]);
            wire [81:0] q3_0 = csa41(q2_0[40:0], q2_0[81:41], q2_1[40:0]);
            wire [81:0] q3_1 = csa41(q2_1[81:41], q2_2[40:0], q2_2[81:41]);
            wire [81:0] q4_0 = csa41(q3_0[40:0], q3_0[81:41], q3_1[40:0]);
            wire [81:0] q4_1 = csa41(q3_1[81:41], q1_4[81:41], pq[15]);
            wire [81:0] q5_0 = csa41(q4_0[40:0], q4_0[81:41], q4_1[40:0]);
            wire [81:0] q6_0 = csa41(q5_0[40:0], q5_0[81:41], q4_1[81:41]);
            wire [40:0] s8n = q6_0[40:0], c8n = q6_0[81:41];

            reg signed [18:0] t10;
            reg signed [15:0] q11;
            reg signed [15:0] q11b; reg signed [19:0] w11b; reg signed [23:0] ac11b; reg signed [15:0] r11b;   // F2-k: stage 11b (same cycle as the first lookup cycle)
            reg [255:0] m16;   // F2-k: the 16 entries selected by the high 4 index bits (16 bits each)
            wire [3:0] ihi = {~q11[7], q11[6:4]};   // index = {~q11[7], q11[6:0]} (same as before)
            integer mj;
            reg signed [15:0] bb1, bb2, bb3, bb4, bb5, bb6, bb7, bb8, bb9, bb10;   // R1: bias pipelined with the row
            wire signed [41:0] pe2  = {p9, 1'b0};
            wire signed [41:0] tsh2 = pe2 >>> sr9;
            wire signed [49:0] pe50 = $signed({{8{pe2[41]}}, pe2});
            wire ov10h = (pe50 >= th2h), ov10l = (pe50 <= th2l);   // F2: in parallel with the shift
            wire signed [19:0] tt2  = t10 + 20'sd1 + $signed({{3{bb10[15]}}, bb10, 1'b0});     // round(t/2) + bias = (t + 1 + 2*bias) >>> 1
            wire signed [19:0] hv2  = tt2 >>> 1;
            wire signed [15:0] sat11 = out8
                ? ((hv2 > 20'sd127) ? 16'sd127 : (hv2 < -20'sd128) ? -16'sd128 : hv2[15:0])
                : ((hv2 > 20'sd32767) ? 16'sd32767 : (hv2 < -20'sd32768) ? -16'sd32768 : hv2[15:0]);

            reg signed [15:0] g12, o13;
            reg signed [19:0] w11; reg signed [23:0] a12, y24r; reg signed [17:0] a12c;   // a12c: a12 clamped to 18 bits, used only for the last block's sat16(a12 + resid) (same result, shorter path)
            reg signed [23:0] ac1, ac2, ac3, ac4, ac5, ac6, ac7, ac8, ac9, ac10, ac11;   // R3: accin pipelined with the row (aligned with resid)
            wire signed [24:0] a12n = $signed({{5{w11b[19]}}, w11b}) + $signed({ac11b[23], ac11b});   // F2-j: zeroing for the first block is already done in ac11; F2-k: uses stage 11b
            wire signed [23:0] a12s = (a12n > 25'sd8388607) ? 24'sd8388607 : (a12n < -25'sd8388608) ? -24'sd8388608 : a12n[23:0];
            reg signed [15:0] r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12;
            wire signed [17:0] a12cs = (a12n > 25'sd131071) ? 18'sd131071 : (a12n < -25'sd131072) ? -18'sd131072 : a12n[17:0];
            wire signed [18:0] f13 = $signed({a12c[17], a12c}) + $signed({{3{r12[15]}}, r12});   // r12 already zeroed according to res_en
            wire signed [15:0] fs13 = (f13 > 19'sd32767) ? 16'sd32767 : (f13 < -19'sd32768) ? -16'sd32768 : f13[15:0];
            wire [15:0]        lw = m16[q11b[3:0]*16 +: 16];   // F2-k: second cycle, the low 4 bits select 1 of the 16 entries (= lut[{~q11[7], q11[6:0]}])
            wire signed [7:0]  lv = lw[7:0];
            wire l16 = (lut16 === 1'b1);
            wire signed [15:0] g  = (gelu_en & out8) ? (l16 ? lw : {{8{lv[7]}}, lv}) : q11b;   // F2-k: q11b
            wire signed [16:0] s13 = $signed({g12[15], g12}) + $signed({r12[15], r12});
            wire signed [15:0] sat13 = (out8 && !(gelu_en && l16))
                ? ((s13 > 17'sd127) ? 16'sd127 : (s13 < -17'sd128) ? -16'sd128 : s13[15:0])
                : ((s13 > 17'sd32767) ? 16'sd32767 : (s13 < -17'sd32768) ? -16'sd32768 : s13[15:0]);

            always @(posedge clk) if (!GATE || en_ln) begin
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

                t6 <= ov6h ? 26'sd16777220 : ov6l ? -26'sd16777220 : tsh[25:0];
                m7 <= sat7;

                s8 <= s8n; c8 <= c8n;   // F2-m
                p9 <= s8 + c8;

                t10 <= ov10h ? 19'sd131076 : ov10l ? -19'sd131076 : tsh2[18:0];
                bb1 <= bias[i*16 +: 16]; bb2 <= bb1; bb3 <= bb2; bb4 <= bb3; bb5 <= bb4;
                bb6 <= bb5; bb7 <= bb6; bb8 <= bb7; bb9 <= bb8; bb10 <= bb9;
                q11 <= sat11;
                w11 <= hv2;
                q11b <= q11; w11b <= w11; ac11b <= ac11; r11b <= r11;   // F2-k: stage 11b
                for (mj = 0; mj < 16; mj = mj + 1) m16[mj*16 +: 16] <= lut[ihi*16 + mj];   // F2-k: first lookup cycle

                g12 <= g;
                a12 <= a12s; a12c <= a12cs;
                o13 <= (am == 2'd3) ? fs13 : sat13;
                y24r <= a12;

                r1 <= resid[i*16 +: 16];
                r2 <= r1; r3 <= r2; r4 <= r3; r5 <= r4; r6 <= r5; r7 <= r6;
                r8 <= r7; r9 <= r8; r10 <= r9; r11 <= r10; r12 <= res_en ? r11b : 16'sd0;   // timing: res_en select moved one stage earlier (res_en constant during a run)
                ac1 <= accin[i*24 +: 24]; ac2 <= ac1; ac3 <= ac2; ac4 <= ac3; ac5 <= ac4; ac6 <= ac5;
                ac7 <= ac6; ac8 <= ac7; ac9 <= ac8; ac10 <= ac9; ac11 <= (am == 2'd1) ? 24'sd0 : ac10;   // F2-j: zeroing of the first block's (am = 1) accumulate input moved one stage earlier (am constant during a run)
            end
            assign y[i*16 +: 16] = o13;
            assign y24[i*24 +: 24] = y24r;
        end
    endgenerate
endmodule
