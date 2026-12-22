`timescale 1ns/1ps
// RMSNorm / AdaRMSNorm / LayerNorm unit (fixed point, two passes, L elements per cycle).
//   cfg_ln = 0 (RMSNorm, cycle-identical to the original):
//     y[k] = sat16( round( round( x[k] * r ) * g[k] ) + b[k] ),   r = sqrt(K) / sqrt(sum(x^2) + epsk)
//     plain RMSNorm: g = (1 + weight), b = 0.   AdaRMSNorm: g = (1 + scale(t)), b = shift(t) (time-conditioned, can be precomputed into tables).
//   cfg_ln = 1 (LayerNorm, for SigLIP / ViT): subtract the mean first, the rest is the same:
//     mu = sat16( rsr(S * cfg_kinv, cfg_ks) ),  S = sum(x),  cfg_kinv ~= 2^cfg_ks / K (given by software, no division in hardware)
//     ssc = sum((x - mu)^2) = sum(x^2) - 2*mu*S + K*mu^2  (exact integer, computed directly from the first pass's sum(x^2) / S / K)
//     r = sqrt(K) / sqrt(ssc + epsk);  the second pass uses (x - mu) instead of x.
//   First pass: L INT16 per cycle (p1_valid=1), last cycle p1_last=1 -> ss = sum(x^2) (48 bits), S = sum(x), K;
//           after about 7 cycles (RMS) / 9 cycles (LN) rp (32-bit mantissa) and h (exponent) are available, ready=1.
//           t = ss (or ssc) + cfg_epsk (at least 1); t = (1+f) * 2^e, e = 2h + e0; rsqrt(t) = L[{e0, top 9 bits of f}] / 2^15 / 2^h (table lookup, no iteration);
//           rp = cfg_kc * L (cfg_kc = round(sqrt(K) * 2^C0) given by software for row length K).
//   Second pass: after ready=1, L (x2, g2, b2) per cycle (p2_valid=1), y_valid=1 6 cycles later:
//           n = clamp24( round( x' * rp / 2^(cfg_sa + h) ) ),  x' = x (RMS) or x - mu (LN);  y = clamp16( round( n * g / 2^cfg_sg ) + b )
//   Only one row at a time; rp / h / mu must stay unchanged during the second pass (they update only about 7~9 cycles after the next row's p1_last). cfg_ln is constant within a row.
// N1a: per-channel shift (instances with CHSH = 1, when cfg_chsh = 1 and RMS mode cfg_ln = 0): the residual is still stored as INT16, but each channel has its own power-of-2 scale,
//   x'[k] = x[k] << u[k] (u 0..7, u1 in the first pass, u2 in the second, given in the same cycle as x). The sum of squares uses x'^2 = x^2 << 2u (widened to 64 bits);
//   second pass n = clamp24(rsr(x' * rp, sa + h)) = clamp24(rsr(x * rp, sa + h - u)): multiplier size unchanged (x * rp), u merged into the right shift after the multiply
//   (N1a-2 timing fix: shifting before multiplying made a 25 x 33-bit multiplier, frequency dropped to ~610 MHz). Requires sa + h >= 7 (always true for sa = 13).
//   LayerNorm mode (cfg_ln = 1) does not use per-channel shift (u treated as 0). With cfg_chsh = 0 (or CHSH = 0) results and cycles are exactly as before. CHSH = 1 cannot be combined with QD = 2.
module rmsnorm #(parameter L = 4, parameter LUTFILE = "rsqrt_lut.hex",
    parameter GATE = 0,  // 1 = data registers updated only on valid cycles (same results, clock-gating friendly); 0 = unchanged (used by prefill)
    parameter PIPE = 0,  // 1 = first-pass L-way sums of squares / sums added pairwise and registered once (1 extra cycle of latency); 0 = unchanged
    parameter QD = 0,    // P3: 2 = batch mode: first-pass rows numbered in in-batch order 0, 1, 2 ... (cleared by bclr), each row's result (rp, h, mu) stored in a table (NT entries,
                         //   valid bits vrdy); the second pass looks up by p2_tag, inputs registered once first (y_valid 1 cycle later than before). The statistics pipeline already accepts one row per cycle.
    parameter NT = 16,
    parameter CHSH = 0   // N1a: 1 = supports per-channel shift (u1 / u2 / cfg_chsh), 0 = these inputs ignored (widths as before)
) (
    input clk, input rst,
    input [15:0] cfg_kc, input [31:0] cfg_epsk, input [4:0] cfg_sa, input [4:0] cfg_sg,
    input cfg_ln, input [31:0] cfg_kinv, input [5:0] cfg_ks,
    input p1_valid, input p1_last, input [L*16-1:0] x1,
    output reg ready, output reg [31:0] rp, output reg [4:0] h,
    input p2_valid, input [L*16-1:0] x2, input [L*16-1:0] g2, input [L*16-1:0] b2,
    output reg y_valid, output reg [L*16-1:0] y,
    input bclr, input [$clog2(NT)-1:0] p2_tag, output [NT-1:0] vrdy,  // P3: only used with QD=2
    input cfg_chsh, input [L*3-1:0] u1, input [L*3-1:0] u2,            // N1a: only used with CHSH=1
    input ssx_v, input [63:0] ssx                                       // O1c: the sum of squares of a row given directly (replaces the first pass, RMS mode; mutually exclusive with p1_last; unconnected = 0)
);
    localparam SQW = CHSH ? 46 : 32;                 // each square (x^2 << 2u)
    localparam LG  = (L <= 1) ? 1 : $clog2(L);
    localparam SUMW = CHSH ? (SQW + LG + 1) : 36;    // sum of squares of one cycle
    localparam ACW = CHSH ? 64 : 48;                 // sum of squares of one row
    wire chs = CHSH && (cfg_chsh === 1'b1) && !cfg_ln;   // per-channel shift used only in RMS mode
    reg [15:0] lut [0:1023];
    initial $readmemh(LUTFILE, lut);

    // ---------------- first pass: sum of squares (+ sum, count) ----------------
    reg [L*SQW-1:0] sqa; reg va, la;
    reg signed [19:0] sxa;
    reg signed [19:0] sxc;
    // N1a-3 (timing fix): the first stage only stores x^2 and u; the shift x'^2 = x^2 << 2u moved to the next stage (before the addition); results and cycles unchanged
    wire [L*SQW-1:0] x1q;                              // stored by the first stage: x^2 (zero-extended)
    reg  [L*3-1:0] ua;                                 // stored by the first stage: u (0 when per-channel shift is not used)
    wire [L*SQW-1:0] sqs;                              // x'^2 = x^2 << 2u (just x^2 when CHSH=0)
    genvar gx;
    generate for (gx = 0; gx < L; gx = gx + 1) begin : X1S
        wire signed [31:0] xx = $signed(x1[gx*16 +: 16]) * $signed(x1[gx*16 +: 16]);
        assign x1q[gx*SQW +: SQW] = xx;              // x^2 >= 0, zero-extended
        if (CHSH) begin : SH
            assign sqs[gx*SQW +: SQW] = sqa[gx*SQW +: SQW] << {ua[gx*3 +: 3], 1'b0};
        end else begin : NS
            assign sqs[gx*SQW +: SQW] = sqa[gx*SQW +: SQW];
        end
    end endgenerate
    integer l0;
    always @* begin
        sxc = 20'sd0;
        for (l0 = 0; l0 < L; l0 = l0 + 1) sxc = sxc + $signed(x1[l0*16 +: 16]);
    end
    integer l1;
    always @(posedge clk) begin
        if (!GATE || p1_valid) begin
            for (l1 = 0; l1 < L; l1 = l1 + 1)
                sqa[l1*SQW +: SQW] <= x1q[l1*SQW +: SQW];
            ua <= chs ? u1 : {(L*3){1'b0}};
            sxa <= sxc;
        end
        if (rst) begin va <= 0; la <= 0; end
        else begin va <= p1_valid; la <= p1_valid & p1_last; end
    end
    // PIPE=1: first add the L squares pairwise (L/2 partial sums, itself when L=1) and register once, take the total next cycle; the sum S is delayed one cycle likewise
    localparam LH = (L + 1) / 2;
    reg [LH*(SQW+1)-1:0] sqp; reg vp, lp;
    reg signed [19:0] sxp;
    integer lq;
    always @(posedge clk) begin
        if (rst) begin vp <= 0; lp <= 0; end else begin vp <= va; lp <= la; end
        if (va) begin
            for (lq = 0; lq < LH; lq = lq + 1)
                sqp[lq*(SQW+1) +: SQW+1] <= {1'b0, sqs[(2*lq)*SQW +: SQW]} + ((2*lq + 1 < L) ? {1'b0, sqs[(2*lq+1)*SQW +: SQW]} : {(SQW+1){1'b0}});
            sxp <= sxa;
        end
    end
    reg [SUMW-1:0] sumc;
    integer l2;
    always @* begin
        sumc = {SUMW{1'b0}};
        if (PIPE) for (l2 = 0; l2 < LH; l2 = l2 + 1) sumc = sumc + sqp[l2*(SQW+1) +: SQW+1];
        else for (l2 = 0; l2 < L; l2 = l2 + 1) sumc = sumc + sqs[l2*SQW +: SQW];
    end
    wire s_v = PIPE ? vp : va;
    wire s_l = PIPE ? lp : la;
    wire signed [19:0] s_x = PIPE ? sxp : sxa;
    reg [SUMW-1:0] bs; reg vb, lb;
    reg signed [19:0] bsx;
    always @(posedge clk) begin
        if (!GATE || s_v) begin bs <= sumc; bsx <= s_x; end
        if (rst) begin vb <= 0; lb <= 0; end
        else begin vb <= s_v; lb <= s_l; end
    end
    reg [ACW-1:0] acc, ssf; reg fin;
    reg signed [39:0] accS, Sf;
    reg [15:0] kcnt, Kf;
    wire [ACW-1:0] accn = acc + bs;
    wire signed [39:0] accSn = accS + bsx;
    always @(posedge clk) begin
        if (rst) begin acc <= 0; fin <= 0; ssf <= 0; accS <= 0; Sf <= 0; kcnt <= 0; Kf <= 0; end
        else begin
            fin <= 0;
            if (ssx_v === 1'b1) begin ssf <= ssx[ACW-1:0]; fin <= 1; end
            else if (vb) begin
                if (lb) begin
                    ssf <= accn; fin <= 1; acc <= 0;
                    Sf <= accSn; accS <= 0;
                    Kf <= kcnt + L; kcnt <= 0;
                end else begin
                    acc <= accn; accS <= accSn; kcnt <= kcnt + L;
                end
            end
        end
    end

    // ---------------- LN: mean and centered sum of squares (2 cycles, inserted only when cfg_ln=1) ----------------
    reg fa, fb;
    reg signed [15:0] mu_r, mu_use;
    reg [ACW-1:0] ssc_r;
    wire signed [79:0] mprod = Sf * $signed({1'b0, cfg_kinv});
    wire signed [79:0] mp2   = (mprod <<< 1) >>> cfg_ks;
    wire signed [79:0] mrs   = (mp2 + 1) >>> 1;
    wire signed [15:0] mu_c  = (mrs > 32767) ? 16'sh7fff : (mrs < -32768) ? 16'sh8000 : mrs[15:0];
    reg [ACW-1:0] ssf_a; reg signed [39:0] Sf_a; reg [15:0] Kf_a;      // P3: travel with this row (in batches the next row's fin may already have overwritten Sf/ssf/Kf)
    reg signed [15:0] mud [0:4];                                    // P3: mu advances stage by stage with the pipeline, mud[4] taken at f4
    wire signed [95:0] sscs  = $signed({16'd0, ssf_a}) - 96'sd2 * mu_r * Sf_a + $signed({1'b0, Kf_a}) * mu_r * mu_r;
    always @(posedge clk) begin
        if (rst) begin fa <= 0; fb <= 0; end
        else begin fa <= fin; fb <= fa; end
        if (fin) begin mu_r <= mu_c; ssf_a <= ssf; Sf_a <= Sf; Kf_a <= Kf; end   // stage A
        mud[0] <= mu_r; mud[1] <= mud[0]; mud[2] <= mud[1]; mud[3] <= mud[2]; mud[4] <= mud[3];
        if (fa) ssc_r <= sscs[ACW-1:0];               // stage B (sum((x-mu)^2) >= 0)
    end

    // ---------------- finish: rsqrt lookup ----------------
    function [5:0] lead(input [ACW-1:0] v);
        integer k;
        begin
            lead = 6'd0;
            for (k = 0; k < ACW; k = k + 1) if (v[k]) lead = k;
        end
    endfunction
    reg f1, f2, f3, f4, f5;
    reg [ACW-1:0] t1, t2;
    reg [5:0]  e2;
    reg [9:0]  lidx; reg [4:0] h3, h4;
    reg [15:0] lv;
    wire [ACW-1:0] tsrc = cfg_ln ? ssc_r : ssf;
    localparam LT = (NT > 1) ? $clog2(NT) : 1;
    reg [31:0] trp [0:NT-1]; reg [4:0] th [0:NT-1]; reg signed [15:0] tmu [0:NT-1]; reg [NT-1:0] tvb; reg [LT-1:0] wptr;
    assign vrdy = tvb;
    wire [ACW-1:0] tsum = tsrc + cfg_epsk;
    wire [ACW-1:0] tfix = (tsum == 0) ? 1 : tsum;
    wire [ACW-1:0] tnorm = t2 << (ACW - 1 - e2);
    always @(posedge clk) begin
        if (rst) begin f1 <= 0; f2 <= 0; f3 <= 0; f4 <= 0; f5 <= 0; ready <= 0; end
        else begin
            f1 <= cfg_ln ? fb : fin; f2 <= f1; f3 <= f2; f4 <= f3; f5 <= f4;
            if ((p1_valid & p1_last) || (ssx_v === 1'b1)) ready <= 0;
            if (f4) ready <= 1;
        end
        if (!GATE || (cfg_ln ? fb : fin)) t1 <= tfix;                    // stage 1 (RMS: one cycle after fin; LN: one cycle after fb)
        if (!GATE || f1) begin t2 <= t1; e2 <= lead(t1); end               // stage 2
        if (!GATE || f2) begin lidx <= {e2[0], tnorm[ACW-2 -: 9]}; h3 <= e2[5:1]; end   // stage 3
        if (!GATE || f3) begin lv <= lut[lidx]; h4 <= h3; end              // stage 4
        if (f4) begin rp <= cfg_kc * lv; h <= h4; mu_use <= cfg_ln ? mud[4] : 16'sd0; end   // stage 5
        // P3 (QD=2): results stored in a table in in-batch order
        if (QD == 2) begin
            if (rst || bclr) begin wptr <= 0; tvb <= 0; end
            else if (f4) begin trp[wptr] <= cfg_kc * lv; th[wptr] <= h4; tmu[wptr] <= cfg_ln ? mud[4] : 16'sd0; tvb[wptr] <= 1'b1; wptr <= wptr + 1'b1; end
        end
    end

    // ---------------- second pass: (mean subtraction) normalization + gain + bias (6-stage pipeline) ----------------
    reg [L*16-1:0] gd1, gd2, gd3, bd1, bd2, bd3, bd4, bd5;
    reg s1, s2, s3, s4, s5;
    wire [5:0] sh1 = {1'b0, cfg_sa} + {1'b0, h};
    // P3 (QD=2): second-pass inputs registered once first, and this row's rp / shift / mean fetched by p2_tag at the same time
    reg p2v_b; reg [L*16-1:0] x2_b, g2_b, b2_b; reg [L*3-1:0] u2_b; reg [31:0] rp_b; reg [5:0] sh1_b, sh1_c; reg signed [15:0] mu_b;
    always @(posedge clk) begin
        p2v_b <= !rst && p2_valid;
        if (p2v_b) sh1_c <= sh1_b;                    // the shift is only used one stage after the multiply (s1), so it travels with this cycle
        if (p2_valid) begin x2_b <= x2; g2_b <= g2; b2_b <= b2; u2_b <= u2; rp_b <= trp[p2_tag]; sh1_b <= {1'b0, cfg_sa} + {1'b0, th[p2_tag]}; mu_b <= tmu[p2_tag]; end
    end
    wire p2v_u = (QD == 2) ? p2v_b : p2_valid;
    wire [L*16-1:0] x2_u = (QD == 2) ? x2_b : x2, g2_u = (QD == 2) ? g2_b : g2, b2_u = (QD == 2) ? b2_b : b2;
    wire [L*3-1:0] u2_u = (QD == 2) ? u2_b : u2;
    wire signed [15:0] mu_u = (QD == 2) ? mu_b : mu_use;
    always @(posedge clk) begin
        gd1 <= g2_u; bd1 <= b2_u;                     // F1b: no enable on the first stage (p2v drives the enables of L*dozens of flip-flops, the slowest path for wide L); the next stage is still gated by s1, results unchanged
        if (!GATE || s1) begin gd2 <= gd1; bd2 <= bd1; end
        if (!GATE || s2) begin gd3 <= gd2; bd3 <= bd2; end
        if (!GATE || s3) bd4 <= bd3;
        if (!GATE || s4) bd5 <= bd4;
        if (rst) begin s1 <= 0; s2 <= 0; s3 <= 0; s4 <= 0; s5 <= 0; y_valid <= 0; end
        else begin s1 <= p2v_u; s2 <= s1; s3 <= s2; s4 <= s3; s5 <= s4; y_valid <= s5; end
    end
    genvar g;
    generate
        for (g = 0; g < L; g = g + 1) begin : LN
            // PIPE=1 (timing V1b3): rp, shift amount and gain shift stored once per lane one cycle after rp updates (the second pass starts at least 2 cycles later anyway), keep prevents merging
            wire [31:0] rp_u; wire [5:0] sh1_u; wire [4:0] sg_u;
            if (QD == 2) begin : QB                        // batch mode: values of the row traveling with the data in each cycle
                assign rp_u = rp_b; assign sh1_u = sh1_c; assign sg_u = cfg_sg;
            end else if (PIPE) begin : PL
                (* keep *) reg [31:0] rp_l; (* keep *) reg [5:0] sh1_l; (* keep *) reg [4:0] sg_l;
                (* keep *) always @(posedge clk) if (f5) begin rp_l <= rp; sh1_l <= sh1; sg_l <= cfg_sg; end
                assign rp_u = rp_l; assign sh1_u = sh1_l; assign sg_u = sg_l;
            end else begin : NP
                assign rp_u = rp; assign sh1_u = sh1; assign sg_u = cfg_sg;
            end
            wire [2:0] uu2 = chs ? u2_u[g*3 +: 3] : 3'd0;
            wire signed [16:0] xs = cfg_ln ? ($signed(x2_u[g*16 +: 16]) - mu_u) : $signed(x2_u[g*16 +: 16]);
            reg signed [49:0] pA;
            reg [2:0] ud;                                            // N1a-2: u stored in the same cycle as the product; the right shift sa + h - u computed the next cycle (same time as the original read of sh1_u)
            wire [5:0] sha = (sh1_u >= {3'd0, ud}) ? sh1_u - {3'd0, ud} : 6'd0;
            wire signed [50:0] pe  = {pA, 1'b0};
            wire signed [50:0] tsh = pe >>> (CHSH ? sha : sh1_u);
            always @(posedge clk) ud <= uu2;
            reg signed [25:0] tq;
            wire signed [26:0] tt  = tq + 27'sd1;
            wire signed [26:0] hv  = tt >>> 1;
            reg signed [23:0] n3;
            reg signed [39:0] p4;
            wire signed [40:0] pe2  = {p4, 1'b0};
            wire signed [40:0] tsh2 = pe2 >>> sg_u;
            reg signed [18:0] t5;
            wire signed [19:0] tt2 = t5 + 20'sd1;
            wire signed [19:0] hv2 = tt2 >>> 1;
            wire signed [15:0] bs6 = bd5[g*16 +: 16];
            wire signed [20:0] s6  = hv2 + bs6;
            always @(posedge clk) begin
                pA <= xs * $signed({1'b0, rp_u});
                if (!GATE || s1) tq <= (tsh > 51'sd16777220) ? 26'sd16777220 : (tsh < -51'sd16777220) ? -26'sd16777220 : tsh[25:0];
                if (!GATE || s2) n3 <= (hv > 27'sd8388607) ? 24'sd8388607 : (hv < -27'sd8388608) ? -24'sd8388608 : hv[23:0];
                if (!GATE || s3) p4 <= n3 * $signed(gd3[g*16 +: 16]);
                if (!GATE || s4) t5 <= (tsh2 > 41'sd131076) ? 19'sd131076 : (tsh2 < -41'sd131076) ? -19'sd131076 : tsh2[18:0];
                if (!GATE || s5) y[g*16 +: 16] <= (s6 > 21'sd32767) ? 16'sd32767 : (s6 < -21'sd32768) ? -16'sd32768 : s6[15:0];
            end
        end
    endgenerate
endmodule
