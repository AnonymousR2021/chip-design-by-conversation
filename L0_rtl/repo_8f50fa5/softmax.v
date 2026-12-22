`timescale 1ns/1ps
// softmax unit (two passes, L elements per cycle). Input x is INT16 Q8 fixed point (real value = x / 256, masked positions given -32768).
//   Outputs INT8 probabilities q (0..127) and the row's normalization factor 1/Z (mantissa zm, exponent ze):
//       p_i = e_i / Z_real,  e_i = exp((x_i - max) / 256),  q_i = round(127 * e_i)  (the max element is always 127, so q need not be divided by Z)
//       1/Z_real = zm * 2^-ze  (zm is 16 bits, range [2^15, 2^16);  Z_real = sum(e_i) >= 1)
//   The row scale rscale of the next (P x V) GEMM = zm, the exponent ze folded into that row's shift (so the output fusion needs a per-row shift2, added later in outfuse).
//   First pass: L per cycle (p1_valid=1), last cycle p1_last=1 -> m_ready=1 next cycle, mout = max(x).
//   Second pass: after m_ready=1, L per cycle (p2_valid=1), last cycle p2_last=1 -> q_valid=1 4 cycles later (q 8 bits per element, 0..127);
//           about 21 cycles after the last q, zready=1, zm / ze valid (accumulate, leading-1 detection, 17-cycle division).
//   exp(-d/256) = T1[d>>6] * T2[d&63] (two small tables + one multiply), e = 0 for d >= 3072; e is Q0.16, max 65535.
module softmax #(parameter L = 4, parameter LUTFILE = "exp_lut.hex",
    parameter GATE = 0,  // T1e-3: 1 = second-pass data registers updated only on valid cycles (same results, clock-gating friendly)
    parameter PIPE = 0,  // T1e-3: 1 = first-pass row max changed to a comparison tree with one more register stage (m_ready 1 cycle later; same results); the sum changed to an adder tree
    parameter QD = 0,    // P3: 2 = batch mode: first-pass rows numbered in order (cleared by bclr), each row's max stored in a table (NT entries, vrdy = ready);
                         //   the second pass looks up by p2_tag (inputs registered once first, q_valid 1 cycle later), rows can be back to back;
                         //   the 1/Z division changed into a 17-stage pipeline, each row's result given in row order as a z_valid pulse (z_m / z_e). 0 = unchanged.
    parameter NT = 16
) (
    input clk, input rst,
    input p1_valid, input p1_last, input [L*16-1:0] x1,
    output reg m_ready, output reg signed [15:0] mout,
    input p2_valid, input p2_last, input [L*16-1:0] x2,
    output reg q_valid, output reg [L*8-1:0] q,
    output reg zready, output reg [15:0] zm, output reg [5:0] ze,
    input bclr, input [$clog2(NT)-1:0] p2_tag, output [NT-1:0] vrdy,          // P3: QD=2 only
    output z_valid, output [15:0] z_m, output [5:0] z_e,                      // P3: QD=2 only
    output reg [L*16-1:0] q14,                                                // N1b: 14-bit probabilities round(16383 * e) (same cycle as q)
    input mx_en, input [15:0] mx_ext                                          // R3b-2: with QD=2, mx_en = 1: the second pass uses the externally given row max (same cycle as p2_valid), no table lookup
);
    reg [16:0] lut [0:111];
    initial $readmemh(LUTFILE, lut);

    // ---------------- first pass: row max ----------------
    reg signed [15:0] bm;
    integer i;
    always @* begin
        bm = $signed(x1[15:0]);
        for (i = 1; i < L; i = i + 1)
            if ($signed(x1[i*16 +: 16]) > bm) bm = $signed(x1[i*16 +: 16]);
    end
    // PIPE=1: the L-way max uses a comparison tree (depth log2 L), result registered once before the running max (previously an L-1-stage comparison chain)
    localparam LP = (L <= 1) ? 1 : (1 << $clog2(L));
    wire [LP*16-1:0] mt0;
    genvar gm;
    generate
        for (gm = 0; gm < LP; gm = gm + 1) begin : MT0
            assign mt0[gm*16 +: 16] = (gm < L) ? x1[gm*16 +: 16] : 16'h8000;
        end
    endgenerate
    function [15:0] smax(input [15:0] a, input [15:0] b);
        smax = ($signed(a) > $signed(b)) ? a : b;
    endfunction
    reg [LP*16-1:0] mtr; integer ml, mk;
    always @* begin
        mtr = mt0;
        for (ml = LP / 2; ml >= 1; ml = ml / 2)
            for (mk = 0; mk < ml; mk = mk + 1) mtr[mk*16 +: 16] = smax(mtr[(2*mk)*16 +: 16], mtr[(2*mk+1)*16 +: 16]);
    end
    reg signed [15:0] bm_r; reg pv_r, pl_r;
    always @(posedge clk) begin
        if (rst) begin pv_r <= 0; pl_r <= 0; end else begin pv_r <= p1_valid; pl_r <= p1_valid & p1_last; end
        if (!GATE || p1_valid) bm_r <= $signed(mtr[15:0]);
    end
    wire s1_v = PIPE ? pv_r : p1_valid;
    wire s1_l = PIPE ? pl_r : p1_last;
    wire signed [15:0] s1_m = PIPE ? bm_r : bm;
    reg signed [15:0] mrun;
    wire signed [15:0] mnew = (s1_m > mrun) ? s1_m : mrun;
    always @(posedge clk) begin
        if (rst) begin mrun <= -16'sd32768; mout <= 0; m_ready <= 0; end
        else if (s1_v) begin
            m_ready <= s1_l;
            if (s1_l) begin mout <= mnew; mrun <= -16'sd32768; end
            else mrun <= mnew;
        end
    end

    // P3 (QD=2): each row's max stored in a table in order
    localparam LT = (NT > 1) ? $clog2(NT) : 1;
    reg signed [15:0] tm [0:NT-1]; reg [NT-1:0] tvb; reg [LT-1:0] wptr;
    assign vrdy = tvb;
    always @(posedge clk) if (QD == 2) begin
        if (rst || bclr) begin wptr <= 0; tvb <= 0; end
        else if (s1_v && s1_l) begin tm[wptr] <= mnew; tvb[wptr] <= 1'b1; wptr <= wptr + 1'b1; end
    end
    // P3 (QD=2): second-pass inputs registered once first, and that row's max fetched by p2_tag at the same time
    reg p2v_b, p2l_b; reg [L*16-1:0] x2_b; reg signed [15:0] mo_b;
    always @(posedge clk) begin
        p2v_b <= !rst && p2_valid; p2l_b <= p2_valid && p2_last;
        if (p2_valid) begin x2_b <= x2; mo_b <= (mx_en === 1'b1) ? $signed(mx_ext) : tm[p2_tag]; end
    end
    wire p2v_u = (QD == 2) ? p2v_b : p2_valid;
    wire p2l_u = (QD == 2) ? p2l_b : p2_last;
    wire [L*16-1:0] x2_u = (QD == 2) ? x2_b : x2;
    wire signed [15:0] mo_u = (QD == 2) ? mo_b : mout;

    // ---------------- second pass: exp lookup + quantization + accumulation ----------------
    reg v1, v2, v3, l1, l2, l3, l4;
    reg [L*17-1:0] a1, b1;
    reg [L*34-1:0] pr;
    reg [L*16-1:0] ev;
    reg [22:0] zb;
    genvar g;
    generate
        for (g = 0; g < L; g = g + 1) begin : LN
            wire signed [16:0] dd = {mo_u[15], mo_u} - {x2_u[g*16+15], x2_u[g*16 +: 16]};
            wire [9:0] hi = dd[15:6];
            wire [5:0] lo = dd[5:0];
            wire [33:0] pr2 = pr[g*34 +: 34] + 34'd32768;
            wire [17:0] e17 = pr2[33:16];
            wire [23:0] qq = ev[g*16 +: 16] * 8'd127 + 24'd32768;
            wire [29:0] qq14 = {ev[g*16 +: 16], 14'd0} - {14'd0, ev[g*16 +: 16]} + 30'd32768;   // e * 16383 + 2^15
            always @(posedge clk) begin
                if (!GATE || p2v_u) begin
                    a1[g*17 +: 17] <= (hi < 10'd48) ? lut[hi[5:0]] : 17'd0;
                    b1[g*17 +: 17] <= lut[7'd48 + {1'b0, lo}];
                end
                if (!GATE || v1) pr[g*34 +: 34] <= a1[g*17 +: 17] * b1[g*17 +: 17];
                if (!GATE || v2) ev[g*16 +: 16] <= (e17 > 18'd65535) ? 16'hFFFF : e17[15:0];
                if (!GATE || v3) q[g*8 +: 8] <= qq[23:16];
                if (!GATE || v3) q14[g*16 +: 16] <= {2'b00, qq14[29:16]};
            end
        end
    endgenerate
    reg [22:0] zsumc;
    integer j;
    // PIPE=1: the L ev values summed with an adder tree (depth log2 L), previously an L-1-stage adder chain; same sum
    reg [LP*23-1:0] zt; integer zl, zk;
    always @* begin
        zsumc = 23'd0; zt = {LP*23{1'b0}};
        if (PIPE) begin
            for (zk = 0; zk < LP; zk = zk + 1) zt[zk*23 +: 23] = (zk < L) ? {7'd0, ev[zk*16 +: 16]} : 23'd0;
            for (zl = LP / 2; zl >= 1; zl = zl / 2)
                for (zk = 0; zk < zl; zk = zk + 1) zt[zk*23 +: 23] = zt[(2*zk)*23 +: 23] + zt[(2*zk+1)*23 +: 23];
            zsumc = zt[22:0];
        end else
            for (j = 0; j < L; j = j + 1) zsumc = zsumc + {7'd0, ev[j*16 +: 16]};
    end
    always @(posedge clk) begin
        if (!GATE || v3) zb <= zsumc;
        if (rst) begin v1 <= 0; v2 <= 0; v3 <= 0; q_valid <= 0; l1 <= 0; l2 <= 0; l3 <= 0; l4 <= 0; end
        else begin
            v1 <= p2v_u; v2 <= v1; v3 <= v2; q_valid <= v3;
            l1 <= p2v_u & p2l_u; l2 <= l1; l3 <= l2; l4 <= l3;
        end
    end
    reg [31:0] zacc, zfin; reg fin;
    wire [31:0] zaccn = zacc + {9'd0, zb};
    always @(posedge clk) begin
        if (rst) begin zacc <= 0; zfin <= 0; fin <= 0; end
        else begin
            fin <= 0;
            if (q_valid) begin
                if (l4) begin zfin <= zaccn; fin <= 1; zacc <= 0; end
                else zacc <= zaccn;
            end
        end
    end

    // ---------------- finish: leading-1 detection + normalization + 17-cycle division zm = floor(2^47 / zn) ----------------
    function [5:0] lead32(input [31:0] v);
        integer k;
        begin
            lead32 = 6'd0;
            for (k = 0; k < 32; k = k + 1) if (v[k]) lead32 = k;
        end
    endfunction
    reg        f1, st;
    reg [5:0]  e1, ereg;
    reg [31:0] zn;
    reg [32:0] rem;
    reg [16:0] quo;
    reg [4:0]  cnt;
    wire [32:0] rs  = {rem[31:0], 1'b0};
    wire        ge  = (rs >= {1'b0, zn});
    wire [32:0] rnx = ge ? (rs - {1'b0, zn}) : rs;
    wire [16:0] qfull = {quo[16:1], ge};
    always @(posedge clk) begin
        if (rst) begin f1 <= 0; st <= 0; zready <= 0; zm <= 0; ze <= 0; rem <= 0; quo <= 0; cnt <= 0; zn <= 1; e1 <= 0; ereg <= 0; end
        else begin
            if (p2_valid) zready <= 0;
            f1 <= fin;
            if (fin) e1 <= lead32(zfin);
            if (f1) begin
                zn <= zfin << (6'd31 - e1); ereg <= e1;
                rem <= 33'd1 << 30; quo <= 0; cnt <= 5'd16; st <= 1;
            end
            if (st) begin
                rem <= rnx;
                quo[cnt] <= ge;
                if (cnt == 0) begin
                    st <= 0; zready <= 1;
                    zm <= (qfull > 17'd65535) ? 16'hFFFF : qfull[15:0];
                    ze <= ereg;
                end
                cnt <= cnt - 5'd1;
            end
        end
    end

    // P3 (QD=2): 17-stage pipelined division (each step identical to the bitwise restoring division above), one z_valid per row
    generate if (QD == 2) begin : ZP
        reg f1p; reg [31:0] zf1; reg [5:0] e1p;
        reg [32:0] rm [0:17]; reg [31:0] zd [0:17]; reg [16:0] qd [0:17]; reg [5:0] ed [0:17]; reg [17:0] vd;
        always @(posedge clk) begin
            f1p <= !rst && fin;
            if (fin) begin zf1 <= zfin; e1p <= lead32(zfin); end
            vd[0] <= !rst && f1p;
            if (f1p) begin zd[0] <= zf1 << (6'd31 - e1p); rm[0] <= 33'd1 << 30; qd[0] <= 17'd0; ed[0] <= e1p; end
        end
        genvar k;
        for (k = 0; k < 17; k = k + 1) begin : DS
            wire [32:0] rsk = {rm[k][31:0], 1'b0};
            wire        gek = (rsk >= {1'b0, zd[k]});
            always @(posedge clk) begin
                vd[k+1] <= !rst && vd[k];
                if (vd[k]) begin
                    rm[k+1] <= gek ? (rsk - {1'b0, zd[k]}) : rsk;
                    qd[k+1] <= qd[k] | ({16'd0, gek} << (16 - k));
                    zd[k+1] <= zd[k]; ed[k+1] <= ed[k];
                end
            end
        end
        assign z_valid = vd[17];
        assign z_m = (qd[17] > 17'd65535) ? 16'hFFFF : qd[17][15:0];
        assign z_e = ed[17];
    end else begin : ZN
        assign z_valid = 1'b0; assign z_m = 16'd0; assign z_e = 6'd0;
    end endgenerate
endmodule
