`timescale 1ns/1ps
// ---------------------------------------------------------------------------------------------
// rope: rotary position embedding, L pairs (xa, xb) per cycle (half-split style: xa = x[i], xb = x[i + d/2]), cos / sin in Q1.15.
//   ya = sat16( round( (xa*cos - xb*sin) / 2^15 ) ),  yb = sat16( round( (xb*cos + xa*sin) / 2^15 ) )   2 cycles of latency
// ---------------------------------------------------------------------------------------------
module rope #(parameter L = 4,
    parameter GATE = 0   // 1 = data registers updated only on valid cycles (same results, clock-gating friendly)
) (
    input clk, input rst, input valid_in,
    input [L*16-1:0] xa, input [L*16-1:0] xb, input [L*16-1:0] cs, input [L*16-1:0] sn,
    output reg valid_out, output [L*16-1:0] ya, output [L*16-1:0] yb
);
    reg v1;
    always @(posedge clk) begin
        if (rst) begin v1 <= 0; valid_out <= 0; end
        else begin v1 <= valid_in; valid_out <= v1; end
    end
    genvar g;
    generate
        for (g = 0; g < L; g = g + 1) begin : LN
            wire signed [15:0] a = xa[g*16 +: 16];
            wire signed [15:0] b = xb[g*16 +: 16];
            wire signed [15:0] c = cs[g*16 +: 16];
            wire signed [15:0] s = sn[g*16 +: 16];
            reg signed [31:0] pa, pb, pc, pd;
            reg signed [15:0] oa, ob;
            wire signed [33:0] ta = $signed({{2{pa[31]}}, pa}) - $signed({{2{pb[31]}}, pb}) + 34'sd16384;
            wire signed [33:0] tb = $signed({{2{pc[31]}}, pc}) + $signed({{2{pd[31]}}, pd}) + 34'sd16384;
            wire signed [33:0] ra = ta >>> 15;
            wire signed [33:0] rb = tb >>> 15;
            always @(posedge clk) begin
                if (!GATE || valid_in) begin pa <= a * c;  pb <= b * s;  pc <= b * c;  pd <= a * s; end
                if (!GATE || v1) begin
                    oa <= (ra > 34'sd32767) ? 16'sd32767 : (ra < -34'sd32768) ? -16'sd32768 : ra[15:0];
                    ob <= (rb > 34'sd32767) ? 16'sd32767 : (rb < -34'sd32768) ? -16'sd32768 : rb[15:0];
                end
            end
            assign ya[g*16 +: 16] = oa;
            assign yb[g*16 +: 16] = ob;
        end
    endgenerate
endmodule

// ---------------------------------------------------------------------------------------------
// geglu_mul: element-wise multiply of GeGLU. gq is the INT8 after GELU (looked up in the output fusion), u is the INT16 of the up branch,
//   y = sat16( round( gq * u / 2^sh ) )    2 cycles of latency. (sh given by the compiler from the scales of the two branches and the needs of the next quantization)
// ---------------------------------------------------------------------------------------------
module geglu_mul #(parameter L = 4, parameter GW = 8) (   // N1a: GW = gq width (16 = 16-bit activation table output; 8 = unchanged)
    input clk, input rst, input valid_in, input [4:0] sh,
    input [L*GW-1:0] gq, input [L*16-1:0] u,
    output reg valid_out, output [L*16-1:0] y
);
    reg v1;
    always @(posedge clk) begin
        if (rst) begin v1 <= 0; valid_out <= 0; end
        else begin v1 <= valid_in; valid_out <= v1; end
    end
    reg [4:0] sh_q;                            // shift amount aligned with the data (one cycle later)
    localparam PW = GW + 16;
    // R3b (timing fix): the saturation test does not wait for the shift result; 2p is compared directly against thresholds (which depend only on sh, registered together with sh_q):
    //   hv > 32767  <=>  2p >= 65535 << sh;   hv < -32768  <=>  2p < -(65537 << sh)  (verified exhaustively, results and latency unchanged)
    wire [63:0] thi64 = 64'd65535 << sh, tlo64 = 64'd65537 << sh;
    reg signed [PW+1:0] thi, tlo;
    always @(posedge clk) begin
        sh_q <= sh;
        thi <= (thi64 >= (64'd1 << PW)) ? $signed({2'b01, {PW{1'b0}}}) : $signed(thi64[PW+1:0]);
        tlo <= (tlo64 >= (64'd1 << PW)) ? -$signed({2'b01, {PW{1'b0}}}) : -$signed(tlo64[PW+1:0]);
    end
    genvar g;
    generate
        for (g = 0; g < L; g = g + 1) begin : LN
            // N1a-3 (timing fix): gq * u = gq * u_hi * 256 + gq * u_lo (u_hi signed high 8 bits, u_lo unsigned low 8 bits),
            //   the two partial products registered once, added the next cycle (previously the whole multiply was in the same cycle as the SRAM read); results and latency unchanged
            reg signed [GW+8:0] pl;
            reg signed [GW+7:0] ph;
            wire signed [PW-1:0] p = ($signed(ph) <<< 8) + pl;
            reg signed [15:0] o;
            wire signed [PW:0] pe = {p, 1'b0};
            wire signed [PW:0] ts = pe >>> sh_q;
            wire signed [PW+1:0] tt = ts + 1;
            wire signed [PW+1:0] hv = tt >>> 1;
            always @(posedge clk) begin
                pl <= $signed(gq[g*GW +: GW]) * $signed({1'b0, u[g*16 +: 8]});
                ph <= $signed(gq[g*GW +: GW]) * $signed(u[g*16 + 8 +: 8]);
                o <= ($signed({pe[PW], pe}) >= thi) ? 16'sd32767 : ($signed({pe[PW], pe}) < tlo) ? -16'sd32768 : hv[15:0];
            end
            assign y[g*16 +: 16] = o;
        end
    endgenerate
endmodule

// top for testing: the two units placed side by side, sharing one test and one simulation
module vec_misc_top #(parameter L = 4) (
    input clk, input rst,
    input r_valid, input [L*16-1:0] r_xa, input [L*16-1:0] r_xb, input [L*16-1:0] r_cs, input [L*16-1:0] r_sn,
    output r_valid_o, output [L*16-1:0] r_ya, output [L*16-1:0] r_yb,
    input m_valid, input [4:0] m_sh, input [L*8-1:0] m_gq, input [L*16-1:0] m_u,
    output m_valid_o, output [L*16-1:0] m_y
);
    rope #(.L(L)) u_r (.clk(clk), .rst(rst), .valid_in(r_valid), .xa(r_xa), .xb(r_xb), .cs(r_cs), .sn(r_sn),
                       .valid_out(r_valid_o), .ya(r_ya), .yb(r_yb));
    geglu_mul #(.L(L)) u_m (.clk(clk), .rst(rst), .valid_in(m_valid), .sh(m_sh), .gq(m_gq), .u(m_u),
                            .valid_out(m_valid_o), .y(m_y));
endmodule

// ---------------------------------------------------------------------------------------------
// rdiv_pipe (R3b): pipelined division accepting one per cycle, inv = floor(127 * 2^16 / m), 23-stage restoring division (results exactly equal to rowquant's bitwise division).
//   Input m >= 1 (the caller replaces 0 with 1 first), with a tag; after 23 cycles v_out = 1, with inv / m / tag.
// ---------------------------------------------------------------------------------------------
module rdiv_pipe #(parameter TW = 16) (
    input clk, input rst, input v_in, input [15:0] m, input [TW-1:0] tag,
    output v_out, output [22:0] inv, output [15:0] m_out, output [TW-1:0] tag_out
);
    localparam [22:0] NUM = 23'd8323072;       // 127 << 16
    reg [23:0] dr [0:23]; reg [15:0] dm [0:23]; reg [22:0] dq [0:23]; reg [TW-1:0] dt [0:23]; reg [23:1] dv;   // index 0 unused
    integer k;
    always @(posedge clk) begin
        if (rst) dv <= 0;
        else begin dv[1] <= v_in; for (k = 1; k < 23; k = k + 1) dv[k + 1] <= dv[k]; end
        dm[1] <= m; dt[1] <= tag;
    end
    genvar gk;
    generate
        for (gk = 0; gk < 23; gk = gk + 1) begin : DS
            wire [23:0] rin  = (gk == 0) ? 24'd0 : dr[gk];
            wire [15:0] min_ = (gk == 0) ? m : dm[gk];
            wire [22:0] qin  = (gk == 0) ? 23'd0 : dq[gk];
            wire        nb   = (NUM >> (22 - gk)) & 1;
            wire [23:0] rs   = {rin[22:0], nb};
            wire        g    = (rs >= {8'd0, min_});
            always @(posedge clk) begin
                if (gk > 0) begin dm[gk + 1] <= dm[gk]; dt[gk + 1] <= dt[gk]; end
                dr[gk + 1] <= g ? (rs - {8'd0, min_}) : rs;
                dq[gk + 1] <= qin | ({22'd0, g} << (22 - gk));
            end
        end
    endgenerate
    assign v_out = dv[23]; assign inv = dq[23]; assign m_out = dm[23]; assign tag_out = dt[23];
endmodule
