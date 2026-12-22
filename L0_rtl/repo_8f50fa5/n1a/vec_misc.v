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
    always @(posedge clk) sh_q <= sh;
    localparam PW = GW + 16;
    genvar g;
    generate
        for (g = 0; g < L; g = g + 1) begin : LN
            reg signed [PW-1:0] p;
            reg signed [15:0] o;
            wire signed [PW:0] pe = {p, 1'b0};
            wire signed [PW:0] ts = pe >>> sh_q;
            wire signed [PW+1:0] tt = ts + 1;
            wire signed [PW+1:0] hv = tt >>> 1;
            always @(posedge clk) begin
                p <= $signed(gq[g*GW +: GW]) * $signed(u[g*16 +: 16]);
                o <= (hv > 32767) ? 16'sd32767 : (hv < -32768) ? -16'sd32768 : hv[15:0];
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
