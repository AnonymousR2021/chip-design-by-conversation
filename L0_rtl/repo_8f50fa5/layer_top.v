`timescale 1ns/1ps
// layer_top: a complete Transformer layer (behavioral integration, bit-verifiable) = attn_layer (attention sublayer, incl. residual) + mlp_top (MLP sublayer, incl. residual).
//   attn_layer's output (pj_top's omem, layout (nb*MB+mb)*R+r) is copied beat by beat into mlp_top's xmem (layout [m*DB+b]), then mlp_top is started.
// Host bus: sel 0..13 same as attn_layer; 14 mlp.g, 15 mlp.b, 16 mlp.d, 17 mlp.s, 18 mlp.m. The output read port reads mlp_top's omem.
module layer_top #(
    parameter R = 4, parameter C = 4, parameter S = 2,
    parameter LAT = 4, parameter THR = 1, parameter NBUF = 4,
    parameter RNLUT = "rsqrt_lut.hex", parameter LUTFILE = "exp_lut.hex"
) (
    input clk, input rst,
    input [15:0] cfg_mb, input [15:0] cfg_db, input [15:0] cfg_h, input [15:0] cfg_dh,
    input [15:0] cfg_ks_nq, input [15:0] cfg_kc, input [31:0] cfg_epsk, input [4:0] cfg_sa, input [4:0] cfg_sg,
    input [4:0] cfg_s1q, input [4:0] cfg_s1k, input [4:0] cfg_s1v, input [4:0] cfg_nqs2,
    input [31:0] cfg_wbq, input [31:0] cfg_wbk, input [31:0] cfg_wbv,
    input [15:0] cfg_nvalid, input [4:0] cfg_s2q, input [4:0] cfg_s1a, input [4:0] cfg_s1b, input [4:0] cfg_s2b,
    input [15:0] cfg_ks1, input [15:0] cfg_nb1, input [15:0] cfg_ks2,
    input [15:0] cfg_ks_pj, input [4:0] cfg_s1o, input [4:0] cfg_s2o,
    input cfg_wsrc,
    input [15:0] cfg_nbf, input [15:0] cfg_ks_m, input [15:0] cfg_ks_f,
    input [4:0] cfg_m_nqs2, input [4:0] cfg_s2h, input [4:0] cfg_gsh,
    input [4:0] cfg_s1g, input [4:0] cfg_s1u, input [4:0] cfg_s1d,
    input [31:0] cfg_wbg, input [31:0] cfg_wbu, input [31:0] cfg_wbd, input cfg_i8,
    input start, output reg busy, output reg done,
    input h_we, input [4:0] h_sel, input [31:0] h_addr, input [((S*C*4 > C*16 ? S*C*4 : C*16) > 256 ? (S*C*4 > C*16 ? S*C*4 : C*16) : 256)-1:0] h_data /* F2-d: max(256, S*C*4, C*16) */,
    input [15:0] o_raddr, output [C*16-1:0] o_rdata
);
    wire [15:0] ha = h_addr[15:0];
    wire [C*16-1:0] hd16 = h_data[C*16-1:0];
    wire [S*C*4-1:0] hd4 = h_data[S*C*4-1:0];

    localparam L_IDLE = 0, L_AS = 1, L_AI1 = 2, L_AI2 = 3, L_AW = 4, L_CP = 5, L_MS = 6, L_MI1 = 7, L_MI2 = 8, L_MW = 9;
    reg [3:0] state;
    reg al_start, ml_start;
    reg [15:0] cn, cm, cr;
    wire al_done, al_busy, ml_done, ml_busy;
    wire [C*16-1:0] al_o, ml_o;
    assign o_rdata = ml_o;

    wire cp2_we = (state == L_CP);
    wire [31:0] al_ra32 = (cn * cfg_mb + cm) * R + cr;
    wire [31:0] cp2_a32 = (cm * R + cr) * cfg_db + cn;
    wire [15:0] cp2_addr = cp2_a32[15:0];
    wire [C*16-1:0] cp2_data = al_o;

    attn_layer #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .NBUF(NBUF), .RNLUT(RNLUT), .LUTFILE(LUTFILE)) al (
        .clk(clk), .rst(rst),
        .cfg_mb(cfg_mb),
        .cfg_db(cfg_db),
        .cfg_h(cfg_h),
        .cfg_dh(cfg_dh),
        .cfg_ks_nq(cfg_ks_nq),
        .cfg_kc(cfg_kc),
        .cfg_epsk(cfg_epsk),
        .cfg_sa(cfg_sa),
        .cfg_sg(cfg_sg),
        .cfg_s1q(cfg_s1q),
        .cfg_s1k(cfg_s1k),
        .cfg_s1v(cfg_s1v),
        .cfg_nqs2(cfg_nqs2),
        .cfg_wbq(cfg_wbq),
        .cfg_wbk(cfg_wbk),
        .cfg_wbv(cfg_wbv),
        .cfg_nvalid(cfg_nvalid),
        .cfg_s2q(cfg_s2q),
        .cfg_s1a(cfg_s1a),
        .cfg_s1b(cfg_s1b),
        .cfg_s2b(cfg_s2b),
        .cfg_ks1(cfg_ks1),
        .cfg_nb1(cfg_nb1),
        .cfg_ks2(cfg_ks2),
        .cfg_ks_pj(cfg_ks_pj),
        .cfg_s1o(cfg_s1o),
        .cfg_s2o(cfg_s2o),
        .cfg_wsrc(cfg_wsrc),
        .start(al_start), .busy(al_busy), .done(al_done),
        .h_we(h_we && h_sel < 5'd14), .h_sel(h_sel), .h_addr(h_addr), .h_data(h_data),
        .o_raddr(al_ra32[15:0]), .o_rdata(al_o)
    );

    mlp_top #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .NBUF(NBUF), .RNLUT(RNLUT)) ml (
        .clk(clk), .rst(rst),
        .cfg_mb(cfg_mb), .cfg_db(cfg_db), .cfg_nbf(cfg_nbf), .cfg_ks_m(cfg_ks_m), .cfg_ks_f(cfg_ks_f),
        .cfg_kc(cfg_kc), .cfg_epsk(cfg_epsk), .cfg_sa(cfg_sa), .cfg_sg(cfg_sg),
        .cfg_nq_s2(cfg_m_nqs2), .cfg_s2h(cfg_s2h), .cfg_gsh(cfg_gsh),
        .cfg_s1g(cfg_s1g), .cfg_s1u(cfg_s1u), .cfg_s1d(cfg_s1d),
        .cfg_wbase_g(cfg_wbg), .cfg_wbase_u(cfg_wbu), .cfg_wbase_d(cfg_wbd),
        .cfg_i8(cfg_i8), .cfg_wsrc(cfg_wsrc),
        .start(ml_start), .busy(ml_busy), .done(ml_done),
        .x_we(cp2_we), .x_waddr(cp2_addr), .x_wdata(cp2_data),
        .g_we(h_we && h_sel == 5'd14), .g_waddr(ha), .g_wdata(hd16),
        .b_we(h_we && h_sel == 5'd15), .b_waddr(ha), .b_wdata(hd16),
        .d_we(h_we && h_sel == 5'd16), .d_waddr(h_addr), .d_wdata(hd4),
        .s_we(h_we && h_sel == 5'd17), .s_waddr(h_addr), .s_wdata(hd4),
        .m_we(h_we && h_sel == 5'd18), .m_waddr(ha), .m_wdata(hd16),
        .o_raddr(o_raddr), .o_rdata(ml_o)
    );

    always @(posedge clk) begin
        if (rst) begin
            state <= L_IDLE; busy <= 0; done <= 0; al_start <= 0; ml_start <= 0; cn <= 0; cm <= 0; cr <= 0;
        end else begin
            al_start <= 0; ml_start <= 0;
            case (state)
                L_IDLE: if (start) begin busy <= 1; done <= 0; state <= L_AS; end
                L_AS: begin al_start <= 1; state <= L_AI1; end
                L_AI1: state <= L_AI2;
                L_AI2: state <= L_AW;
                L_AW: if (al_done) begin cn <= 0; cm <= 0; cr <= 0; state <= L_CP; end
                L_CP: begin
                    if (cr == R - 1) begin
                        cr <= 0;
                        if (cm == cfg_mb - 1) begin
                            cm <= 0;
                            if (cn == cfg_db - 1) begin cn <= 0; state <= L_MS; end
                            else cn <= cn + 1;
                        end else cm <= cm + 1;
                    end else cr <= cr + 1;
                end
                L_MS: begin ml_start <= 1; state <= L_MI1; end
                L_MI1: state <= L_MI2;
                L_MI2: state <= L_MW;
                L_MW: if (ml_done) begin busy <= 0; done <= 1; state <= L_IDLE; end
                default: state <= L_IDLE;
            endcase
        end
    end
endmodule
