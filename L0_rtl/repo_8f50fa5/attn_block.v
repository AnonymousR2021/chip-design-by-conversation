`timescale 1ns/1ps
// attn_block = kv_prep (RoPE + quantization + layout) + attn_top (QK^T -> softmax -> PxV).
//   Host loads: projection results (pm_* ports), the stage-2 static V column scales in the mult table (m port, address >= NB1), then start.
module attn_block #(
    parameter R = 4, parameter C = 4, parameter S = 2,
    parameter LAT = 4, parameter THR = 1, parameter NBUF = 4,
    parameter RNLUT = "rsqrt_lut.hex", parameter LUTFILE = "exp_lut.hex",
    parameter EXT_GEMM = 0
) (
    input clk, input rst,
    input [15:0] cfg_mtok, input [15:0] cfg_ntok, input [15:0] cfg_db, input [4:0] cfg_s2q,
    input [15:0] cfg_mb, input [15:0] cfg_ks1, input [15:0] cfg_nb1, input [15:0] cfg_ks2, input [15:0] cfg_nb2,
    input [15:0] cfg_npre, input [15:0] cfg_qoff, input [15:0] cfg_mlo, input [15:0] cfg_mhi,   // R1: general mask (see attn_top; 0 when unconnected)
    input [15:0] cfg_nvalid, input [4:0] cfg_s1a, input [4:0] cfg_s1b, input [4:0] cfg_s2b,
    input [31:0] cfg_wbase1, input [31:0] cfg_wbase2, input [15:0] cfg_mbase2, input cfg_wsrc,
    input cfg_p14, output gm_cfg_p14,   // N1b: 14-bit softmax probabilities (see attn_top; unconnected = 0)
    input cfg_afz,                      // R3b-2: fused softmax first pass (see attn_top; unconnected = 0)
    input gx_ow_we, input [19:0] gx_ow_wa, input [C*16-1:0] gx_ow_wd,
    input start, output reg busy, output reg done,
    output pv_ph,   // O1b (see attn_top)
    input pm_we, input [2:0] pm_sel, input [15:0] pm_waddr, input [C*16-1:0] pm_wdata,
    input h_m_we, input [15:0] h_m_waddr, input [C*16-1:0] h_m_wdata,
    input [15:0] o_raddr, output [C*16-1:0] o_rdata,
    input cfg_kvx, input [31:0] cfg_kxk, input [31:0] cfg_kxs, input [31:0] cfg_kxv,   // KV export (see kv_prep); not exported when unconnected
    output kx_we, output [31:0] kx_addr, output [S*C*4-1:0] kx_data,
    output [16-1:0] gm_cfg_ks,
    output [16-1:0] gm_cfg_mb,
    output [16-1:0] gm_cfg_nb,
    output [16-1:0] gm_cfg_nblk,
    output [5-1:0] gm_cfg_shift1,
    output gm_cfg_out8,
    output gm_cfg_int8,
    output gm_cfg_wsrc,
    output [32-1:0] gm_cfg_wbase,
    output [16-1:0] gm_cfg_mbase,
    output gm_cfg_rsrow,
    output gm_aw_we,
    output [16-1:0] gm_aw_row,
    output [16-1:0] gm_aw_addr,
    output [C*8-1:0] gm_aw_data,
    output gm_cfg_gelu,
    output gm_cfg_res,
    output gm_start,
    output gm_a_we,
    output [16-1:0] gm_a_wsel,
    output [16-1:0] gm_a_waddr,
    output [8-1:0] gm_a_wdata,
    output gm_d_we,
    output [32-1:0] gm_d_waddr,
    output [S*C*4-1:0] gm_d_wdata,
    output gm_r_we,
    output [16-1:0] gm_r_waddr,
    output [C*16-1:0] gm_r_wdata,
    output gm_rs_we,
    output [16-1:0] gm_rs_waddr,
    output [16-1:0] gm_rs_wdata,
    output gm_s2_we,
    output [16-1:0] gm_s2_waddr,
    output [5-1:0] gm_s2_wdata,
    output gm_s_we,
    output [32-1:0] gm_s_waddr,
    output [S*C*4-1:0] gm_s_wdata,
    output gm_m_we,
    output [16-1:0] gm_m_waddr,
    output [C*16-1:0] gm_m_wdata,
    output [16-1:0] gm_o_raddr,
    input gx_busy,
    input gx_done,
    input [C*16-1:0] gx_o_rdata
);
    wire kv_done;
    wire a_we; wire [15:0] a_wsel, a_waddr; wire [7:0] a_wdata;
    wire s_we, d_we, m_we, rs_we, s2_we;
    wire [31:0] s_waddr, d_waddr; wire [S*C*4-1:0] s_wdata, d_wdata;
    wire [15:0] m_waddr, rs_waddr, rs_wdata, s2_waddr; wire [C*16-1:0] m_wdata; wire [4:0] s2_wdata;
    reg kv_start, at_start;
    wire qa_we; wire [15:0] qa_row, qa_addr; wire [C*8-1:0] qa_data;   // P1: kv_prep -> attn_top wide-word Q row write
    wire at_done, at_busy;

    kv_prep #(.R(R), .C(C), .S(S)) kv (
        .clk(clk), .rst(rst), .cfg_mtok(cfg_mtok), .cfg_ntok(cfg_ntok), .cfg_db(cfg_db), .cfg_ks1(cfg_ks1), .cfg_ks2(cfg_ks2),
        .cfg_nb2(cfg_nb2), .cfg_s2q(cfg_s2q), .cfg_wsrc(cfg_wsrc), .cfg_wbase2(cfg_wbase2),
        .cfg_qkn(1'b0), .cfg_rh(16'(C / 2)), .cfg_nkc(16'd0), .cfg_nsa(5'd0), .cfg_nepsq(32'd0), .cfg_nsgq(5'd0), .cfg_nepsk(32'd0), .cfg_nsgk(5'd0),
        .start(kv_start), .done(kv_done),
        .pm_we(pm_we), .pm_sel(pm_sel), .pm_waddr(pm_waddr), .pm_wdata(pm_wdata),
        .a_we(a_we), .a_wsel(a_wsel), .a_waddr(a_waddr), .a_wdata(a_wdata),
        .qa_we(qa_we), .qa_row(qa_row), .qa_addr(qa_addr), .qa_data(qa_data),
        .s_we(s_we), .s_waddr(s_waddr), .s_wdata(s_wdata), .d_we(d_we), .d_waddr(d_waddr), .d_wdata(d_wdata),
        .m_we(m_we), .m_waddr(m_waddr), .m_wdata(m_wdata),
        .rs_we(rs_we), .rs_waddr(rs_waddr), .rs_wdata(rs_wdata), .s2_we(s2_we), .s2_waddr(s2_waddr), .s2_wdata(s2_wdata),
        .cfg_kvx(cfg_kvx), .cfg_kxk(cfg_kxk), .cfg_kxs(cfg_kxs), .cfg_kxv(cfg_kxv), .kx_we(kx_we), .kx_addr(kx_addr), .kx_data(kx_data)
    );
    attn_top #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .NBUF(NBUF), .LUTFILE(LUTFILE), .EXT_GEMM(EXT_GEMM)) at (
        .clk(clk), .rst(rst),
        .cfg_mb(cfg_mb), .cfg_ks1(cfg_ks1), .cfg_nb1(cfg_nb1), .cfg_ks2(cfg_ks2), .cfg_nb2(cfg_nb2), .cfg_nvalid(cfg_nvalid),
        .cfg_npre(cfg_npre), .cfg_qoff(cfg_qoff), .cfg_mlo(cfg_mlo), .cfg_mhi(cfg_mhi),
        .cfg_s1a(cfg_s1a), .cfg_s1b(cfg_s1b), .cfg_s2b(cfg_s2b),
        .cfg_wbase1(cfg_wbase1), .cfg_wbase2(cfg_wbase2), .cfg_mbase2(cfg_mbase2), .cfg_wsrc(cfg_wsrc), .cfg_p14(cfg_p14), .gm_cfg_p14(gm_cfg_p14), .cfg_afz(cfg_afz), .pv_ph(pv_ph), .gx_ow_we(gx_ow_we), .gx_ow_wa(gx_ow_wa), .gx_ow_wd(gx_ow_wd),
        .start(at_start), .busy(at_busy), .done(at_done),
        .a_we(a_we), .a_wsel(a_wsel), .a_waddr(a_waddr), .a_wdata(a_wdata),
        .x_aw_we(qa_we), .x_aw_row(qa_row), .x_aw_addr(qa_addr), .x_aw_data(qa_data),
        .d_we(d_we), .d_waddr(d_waddr), .d_wdata(d_wdata), .s_we(s_we), .s_waddr(s_waddr), .s_wdata(s_wdata),
        .rs_we(rs_we), .rs_waddr(rs_waddr), .rs_wdata(rs_wdata), .s2_we(s2_we), .s2_waddr(s2_waddr), .s2_wdata(s2_wdata),
        .m_we(m_we | h_m_we), .m_waddr(m_we ? m_waddr : h_m_waddr), .m_wdata(m_we ? m_wdata : h_m_wdata),
        .o_raddr(o_raddr), .o_rdata(o_rdata),
        .gm_cfg_ks(gm_cfg_ks), .gm_cfg_mb(gm_cfg_mb), .gm_cfg_nb(gm_cfg_nb), .gm_cfg_nblk(gm_cfg_nblk), .gm_cfg_shift1(gm_cfg_shift1), .gm_cfg_out8(gm_cfg_out8), .gm_cfg_int8(gm_cfg_int8), .gm_cfg_wsrc(gm_cfg_wsrc), .gm_cfg_wbase(gm_cfg_wbase), .gm_cfg_mbase(gm_cfg_mbase), .gm_cfg_rsrow(gm_cfg_rsrow), .gm_aw_we(gm_aw_we), .gm_aw_row(gm_aw_row), .gm_aw_addr(gm_aw_addr), .gm_aw_data(gm_aw_data), .gm_cfg_gelu(gm_cfg_gelu), .gm_cfg_res(gm_cfg_res), .gm_start(gm_start), .gm_a_we(gm_a_we), .gm_a_wsel(gm_a_wsel), .gm_a_waddr(gm_a_waddr), .gm_a_wdata(gm_a_wdata), .gm_d_we(gm_d_we), .gm_d_waddr(gm_d_waddr), .gm_d_wdata(gm_d_wdata), .gm_r_we(gm_r_we), .gm_r_waddr(gm_r_waddr), .gm_r_wdata(gm_r_wdata), .gm_rs_we(gm_rs_we), .gm_rs_waddr(gm_rs_waddr), .gm_rs_wdata(gm_rs_wdata), .gm_s2_we(gm_s2_we), .gm_s2_waddr(gm_s2_waddr), .gm_s2_wdata(gm_s2_wdata), .gm_s_we(gm_s_we), .gm_s_waddr(gm_s_waddr), .gm_s_wdata(gm_s_wdata), .gm_m_we(gm_m_we), .gm_m_waddr(gm_m_waddr), .gm_m_wdata(gm_m_wdata), .gm_o_raddr(gm_o_raddr), .gx_busy(gx_busy), .gx_done(gx_done), .gx_o_rdata(gx_o_rdata)
    );
    reg [2:0] bs;
    always @(posedge clk) begin
        if (rst) begin bs <= 0; busy <= 0; done <= 0; kv_start <= 0; at_start <= 0; end
        else begin
            kv_start <= 0; at_start <= 0;
            case (bs)
                0: if (start) begin busy <= 1; done <= 0; kv_start <= 1; bs <= 1; end
                1: bs <= 2;
                2: if (kv_done) begin at_start <= 1; bs <= 3; end
                3: bs <= 4;
                4: if (at_done) begin busy <= 0; done <= 1; bs <= 0; end
                default: bs <= 0;
            endcase
        end
    end
endmodule
