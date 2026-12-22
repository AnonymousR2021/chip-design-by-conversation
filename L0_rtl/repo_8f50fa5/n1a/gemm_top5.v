`timescale 1ns/1ps
// Stage 3: gemm_top3 = gemm_top2's NBUF-deep ring weight buffer + tile4 (outfuse2):
//   - output/residual are 16-bit (INT16 residual stream); with out8=1 the output is sign-extended INT8
//   - two-level scaling: per-column mult (16-bit, loaded per column block nb) + per-row rscale (16-bit, loaded at the same address as the residual)
//   - configuration: cfg_shift1 (shift2 loaded per row) / cfg_out8 / cfg_gelu / cfg_res
//   - weight DRAM layout, DMA, generator and scheduler are the same as gemm_top2 (ring-buffer version)
module dram_model #(
    parameter BW = 32, parameter DEPTH = 4096, parameter LAT = 4, parameter THR = 1
) (
    input clk, input rst,
    input d_we, input [31:0] d_waddr, input [BW-1:0] d_wdata,
    input req_v, input [31:0] req_addr, output req_ready,
    output resp_v, output [BW-1:0] resp_d
);
    reg [BW-1:0] mem [0:DEPTH-1];
    always @(posedge clk) if (d_we) mem[d_waddr] <= d_wdata;
    reg [15:0] thr_cnt;
    assign req_ready = (thr_cnt == 0);
    wire acc = req_v & req_ready;
    reg [BW-1:0] pd [0:LAT-1];
    reg [LAT-1:0] pv;
    integer q;
    always @(posedge clk) begin
        if (rst) begin
            thr_cnt <= 0; pv <= 0;
        end else begin
            if (acc) thr_cnt <= THR - 1;
            else if (thr_cnt != 0) thr_cnt <= thr_cnt - 1;
            pv[0] <= acc;
            if (acc) pd[0] <= mem[req_addr];
            for (q = 1; q < LAT; q = q + 1) begin
                pv[q] <= pv[q-1];
                pd[q] <= pd[q-1];
            end
        end
    end
    assign resp_v = pv[LAT-1];
    assign resp_d = pd[LAT-1];
endmodule

// Synchronous-read RAM (mapped to an SRAM macro in synthesis): 1 write port + 1 read port; with re=1, rdata gives mem[raddr] the next cycle; same-cycle same-address read/write returns the old value.
// rdata is cleared when rst=1 (only read ports that need a reset value are connected to rst).
module sync_ram #(parameter W = 8, parameter DEPTH = 1024) (
    input clk, input rst,
    input we, input [$clog2(DEPTH)-1:0] waddr, input [W-1:0] wdata,
    input re, input [$clog2(DEPTH)-1:0] raddr, output reg [W-1:0] rdata
);
    reg [W-1:0] mem [0:DEPTH-1];
    always @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        if (rst) rdata <= 0;
        else if (re) rdata <= mem[raddr];
    end
endmodule

module gemm_top5 #(
    parameter R = 4, parameter C = 4, parameter S = 2,
    parameter LAT = 4, parameter THR = 1,
    parameter NBUF = 4, parameter AMAXD = 1024, parameter WMAXD = 256, parameter MAXNB = 64, parameter MAXBR = 1024,
    parameter DDEPTH = 4096, parameter SDEPTH = 4096, parameter SLAT = 1,
    parameter EXT_MEM = 0,         // 1: weight storage is in external mem_sys, accessed via the mr_* / ms_* ports (d_* / s_* write ports unused)
    parameter AGATE = 1            // T1d-2: 1 = array / output-fusion pipeline registers update only while a GEMM runs (busy | start) and freeze when idle (results and cycle counts unchanged)
) (
    input clk, input rst,
    input [15:0] cfg_ks, input [15:0] cfg_mb, input [15:0] cfg_nb, input [15:0] cfg_nblk,
    input [4:0] cfg_shift1, input cfg_out8, input cfg_int8, input cfg_wsrc,
    input [31:0] cfg_wbase, input [15:0] cfg_mbase, input cfg_rsrow,
    input aw_we, input [15:0] aw_row, input [15:0] aw_addr, input [C*8-1:0] aw_data, /* P1: aw_addr = word address, one word of C INT8 elements */ input cfg_gelu, input cfg_res,
    input start,
    output reg busy, output reg done,
    output reg [31:0] stall_cnt,
    input a_we, input [15:0] a_wsel, input [15:0] a_waddr, input [7:0] a_wdata,
    input d_we, input [31:0] d_waddr, input [S*C*4-1:0] d_wdata,
    input r_we, input [15:0] r_waddr, input [C*16-1:0] r_wdata,
    input rs_we, input [15:0] rs_waddr, input [15:0] rs_wdata,
    input s2_we, input [15:0] s2_waddr, input [4:0] s2_wdata,
    input s_we, input [31:0] s_waddr, input [S*C*4-1:0] s_wdata,
    input m_we, input [15:0] m_waddr, input [C*16-1:0] m_wdata,
    input [15:0] o_raddr, output [C*16-1:0] o_rdata,
    output mr_v, output mr_src, output [31:0] mr_addr, input mr_ready,
    input ms_rv, input [S*C*4-1:0] ms_rd
);
    localparam LV = (S > 1) ? $clog2(S) : 0;
    localparam D  = R + C + 1 + LV;
    localparam RW = (R > 1) ? (R - 2) : 0;
    localparam WB = NBUF * WMAXD;              // NBUF slots per W bank

    // ---------------- behavioral storage ----------------
    localparam AA  = $clog2(AMAXD);
    localparam U   = (S > 1) ? S / 2 : 1;                 // P1: elements per A address in INT8-weight mode
    localparam NG  = C / U;                               // number of U-byte groups in one word
    localparam LNG = (NG > 1) ? $clog2(NG) : 1;
    localparam LC  = $clog2(C);
    localparam AWD = (AMAXD * S + C - 1) / C;             // A storage depth in words (capacity >= original AMAXD*S elements)
    localparam AWW = $clog2(WB);
    localparam AMR = $clog2(MAXBR);
    localparam AMN = $clog2(MAXNB);

    // ---------------- DRAM + DMA ----------------
    wire req_ready; wire resp_v; wire [S*C*4-1:0] resp_d;
    reg dma_run;
    reg [15:0] iss_nb, iss_beat; reg [31:0] iss_addr;
    reg [15:0] wr_nb, wr_beat, wr_slot;
    reg [15:0] loaded_cnt, cons_cnt;
    wire issue_ok = dma_run && (iss_nb < cfg_nb) && (iss_nb < NBUF || (cons_cnt + NBUF >= iss_nb + 1));
    wire req_acc = issue_ok & req_ready;
    // external storage port (answered by mem_sys when EXT_MEM=1; these outputs unused when =0)
    assign mr_v = issue_ok;
    assign mr_src = cfg_wsrc;
    assign mr_addr = iss_addr;
    generate if (EXT_MEM == 0) begin : G_MEM
        wire d_rdy, d_rv, s_rdy, s_rv;
        wire [S*C*4-1:0] d_rd, s_rd;
        assign req_ready = cfg_wsrc ? s_rdy : d_rdy;
        // weight source 0: DRAM (behavioral model, configurable latency/throughput); 1: on-chip SRAM (weights resident, same interface, replaced by SRAM macros in synthesis)
        dram_model #(.BW(S*C*4), .DEPTH(DDEPTH), .LAT(LAT), .THR(THR)) dram (
            .clk(clk), .rst(rst), .d_we(d_we), .d_waddr(d_waddr), .d_wdata(d_wdata),
            .req_v(issue_ok & ~cfg_wsrc), .req_addr(iss_addr), .req_ready(d_rdy),
            .resp_v(d_rv), .resp_d(d_rd)
        );
        dram_model #(.BW(S*C*4), .DEPTH(SDEPTH), .LAT(SLAT), .THR(1)) sram (
            .clk(clk), .rst(rst), .d_we(s_we), .d_waddr(s_waddr), .d_wdata(s_wdata),
            .req_v(issue_ok & cfg_wsrc), .req_addr(iss_addr), .req_ready(s_rdy),
            .resp_v(s_rv), .resp_d(s_rd)
        );
        assign resp_v = d_rv | s_rv;
        assign resp_d = d_rv ? d_rd : s_rd;
    end else begin : G_XMEM
        assign req_ready = mr_ready;
        assign resp_v = ms_rv;
        assign resp_d = ms_rd;
    end endgenerate

    // ---------------- address generator ----------------
    reg run, wait_w, adv_p;
    reg [15:0] kk, mbc, nbc;
    reg [19:0] aadr, wadr, wbase;
    reg g_v, g_f, g_z;
    reg [C:0] advsh;                           // delay chain for column block read done (C+1 cycles)

    reg [R*20-1:0] ach;  reg [R-1:0] fch, vch, zch;
    reg [R*20-1:0] astg; reg [R-1:0] fstg, vstg, zstg;
    reg [C*20-1:0] wch;  reg [C-1:0] wvch, wzch;
    reg [C*20-1:0] wstg; reg [C-1:0] wvstg, wzstg;
    always @* begin
        astg = ach;  astg[19:0] = aadr;
        fstg = fch;  fstg[0] = g_f;
        vstg = vch;  vstg[0] = g_v;
        zstg = zch;  zstg[0] = g_z;
        wstg = wch;  wstg[19:0] = wadr;
        wvstg = wvch; wvstg[0] = g_v;
        wzstg = wzch; wzstg[0] = g_z;
    end

    reg [R-1:0] ao_f, ao_v, ao_z;
    reg [C-1:0] wo_v, wo_z;
    wire [S*R*8-1:0] rda_v;
    wire [S*C*4-1:0] rdw_v;
    integer ii, jj, ss;
    always @(posedge clk) begin
        if (rst) begin
            ach <= 0; fch <= 0; vch <= 0; zch <= 0; ao_f <= 0; ao_v <= 0; ao_z <= 0;
            wch <= 0; wvch <= 0; wzch <= 0; wo_v <= 0; wo_z <= 0;
        end else begin
            for (ii = 1; ii < R; ii = ii + 1) begin
                ach[ii*20 +: 20] <= astg[(ii-1)*20 +: 20];
                fch[ii] <= fstg[ii-1]; vch[ii] <= vstg[ii-1]; zch[ii] <= zstg[ii-1];
            end
            for (jj = 1; jj < C; jj = jj + 1) begin
                wch[jj*20 +: 20] <= wstg[(jj-1)*20 +: 20];
                wvch[jj] <= wvstg[jj-1]; wzch[jj] <= wzstg[jj-1];
            end
            ao_f <= fstg; ao_v <= vstg; ao_z <= zstg;
            wo_v <= wvstg; wo_z <= wzstg;
        end
    end

    wire [S*R*8-1:0] a_in_w;
    wire [S*C*5-1:0] b_in_w;
    genvar gs, gi, gj;
    generate
        for (gs = 0; gs < S; gs = gs + 1) begin : GAS
            for (gi = 0; gi < R; gi = gi + 1) begin : GAR
                assign a_in_w[(gs*R+gi)*8 +: 8] = (ao_v[gi] & ~ao_z[gi]) ? rda_v[(gs*R+gi)*8 +: 8] : 8'd0;
            end
            for (gj = 0; gj < C; gj = gj + 1) begin : GBC
                wire lo_pl = cfg_int8 & gs[0];     // INT8 mode: odd arrays = low 4-bit plane (unsigned)
                assign b_in_w[(gs*C+gj)*5 +: 5] = (wo_v[gj] & ~wo_z[gj])
                    ? {rdw_v[(gs*C+gj)*4 + 3] & ~lo_pl, rdw_v[(gs*C+gj)*4 +: 4]} : 5'd0;
            end
        end
    endgenerate

    // ---------------- scheduler ----------------
    wire gs_pulse = ao_f[0] & ao_v[0];
    reg [D-2:0] gsh;
    wire pre = gsh[D-2];
    reg [15:0] gcount;
    reg ract; reg [15:0] rrem; reg [19:0] ridx; reg [19:0] ridx_rs; reg rgarb;
    reg [15:0] mbq, nbq;
    wire [C*16-1:0] mult_r;
    wire [C*16-1:0] r_rd;
    wire [15:0] rs_rd;
    wire [4:0] s2_rd;
    reg [19:0] ocnt, ototal;
    wire rd_now = pre | ract;
    wire real_rd = pre ? (gcount != 0) : ~rgarb;

    wire row_valid; wire [7:0] row_idx;

    // ---------------- synchronous-read RAM banks ----------------
    wire [19:0] rs_ra = cfg_rsrow ? ridx_rs : ridx;
    wire [15:0] m_ra = nbq + cfg_mbase;
    wire m_re = pre && (gcount != 0) && !(start && !busy);
    genvar ga, gw, gq;
    generate
        // P1: A storage uses wide words. One SRAM per row; one word of C bytes = C consecutive INT8 activations of that row (each element stored once);
        //   the write port writes one whole word per cycle (vector modules rowquant / softmax produce exactly C per cycle). Read port: each row address a (unit = sk elements per cycle,
        //   INT8 weights sk = U = S/2, INT4 weights sk = 2U = S) is converted to "U-byte group" number g; word number = g / NG, offset within the word = g % NG;
        //   the SRAM is read only when the word number changes (output held), then a one-hot code selects this cycle's sk elements; in INT8 mode each element goes to both the high / low nibble arrays.
        //   The host port a_* keeps its original meaning (bank ga = (s, row), original address); it is converted to element positions and written with a byte mask.
        for (ga = 0; ga < R; ga = ga + 1) begin : AMB
            wire [19:0] ar = astg[ga*20 +: 20];
            wire [20:0] gfull = cfg_int8 ? {1'b0, ar} : {ar, 1'b0};
            wire [20:0] aw_w = gfull >> LNG;                        // word number
            wire [LNG-1:0] gi = gfull[LNG-1:0];                     // group number (LNG >= 1)
            reg [20:0] lw; reg lv; reg [NG-1:0] oh_q;
            wire are = !lv || (aw_w != lw);
            always @(posedge clk) begin
                if (rst || (start && !busy)) lv <= 1'b0;
                else if (are) begin lv <= 1'b1; lw <= aw_w; end
                oh_q <= {{(NG-1){1'b0}}, 1'b1} << gi;
            end
            // host byte write
            wire hit_a = a_we && ((a_wsel % R) == ga);
            wire [15:0] h_s = a_wsel / R;
            wire [31:0] h_e = cfg_int8 ? (a_waddr * U + h_s / 2) : (a_waddr * (2 * U) + h_s);
            wire hit_w = aw_we && (aw_row == ga);
            wire [C*8-1:0] rdw;
            sram_1r1w #(.W(C*8), .D(AWD), .MW(8)) m (
                .clk(clk), .re(are), .ra(aw_w[15:0]), .rd(rdw),
                .we(hit_a | hit_w), .wa(hit_a ? h_e[LC+15:LC] : aw_addr),
                .wd(hit_a ? {C{a_wdata}} : aw_data),
                .wm(hit_a ? ({{(C-1){1'b0}}, 1'b1} << h_e[LC-1:0]) : {C{1'b1}}));
            reg [U*8-1:0] sa, sb; integer q;
            always @* begin
                sa = 0; sb = 0;
                for (q = 0; q < NG; q = q + 1) begin
                    sa = sa | (rdw[q*U*8 +: U*8] & {(U*8){oh_q[q]}});
                    if (q + 1 < NG) sb = sb | (rdw[(q+1)*U*8 +: U*8] & {(U*8){oh_q[q]}});
                end
            end
            for (gq = 0; gq < S; gq = gq + 1) begin : AS
                if (gq < U) begin : LO
                    assign rda_v[(gq*R+ga)*8 +: 8] = cfg_int8 ? sa[(gq/2)*8 +: 8] : sa[gq*8 +: 8];
                end else begin : HI
                    assign rda_v[(gq*R+ga)*8 +: 8] = cfg_int8 ? sa[(gq/2)*8 +: 8] : sb[(gq-U)*8 +: 8];
                end
            end
        end
        for (gw = 0; gw < S*C; gw = gw + 1) begin : WMB                  // weight ring buffer: S*C banks (each INT4, depth WB)
            wire [31:0] wa32 = wr_slot * WMAXD + wr_beat;
            sync_ram #(.W(4), .DEPTH(WB)) m (
                .clk(clk), .rst(1'b0),
                .we(resp_v), .waddr(wa32[AWW-1:0]), .wdata(resp_d[gw*4 +: 4]),
                .re(1'b1), .raddr(wstg[(gw%C)*20 +: AWW]), .rdata(rdw_v[gw*4 +: 4])
            );
        end
    endgenerate
    sync_ram #(.W(C*16), .DEPTH(MAXBR)) rmem_i (
        .clk(clk), .rst(1'b0), .we(r_we), .waddr(r_waddr[AMR-1:0]), .wdata(r_wdata),
        .re(1'b1), .raddr(ridx[AMR-1:0]), .rdata(r_rd));
    sync_ram #(.W(16), .DEPTH(MAXBR)) rsmem_i (
        .clk(clk), .rst(1'b0), .we(rs_we), .waddr(rs_waddr[AMR-1:0]), .wdata(rs_wdata),
        .re(1'b1), .raddr(rs_ra[AMR-1:0]), .rdata(rs_rd));
    sync_ram #(.W(5), .DEPTH(MAXBR)) s2mem_i (
        .clk(clk), .rst(1'b0), .we(s2_we), .waddr(s2_waddr[AMR-1:0]), .wdata(s2_wdata),
        .re(1'b1), .raddr(rs_ra[AMR-1:0]), .rdata(s2_rd));
    sync_ram #(.W(C*16), .DEPTH(MAXNB)) mmem_i (
        .clk(clk), .rst(rst), .we(m_we & ~m_waddr[15] & ~m_waddr[14]), .waddr(m_waddr[AMN-1:0]), .wdata(m_wdata),   // bit15=1: write the activation table, not mult
        .re(m_re), .raddr(m_ra[AMN-1:0]), .rdata(mult_r));
    // R1: per-column bias table, read at the same address and cycle as the mult table. Write: m_waddr[15:14] = 01 writes entry m_waddr; = 11 clears all (valid bits cleared).
    //   Valid bits reset to 0: entries never written read as 0, so results are bit-identical to before.
    wire [C*16-1:0] bias_rd; reg [MAXNB-1:0] bvld; reg bv_r;
    sync_ram #(.W(C*16), .DEPTH(MAXNB)) bmem_i (
        .clk(clk), .rst(rst), .we(m_we & ~m_waddr[15] & m_waddr[14]), .waddr(m_waddr[AMN-1:0]), .wdata(m_wdata),
        .re(m_re), .raddr(m_ra[AMN-1:0]), .rdata(bias_rd));
    always @(posedge clk) begin
        if (rst || (m_we && m_waddr[15] && m_waddr[14])) bvld <= {MAXNB{1'b0}};
        else if (m_we && !m_waddr[15] && m_waddr[14]) bvld[m_waddr[AMN-1:0]] <= 1'b1;
        if (rst) bv_r <= 1'b0; else if (m_re) bv_r <= bvld[m_ra[AMN-1:0]];
    end
    wire [C*16-1:0] bias_r = bv_r ? bias_rd : {C*16{1'b0}};
    wire [C*16-1:0] y_o; wire yv_o; wire [7:0] yrow_o;
    // output storage omem: synchronous-read RAM; o_rdata is valid only *one cycle after* o_raddr is issued (the reader must align itself)
    wire o_we = yv_o && (ocnt >= R) && !rst && !(start && !busy);
    wire [19:0] o_wa = ocnt - R;
    sync_ram #(.W(C*16), .DEPTH(MAXBR)) omem_i (
        .clk(clk), .rst(1'b0), .we(o_we), .waddr(o_wa[AMR-1:0]), .wdata(y_o),
        .re(1'b1), .raddr(o_raddr[AMR-1:0]), .rdata(o_rdata));

    always @(posedge clk) begin
        if (rst) begin
            run <= 0; busy <= 0; done <= 0; kk <= 0; mbc <= 0; nbc <= 0; wait_w <= 0; adv_p <= 0;
            aadr <= 0; wadr <= 0; wbase <= 0; g_v <= 0; g_f <= 0; g_z <= 0;
            gsh <= 0; gcount <= 0; ract <= 0; rrem <= 0; ridx <= 0; ridx_rs <= 0; rgarb <= 0;
            mbq <= 0; nbq <= 0; ocnt <= 0; ototal <= 0; stall_cnt <= 0;
            dma_run <= 0; iss_nb <= 0; iss_beat <= 0; iss_addr <= 0; wr_nb <= 0; wr_beat <= 0; wr_slot <= 0;
            loaded_cnt <= 0; cons_cnt <= 0; advsh <= 0;
        end else begin
            gsh <= {gsh[D-3:0], gs_pulse};
            adv_p <= 0;
            advsh <= {advsh[C-1:0], adv_p};
            if (start && !busy) begin
                busy <= 1; done <= 0; run <= 1; kk <= 0; mbc <= 0; nbc <= 0;
                aadr <= 0; wadr <= 0; wbase <= 0; g_v <= 0; g_f <= 0; g_z <= 0; wait_w <= 1;
                gcount <= 0; ract <= 0; ridx <= 0; ridx_rs <= 0; rgarb <= 0; mbq <= 0; nbq <= 0; ocnt <= 0;
                ototal <= (cfg_nblk + 1) * R; stall_cnt <= 0;
                dma_run <= 1; iss_nb <= 0; iss_beat <= 0; iss_addr <= cfg_wbase; wr_nb <= 0; wr_beat <= 0; wr_slot <= 0;
                loaded_cnt <= 0; cons_cnt <= 0; advsh <= 0;
            end else begin
                // ---- DMA issue requests / receive data / release
                if (req_acc) begin
                    iss_addr <= iss_addr + 1;
                    if (iss_beat == cfg_ks - 1) begin
                        iss_beat <= 0; iss_nb <= iss_nb + 1;
                        if (iss_nb == cfg_nb - 1) dma_run <= 0;     // stop after the last request, so no stray requests are issued while idle if cfg_nb grows
                    end
                    else iss_beat <= iss_beat + 1;
                end
                if (resp_v) begin
                    if (wr_beat == cfg_ks - 1) begin
                        wr_beat <= 0; wr_nb <= wr_nb + 1; loaded_cnt <= loaded_cnt + 1;
                        wr_slot <= (wr_slot == NBUF-1) ? 0 : wr_slot + 1;
                    end else wr_beat <= wr_beat + 1;
                end
                if (advsh[C]) cons_cnt <= cons_cnt + 1;
                // ---- generator
                if (run) begin
                    if (g_z) begin
                        run <= 0; g_v <= 0; g_f <= 0; g_z <= 0;
                    end else if (wait_w) begin
                        stall_cnt <= stall_cnt + 1;
                        if (loaded_cnt > nbc) begin wait_w <= 0; g_v <= 1; g_f <= 1; end
                    end else if (kk == cfg_ks - 1) begin
                        kk <= 0;
                        if (mbc == cfg_mb - 1) begin
                            mbc <= 0; aadr <= 0; adv_p <= 1;
                            wbase <= (wbase == (NBUF-1)*WMAXD) ? 0 : wbase + WMAXD;
                            wadr  <= (wbase == (NBUF-1)*WMAXD) ? 0 : wbase + WMAXD;
                            if (nbc == cfg_nb - 1) begin
                                nbc <= 0; g_z <= 1; g_v <= 1; g_f <= 1;     // flush element
                            end else begin
                                nbc <= nbc + 1;
                                if (loaded_cnt > nbc + 16'd1) g_f <= 1;     // next column block ready, no bubble
                                else begin wait_w <= 1; g_v <= 0; g_f <= 0; end
                            end
                        end else begin
                            g_f <= 1; mbc <= mbc + 1; aadr <= aadr + 1; wadr <= wbase;
                        end
                    end else begin
                        kk <= kk + 1; g_f <= 0; aadr <= aadr + 1; wadr <= wadr + 1;
                    end
                end
                // ---- resid fetch / mult switch
                if (pre) begin
                    ract <= (R > 1); rrem <= RW; rgarb <= (gcount == 0); gcount <= gcount + 1;
                    if (gcount != 0) begin
                        if (mbq == cfg_mb - 1) begin mbq <= 0; nbq <= nbq + 1; end
                        else mbq <= mbq + 1;
                    end
                end else if (ract) begin
                    if (rrem == 0) ract <= 0; else rrem <= rrem - 1;
                end
                if (rd_now && real_rd) begin
                    ridx <= ridx + 1;
                    ridx_rs <= (ridx_rs + 1 >= cfg_mb * R) ? 20'd0 : ridx_rs + 20'd1;
                end
                // ---- output collection
                if (yv_o) begin
                    ocnt <= ocnt + 1;
                    if (ocnt + 1 == ototal) begin done <= 1; busy <= 0; end
                end
            end
        end
    end

    // N1a: activation table 16-bit output mode: mult write-port address bits 15:13 = 101 sets lut16 = m_wdata[0] (reset 0 = original 8-bit table); bit 13 = 0 is a table-entry write
    reg lut16;
    always @(posedge clk) begin
        if (rst) lut16 <= 1'b0;
        else if (m_we && m_waddr[15] && !m_waddr[14] && m_waddr[13]) lut16 <= m_wdata[0];
    end
    tile5 #(.R(R), .C(C), .S(S), .GATE(AGATE)) tile (
        .en(busy | start),
        .clk(clk), .rst(rst),
        .a_in(a_in_w), .f_in(ao_f), .v_in(ao_v), .b_in(b_in_w), .pass2(cfg_int8),
        .mult(mult_r), .bias(bias_r), .rscale(rs_rd), .shift1(cfg_shift1), .shift2(s2_rd), .out8(cfg_out8),
        .gelu_en(cfg_gelu), .res_en(cfg_res), .resid(r_rd),
        .lut_we(m_we & m_waddr[15] & ~m_waddr[14] & ~m_waddr[13]), .lut_waddr(m_waddr[7:0]), .lut_wdata(m_wdata[15:0]),   // activation table (GELU / SiLU ...)
        .lut16(lut16),
        .row_valid(row_valid), .row_idx(row_idx), .y_o(y_o), .yv_o(yv_o), .yrow_o(yrow_o)
    );
endmodule
