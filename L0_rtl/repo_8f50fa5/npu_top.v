`timescale 1ns/1ps
// npu_top: whole-chip top (whole-chip T1c). Only standard interfaces to the outside:
//   - APB3 slave (host / CPU): loads program, parameters, weights; starts; reads results and status; 32-bit registers, no wait states (PREADY = 1).
//   - AXI4 master (DRAM): read (AR/R) and write (AW/W/B), data width BW = S*C*4 bits, 1 beat each (ARLEN / AWLEN = 0), ID = internal read channel number.
//   - clock clk, active-low asynchronous reset rst_n (synchronous release inside), completion interrupt irq.
// Chip core = layer_loop (EXT_DRAM=1): command-stream controller + prefill engine + decode engine + on-chip storage; DRAM is off chip.
//
// APB registers (byte addresses):
//   0x00 CTRL    write: bit0 = 1 starts a program once (single-cycle pulse), bit1 = interrupt enable, bit2 = 1 clears the "done" flag
//   0x04 STATUS  read: bit0 busy, bit1 done (sticky, cleared by writing CTRL.bit2), bit2 AXI write buffer overflow (sticky, should never happen), bit3 interrupt enable
//   0x08 CYCLES  read: cycles from start to completion of the latest program
//   0x0C DCBUSY  read: cycles the decode engine was busy in the same program
//   0x10 P_ADDR / 0x14 P_DLO / 0x18 P_DHI: program memory write; writing P_DHI writes {P_DHI, P_DLO} to P_ADDR
//   0x20 H_SEL / 0x24 H_ADDR / 0x28 H_GO: host bus write (same as the original layer_loop's h_*); writing H_GO issues a one-cycle h_we, data = H_DATA
//   0x40 .. 0x5C H_DATA[0..7]: 256-bit host write data, low part first
//   0x60 O_RADDR / 0x64 DV_RADDR: result read addresses (GEMM output storage / decode vmem), synchronous read, data valid from the next cycle
//   0x80 .. 0xBC O_RDATA[0..15], 0xC0 .. 0xFC DV_RDATA[0..15]: read data (C*16 bits), low part first
// AXI read: read requests are first stored in a register stage, then issued (AXI requires the address to be held from ARVALID high until the handshake; the internal arbitration result may change every cycle), 1 extra cycle of latency.
// AXI write: internal writes have no backpressure, so they go into a write buffer first (WFD entries); while the write buffer is non-empty or write responses are outstanding, no new read requests are accepted (keeps write-before-read order).
module npu_top #(
    parameter R = 4, parameter C = 4, parameter S = 2,
    parameter LAT = 4, parameter THR = 1, parameter NBUF = 4, parameter QSD = 4096, parameter MAXNB = 256,
    parameter DDEPTH = 4096, parameter SDEPTH = 4096, parameter PTD = 1024, parameter DHG = 2, parameter DVD = 4096,
    parameter RNLUT = "rsqrt_lut.hex", parameter LUTFILE = "exp_lut.hex",
    parameter WFD = 16,                       // AXI write buffer depth
    parameter BW = S * C * 4,                 // DRAM data width (bits)
    parameter AXA = 32                        // AXI address width
) (
    input clk, input rst_n,
    // APB3 slave
    input psel, input penable, input pwrite, input [11:0] paddr, input [31:0] pwdata,
    output reg [31:0] prdata, output pready, output pslverr,
    // AXI4 master: read
    output arvalid, input arready, output [AXA-1:0] araddr, output [3:0] arid,
    output [7:0] arlen, output [2:0] arsize, output [1:0] arburst,
    input rvalid, output rready, input [BW-1:0] rdata, input [3:0] rid, input [1:0] rresp, input rlast,
    // AXI4 master: write
    output awvalid, input awready, output [AXA-1:0] awaddr, output [3:0] awid,
    output [7:0] awlen, output [2:0] awsize, output [1:0] awburst,
    output wvalid, input wready, output [BW-1:0] wdata, output [BW/8-1:0] wstrb, output wlast,
    input bvalid, output bready, input [3:0] bid, input [1:0] bresp,
    output irq
);
    // ---------------- reset: asynchronous assert, synchronous release ----------------
    reg [1:0] rs;
    always @(posedge clk or negedge rst_n)   // whole chip: written in if / else form so the synthesis tool recognizes the asynchronous reset (the original ?: form made Yosys report Multiple edge)
        if (!rst_n) rs <= 2'b11; else rs <= {rs[0], 1'b0};
    wire rst = rs[1];

    // ---------------- APB registers ----------------
    assign pready = 1'b1;
    assign pslverr = 1'b0;
    wire wr = psel && penable && pwrite;
    reg [15:0] p_addr_r; reg [31:0] p_dlo; reg [4:0] h_sel_r; reg [31:0] h_addr_r; reg [255:0] h_data_r;
    reg [15:0] o_raddr_r, dv_raddr_r;
    reg start_p, p_we_p, h_we_p; reg [63:0] p_data_r;
    reg irq_en, done_st, wovf, done_q;
    reg [31:0] cyc, dcb;
    wire core_busy, core_done, dc_busy;
    always @(posedge clk) begin
        start_p <= 1'b0; p_we_p <= 1'b0; h_we_p <= 1'b0;
        done_q <= rst ? 1'b0 : core_done;
        if (rst) begin
            irq_en <= 1'b0; done_st <= 1'b0; o_raddr_r <= 16'd0; dv_raddr_r <= 16'd0;
        end else begin
            // core done is a level (held until the next start): set only on the rising edge, otherwise it would be set again right after being cleared
            if (start_p) done_st <= 1'b0;
            else if (core_done && !done_q) done_st <= 1'b1;
            if (wr) case (paddr[11:2])
                10'h00: begin start_p <= pwdata[0]; irq_en <= pwdata[1]; if (pwdata[2]) done_st <= 1'b0; end
                10'h04: p_addr_r <= pwdata[15:0];
                10'h05: p_dlo <= pwdata;
                10'h06: begin p_data_r <= {pwdata, p_dlo}; p_we_p <= 1'b1; end
                10'h08: h_sel_r <= pwdata[4:0];
                10'h09: h_addr_r <= pwdata;
                10'h0A: h_we_p <= 1'b1;
                10'h18: o_raddr_r <= pwdata[15:0];
                10'h19: dv_raddr_r <= pwdata[15:0];
                default: if (paddr[11:5] == 7'h02) h_data_r[paddr[4:2]*32 +: 32] <= pwdata;   // 0x40 .. 0x5C
            endcase
        end
    end
    // cycle counter: cleared in the start cycle, counts while busy
    always @(posedge clk) begin
        if (rst || start_p) begin cyc <= 32'd0; dcb <= 32'd0; end
        else if (core_busy) begin cyc <= cyc + 32'd1; if (dc_busy) dcb <= dcb + 32'd1; end
    end
    assign irq = irq_en && done_st;

    // ---------------- chip core ----------------
    wire [C*16-1:0] o_rdata, dv_rdata;
    wire xd_req_v, xd_req_ready, xd_resp_v, xd_we;
    wire [31:0] xd_req_addr, xd_waddr; wire [3:0] xd_req_tag, xd_resp_tag;
    wire [BW-1:0] xd_resp_d, xd_wdata;
    layer_loop #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .NBUF(NBUF), .QSD(QSD), .MAXNB(MAXNB), .DDEPTH(DDEPTH), .SDEPTH(SDEPTH),
                 .PTD(PTD), .DHG(DHG), .DVD(DVD), .EXT_DRAM(1), .RNLUT(RNLUT), .LUTFILE(LUTFILE)) core (
        .clk(clk), .rst(rst),
        .p_we(p_we_p), .p_addr(p_addr_r), .p_data(p_data_r),
        .start(start_p), .busy(core_busy), .done(core_done),
        .h_we(h_we_p), .h_sel(h_sel_r), .h_addr(h_addr_r), .h_data(h_data_r),
        .o_raddr(o_raddr_r), .o_rdata(o_rdata), .dv_raddr(dv_raddr_r), .dv_rdata(dv_rdata),
        .xd_req_v(xd_req_v), .xd_req_addr(xd_req_addr), .xd_req_tag(xd_req_tag), .xd_req_ready(xd_req_ready),
        .xd_resp_v(xd_resp_v), .xd_resp_d(xd_resp_d), .xd_resp_tag(xd_resp_tag),
        .xd_we(xd_we), .xd_waddr(xd_waddr), .xd_wdata(xd_wdata), .dbg_dc_busy(dc_busy));

    // APB read
    localparam NW = (C * 16 + 31) / 32;
    always @* begin
        prdata = 32'd0;
        case (paddr[11:2])
            10'h01: prdata = {28'd0, irq_en, wovf, done_st, core_busy};
            10'h02: prdata = cyc;
            10'h03: prdata = dcb;
            default: begin
                if (paddr[11:6] == 6'h02 && paddr[5:2] < NW) prdata = o_rdata[paddr[5:2]*32 +: 32];          // 0x80 .. 0xBC
                if (paddr[11:6] == 6'h03 && paddr[5:2] < NW) prdata = dv_rdata[paddr[5:2]*32 +: 32];         // 0xC0 .. 0xFC
            end
        endcase
    end

    // ---------------- AXI write: write buffer + address / data channels + write response count ----------------
    localparam AW_ = $clog2(WFD);
    localparam [2:0] SZ = $clog2(BW / 8);
    reg [31:0] wf_a [0:WFD-1]; reg [BW-1:0] wf_d [0:WFD-1];
    reg [AW_:0] wf_n; reg [AW_-1:0] wf_h, wf_t;
    reg aw_done, w_done;                       // whether AW / W of the head entry have been accepted
    reg [7:0] b_pend;                          // writes issued without a write response yet
    wire wf_e = (wf_n == 0);
    wire aw_hs = awvalid && awready, w_hs = wvalid && wready;
    wire pop = !wf_e && (aw_done || aw_hs) && (w_done || w_hs);
    assign awvalid = !wf_e && !aw_done;
    assign wvalid = !wf_e && !w_done;
    assign awaddr = wf_a[wf_h] << SZ;
    assign wdata = wf_d[wf_h];
    assign awid = 4'd0; assign awlen = 8'd0; assign awsize = SZ; assign awburst = 2'b01;
    assign wstrb = {BW/8{1'b1}}; assign wlast = 1'b1; assign bready = 1'b1;
    always @(posedge clk) begin
        if (rst) begin wf_n <= 0; wf_h <= 0; wf_t <= 0; aw_done <= 1'b0; w_done <= 1'b0; b_pend <= 8'd0; wovf <= 1'b0; end
        else begin
            if (xd_we) begin
                if (wf_n == WFD && !pop) wovf <= 1'b1;
                else begin wf_a[wf_t] <= xd_waddr; wf_d[wf_t] <= xd_wdata; wf_t <= wf_t + 1'b1; end
            end
            wf_n <= wf_n + ((xd_we && !(wf_n == WFD && !pop)) ? 1 : 0) - (pop ? 1 : 0);
            if (pop) begin wf_h <= wf_h + 1'b1; aw_done <= 1'b0; w_done <= 1'b0; end
            else begin if (aw_hs) aw_done <= 1'b1; if (w_hs) w_done <= 1'b1; end
            b_pend <= b_pend + (pop ? 8'd1 : 8'd0) - (bvalid ? 8'd1 : 8'd0);
        end
    end

    // ---------------- AXI read ----------------
    wire wr_pend = !wf_e || (b_pend != 0) || xd_we;          // a write is still unfinished: do not accept new reads yet (write before read)
    reg arv_q; reg [31:0] ara_q; reg [3:0] arid_q;
    wire ar_take = (!arv_q || arready) && !wr_pend;            // accept the next one when the read request register frees up (or issues this cycle)
    assign xd_req_ready = ar_take;
    always @(posedge clk) begin
        if (rst) arv_q <= 1'b0;
        else if (ar_take) begin arv_q <= xd_req_v; ara_q <= xd_req_addr; arid_q <= xd_req_tag; end
        else if (arready) arv_q <= 1'b0;
    end
    assign arvalid = arv_q;
    assign araddr = ara_q << SZ;
    assign arid = arid_q; assign arlen = 8'd0; assign arsize = SZ; assign arburst = 2'b01;
    assign rready = 1'b1;
    assign xd_resp_v = rvalid; assign xd_resp_d = rdata; assign xd_resp_tag = rid;
endmodule
