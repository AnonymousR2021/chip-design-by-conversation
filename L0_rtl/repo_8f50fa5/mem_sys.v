`timescale 1ns/1ps
// mem_sys: shared storage subsystem (weights / g128 scales / KV cache). Design notes: Docs "memory system redesign notes".
//   Two stores: DRAM model (external LPDDR, latency LAT, one request every THR cycles) and SRAM model (on chip, latency SLAT, one per cycle).
//   Timing cycle-identical to the original dram_model inside gemm_top5.
//   NCH read channels, each store with its own round-robin arbitration (combinational, effective in the same cycle): with only one requesting channel rq_ready passes the store's ready straight through.
//   Responses carry the channel number through the store pipeline and come back on rs_v[i] / rs_d[i] of the original channel after LAT (SLAT) cycles.
//   Requirement: rq_src may not switch while a channel has outstanding requests; checked in simulation, violations print MEM_SYS_ERROR.
//   Write ports: dw_* (DRAM) / sw_* (SRAM); selection among several writers is done outside.
module ms_mem #(parameter BW = 32, parameter DEPTH = 4096, parameter LAT = 4, parameter THR = 1, parameter TW = 3) (
    input clk, input rst,
    input d_we, input [31:0] d_waddr, input [BW-1:0] d_wdata,
    input req_v, input [31:0] req_addr, input [TW-1:0] req_tag, output req_ready,
    output resp_v, output [BW-1:0] resp_d, output [TW-1:0] resp_tag
);
    reg [BW-1:0] mem [0:DEPTH-1];
    always @(posedge clk) if (d_we) mem[d_waddr] <= d_wdata;
    reg [15:0] thr_cnt;
    assign req_ready = (thr_cnt == 0);
    wire acc = req_v & req_ready;
    reg [BW-1:0] pd [0:LAT-1];
    reg [TW-1:0] pt [0:LAT-1];
    reg [LAT-1:0] pv;
    integer q;
    always @(posedge clk) begin
        if (rst) begin
            thr_cnt <= 0; pv <= 0;
        end else begin
            if (acc) thr_cnt <= THR - 1;
            else if (thr_cnt != 0) thr_cnt <= thr_cnt - 1;
            pv[0] <= acc;
            if (acc) begin pd[0] <= mem[req_addr]; pt[0] <= req_tag; end
            for (q = 1; q < LAT; q = q + 1) begin
                pv[q] <= pv[q-1];
                pd[q] <= pd[q-1];
                pt[q] <= pt[q-1];
            end
        end
    end
    assign resp_v = pv[LAT-1];
    assign resp_d = pd[LAT-1];
    assign resp_tag = pt[LAT-1];
endmodule

module ms_rr #(parameter N = 4, parameter TW = 3) (
    input clk, input rst,
    input [N-1:0] req, input accept,
    output reg any, output reg [TW-1:0] gid
);
    reg [TW-1:0] ptr;
    integer k, idx;
    always @* begin
        any = 1'b0; gid = {TW{1'b0}};
        for (k = N - 1; k >= 0; k = k - 1) begin
            idx = (ptr + k) % N;
            if (req[idx]) begin any = 1'b1; gid = idx; end
        end
    end
    always @(posedge clk) begin
        if (rst) ptr <= 0;
        else if (accept) ptr <= (gid == N - 1) ? {TW{1'b0}} : gid + 1'b1;
    end
endmodule

module mem_sys #(
    parameter BW = 32, parameter NCH = 5,
    parameter DDEPTH = 4096, parameter LAT = 4, parameter THR = 1,
    parameter SDEPTH = 4096, parameter SLAT = 1,
    parameter EXT_DRAM = 0      // 1 = DRAM off chip: read requests / responses / writes all go through the xd_* ports (whole-chip T1a); 0 = internal DRAM model (unchanged)
) (
    input clk, input rst,
    input dw_we, input [31:0] dw_addr, input [BW-1:0] dw_data,
    input sw_we, input [31:0] sw_addr, input [BW-1:0] sw_data,
    input [NCH-1:0] rq_v, input [NCH-1:0] rq_src, input [NCH*32-1:0] rq_addr,
    output [NCH-1:0] rq_ready,
    output [NCH-1:0] rs_v, output [NCH*BW-1:0] rs_d,
    // external DRAM ports (used when EXT_DRAM=1): request valid/ready + address + tag (= channel number); response valid + data + tag (in order per tag); write
    output xd_req_v, output [31:0] xd_req_addr, output [3:0] xd_req_tag, input xd_req_ready,
    input xd_resp_v, input [BW-1:0] xd_resp_d, input [3:0] xd_resp_tag,
    output xd_we, output [31:0] xd_waddr, output [BW-1:0] xd_wdata
);
    localparam TW = (NCH > 1) ? $clog2(NCH) : 1;
    wire [NCH-1:0] dreq = rq_v & ~rq_src;
    wire [NCH-1:0] sreq = rq_v & rq_src;
    wire d_any, s_any; wire [TW-1:0] d_gid, s_gid;
    wire d_rdy, s_rdy;
    ms_rr #(.N(NCH), .TW(TW)) rr_d (.clk(clk), .rst(rst), .req(dreq), .accept(d_any & d_rdy), .any(d_any), .gid(d_gid));
    ms_rr #(.N(NCH), .TW(TW)) rr_s (.clk(clk), .rst(rst), .req(sreq), .accept(s_any & s_rdy), .any(s_any), .gid(s_gid));
    wire [31:0] d_addr = rq_addr[d_gid*32 +: 32];
    wire [31:0] s_addr = rq_addr[s_gid*32 +: 32];
    genvar gi;
    generate for (gi = 0; gi < NCH; gi = gi + 1) begin : RDY
        assign rq_ready[gi] = (dreq[gi] && d_gid == gi && d_rdy) || (sreq[gi] && s_gid == gi && s_rdy);
    end endgenerate
    wire d_rv, s_rv; wire [BW-1:0] d_rd, s_rd; wire [TW-1:0] d_rt, s_rt;
    generate if (EXT_DRAM) begin : G_XD
        assign xd_req_v = d_any; assign xd_req_addr = d_addr; assign xd_req_tag = d_gid; assign d_rdy = xd_req_ready;
        assign d_rv = xd_resp_v; assign d_rd = xd_resp_d; assign d_rt = xd_resp_tag[TW-1:0];
        assign xd_we = dw_we; assign xd_waddr = dw_addr; assign xd_wdata = dw_data;
    end else begin : G_ID
        assign xd_req_v = 1'b0; assign xd_req_addr = 32'd0; assign xd_req_tag = 4'd0;
        assign xd_we = 1'b0; assign xd_waddr = 32'd0; assign xd_wdata = {BW{1'b0}};
        ms_mem #(.BW(BW), .DEPTH(DDEPTH), .LAT(LAT), .THR(THR), .TW(TW)) dram (
            .clk(clk), .rst(rst), .d_we(dw_we), .d_waddr(dw_addr), .d_wdata(dw_data),
            .req_v(d_any), .req_addr(d_addr), .req_tag(d_gid), .req_ready(d_rdy),
            .resp_v(d_rv), .resp_d(d_rd), .resp_tag(d_rt));
    end endgenerate
    ms_mem #(.BW(BW), .DEPTH(SDEPTH), .LAT(SLAT), .THR(1), .TW(TW)) sram (
        .clk(clk), .rst(rst), .d_we(sw_we), .d_waddr(sw_addr), .d_wdata(sw_data),
        .req_v(s_any), .req_addr(s_addr), .req_tag(s_gid), .req_ready(s_rdy),
        .resp_v(s_rv), .resp_d(s_rd), .resp_tag(s_rt));
    generate for (gi = 0; gi < NCH; gi = gi + 1) begin : RSP
        wire hd = d_rv && (d_rt == gi);
        wire hs = s_rv && (s_rt == gi);
        assign rs_v[gi] = hd | hs;
        assign rs_d[gi*BW +: BW] = hd ? d_rd : s_rd;
    end endgenerate
    // synthesis translate_off
    integer pend [0:NCH-1];
    reg psrc [0:NCH-1];
    integer ci;
    initial for (ci = 0; ci < NCH; ci = ci + 1) begin pend[ci] = 0; psrc[ci] = 0; end
    always @(posedge clk) if (!rst) begin
        for (ci = 0; ci < NCH; ci = ci + 1) begin
            if (rq_ready[ci] && pend[ci] - (rs_v[ci] ? 1 : 0) != 0 && psrc[ci] != rq_src[ci])
                $display("MEM_SYS_ERROR t=%0t ch%0d switched rq_src with %0d outstanding requests", $time, ci, pend[ci]);
            if (rq_ready[ci]) psrc[ci] = rq_src[ci];
            pend[ci] = pend[ci] + (rq_ready[ci] ? 1 : 0) - (rs_v[ci] ? 1 : 0);
        end
    end
    // synthesis translate_on
endmodule
