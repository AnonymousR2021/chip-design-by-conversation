`timescale 1ns/1ps
// npu_board: simulation "board" = npu_top (chip) + AXI4 DRAM model (slave). The test test_top.py touches only APB, clock, reset and interrupt.
//   DRAM model: accepts one read address every THR cycles, returns in order after LAT cycles (with RID); write address and write data accepted in the same cycle, write response the next cycle.
module npu_board #(
    parameter R = 4, parameter C = 4, parameter S = 2,
    parameter LAT = 4, parameter THR = 1, parameter NBUF = 4, parameter QSD = 4096, parameter MAXNB = 256,
    parameter DDEPTH = 4096, parameter SDEPTH = 4096, parameter PTD = 1024, parameter DHG = 2, parameter DVD = 4096,
    parameter RNLUT = "rsqrt_lut.hex", parameter LUTFILE = "exp_lut.hex"
) (
    input clk, input rst_n,
    input psel, input penable, input pwrite, input [11:0] paddr, input [31:0] pwdata,
    output [31:0] prdata, output pready, output pslverr,
    output irq
);
    localparam BW = S * C * 4;
    localparam SZ = $clog2(BW / 8);
    wire arvalid, arready, rvalid, rready, rlast, awvalid, awready, wvalid, wready, wlast, bvalid, bready;
    wire [31:0] araddr, awaddr; wire [3:0] arid, rid, awid, bid; wire [7:0] arlen, awlen; wire [2:0] arsize, awsize;
    wire [1:0] arburst, awburst, rresp, bresp; wire [BW-1:0] rdata, wdata; wire [BW/8-1:0] wstrb;
    npu_top #(.R(R), .C(C), .S(S), .LAT(LAT), .THR(THR), .NBUF(NBUF), .QSD(QSD), .MAXNB(MAXNB), .DDEPTH(DDEPTH), .SDEPTH(SDEPTH),
              .PTD(PTD), .DHG(DHG), .DVD(DVD), .RNLUT(RNLUT), .LUTFILE(LUTFILE)) chip (
        .clk(clk), .rst_n(rst_n),
        .psel(psel), .penable(penable), .pwrite(pwrite), .paddr(paddr), .pwdata(pwdata), .prdata(prdata), .pready(pready), .pslverr(pslverr),
        .arvalid(arvalid), .arready(arready), .araddr(araddr), .arid(arid), .arlen(arlen), .arsize(arsize), .arburst(arburst),
        .rvalid(rvalid), .rready(rready), .rdata(rdata), .rid(rid), .rresp(rresp), .rlast(rlast),
        .awvalid(awvalid), .awready(awready), .awaddr(awaddr), .awid(awid), .awlen(awlen), .awsize(awsize), .awburst(awburst),
        .wvalid(wvalid), .wready(wready), .wdata(wdata), .wstrb(wstrb), .wlast(wlast),
        .bvalid(bvalid), .bready(bready), .bid(bid), .bresp(bresp), .irq(irq));

    // ---------------- AXI DRAM model ----------------
    reg [BW-1:0] mem [0:DDEPTH-1];
    reg [15:0] thr_cnt;
    assign arready = (thr_cnt == 0);
    wire acc = arvalid && arready;
    reg [BW-1:0] pd [0:LAT-1]; reg [3:0] pt [0:LAT-1]; reg [LAT-1:0] pv;
    integer q;
    always @(posedge clk) begin
        if (!rst_n) begin thr_cnt <= 0; pv <= 0; end
        else begin
            if (acc) thr_cnt <= THR - 1; else if (thr_cnt != 0) thr_cnt <= thr_cnt - 1;
            pv[0] <= acc;
            if (acc) begin pd[0] <= mem[araddr >> SZ]; pt[0] <= arid; end
            for (q = 1; q < LAT; q = q + 1) begin pv[q] <= pv[q-1]; pd[q] <= pd[q-1]; pt[q] <= pt[q-1]; end
        end
    end
    assign rvalid = pv[LAT-1]; assign rdata = pd[LAT-1]; assign rid = pt[LAT-1]; assign rresp = 2'b00; assign rlast = 1'b1;
    assign awready = awvalid && wvalid; assign wready = awvalid && wvalid;
    reg bv; reg [3:0] bi;
    always @(posedge clk) begin
        if (awvalid && wvalid) mem[awaddr >> SZ] <= wdata;
        bv <= rst_n && awvalid && wvalid; bi <= awid;
    end
    assign bvalid = bv; assign bid = bi; assign bresp = 2'b00;
    // synthesis translate_off
    always @(posedge clk) if (rst_n && rvalid && !rready) $display("AXI_ERROR t=%0t read data not accepted", $time);
    // synthesis translate_on
endmodule
