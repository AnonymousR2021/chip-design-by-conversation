#!/bin/bash
# R3b-1b mutation test: deliberately break one spot of the fused H; the tests must report an error (done in a temporary copy)
T=$(mktemp -d); cp *.v *.py *.hex Makefile.mlp $T/ 2>/dev/null; cd $T
run() { rm -rf sim_build_mlp results.xml; ML_VM=3 ML_VW=4 ML_FBN=8 ML_BIAS=1 ML_R=4 ML_C=4 ML_S=2 ML_MB=2 ML_DM=16 ML_F=64 ML_I8=1 ML_NBUF=3 ML_LAT=4 ML_THR=1 ML_WSRC=1 timeout 900 make -f Makefile.mlp > m.log 2>&1; grep -aq "MLP R=" m.log && echo "MUT $1: not detected <<<" || echo "MUT $1: detected"; }
mut() { cp $2 $2.bak; python3 -c "import sys;p,o,n=sys.argv[1:];s=open(p).read();assert o in s,o;open(p,'w').write(s.replace(o,n,1))" "$2" "$3" "$4" || { echo "MUT $1: change location not found <<<"; return; }; run "$1"; cp $2.bak $2; }
mut "row max not cleared per block" mlp_top.v "(hm_f1 || hm_m1 > rmx_rd)" "(hm_m1 > rmx_rd)"
mut "h written back to wrong bank" mlp_top.v "(hw_v && hw_b == gv)" "(hw_v && hw_b == 0)"
mut "second-pass gbuf read without row index" mlp_top.v "assign zq_iss = zq_run; assign zq_ra = zq_jb + zq_ro;" "assign zq_iss = zq_run; assign zq_ra = zq_jb;"
mut "inv read by in-block row index" mlp_top.v ".re(zq_run), .ra(zq_ro), .rd(inv_rd)" ".re(zq_run), .ra(zq_rr), .rd(inv_rd)"
mut "divider tag off by one row" mlp_top.v ".v_in(zd_v1), .m(zd_m), .tag(zd_r1)" ".v_in(zd_v1), .m(zd_m), .tag(zd_cnt)"
mut "gbuf fused layout does not switch group" mlp_top.v "if (VW == 1 || os_bk == VW - 1) os_ibb <= os_ibb + mbr;" "if (VW == 1) os_ibb <= os_ibb + mbr;"
mut "wide write A address step 1" mlp_top.v "zq_ja <= zq_ja + VW;" "zq_ja <= zq_ja + 1;"
mut "quantization without rounding" mlp_top.v "wire signed [39:0] rr = (pr + 40'sd32768) >>> 16;
        always @(posedge clk) begin
            if (zp_v1b[ZG]) begin pl" "wire signed [39:0] rr = pr >>> 16;
        always @(posedge clk) begin
            if (zp_v1b[ZG]) begin pl"
mut "partial-product shift wrong" mlp_top.v "(\$signed(ph) <<< 12)" "(\$signed(ph) <<< 11)"
cd /; rm -rf $T
