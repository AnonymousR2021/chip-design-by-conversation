#!/bin/bash
# R3b-2 mutation test: deliberately break one spot of the fused softmax first pass; the tests must report an error (done in a temporary copy)
T=$(mktemp -d); cp *.v *.py *.hex Makefile.blk $T/ 2>/dev/null; cd $T
one() { rm -rf sim_build_blk results.xml; env BK_AFZ=1 BK_R=4 BK_C=4 BK_S=4 BK_MB=2 BK_D=16 BK_N=24 BK_NBUF=4 BK_LAT=5 BK_THR=3 BK_WSRC=0 "$@" timeout 900 make -f Makefile.blk > m.log 2>&1; grep -a "BLK R=" m.log | grep -aq "bit-identical"; }
run() { if one BK_NV=24 BK_CAUSAL=0 BK_MLO=5 BK_MHI=8 && one BK_NV=20 BK_CAUSAL=1 BK_NPRE=4 BK_QOFF=2 BK_MLO=5 BK_MHI=8; then echo "MUT $1: not detected <<<"; else echo "MUT $1: detected"; fi; }
mut() { cp $2 $2.bak; python3 -c "import sys;p,o,n=sys.argv[1:];s=open(p).read();assert o in s,o;open(p,'w').write(s.replace(o,n,1))" "$2" "$3" "$4" || { echo "MUT $1: change location not found <<<"; return; }; run "$1"; cp $2.bak $2; }
mut "no mask on the stream" attn_top.v "fa_x[gf*16 +: 16] <= msk ? 16'h8000 : ow_wd[gf*16 +: 16];" "fa_x[gf*16 +: 16] <= ow_wd[gf*16 +: 16];"
mut "no interval mask on the stream" attn_top.v "(key >= mlo_r && key < mhi_r) ||
                   (cfg_nvalid[15]" "1'b0 ||
                   (cfg_nvalid[15]"
mut "causal mask on the stream without qoff" attn_top.v "key > {16'd0, os_ro} + qoff_r);" "key > {16'd0, os_ro});"
mut "row max not cleared" attn_top.v "(f1_f || \$signed(f1_m) > \$signed(rmx_rd))" "(\$signed(f1_m) > \$signed(rmx_rd))"
mut "second pass reads the wrong row" attn_top.v ".ra(zp_re ? (cmb * R + ci) : fb_r)" ".ra(zp_re ? ci : fb_r)"
mut "max not aligned with the data" attn_top.v ".mx_en(afz), .mx_ext(rmx_q)" ".mx_en(afz), .mx_ext(rmx_rd)"
cd /; rm -rf $T
