#!/bin/bash
# N1b mutation test: deliberately break one spot; the P14 attention test must report an error (done in a temporary copy, original files untouched)
T=$(mktemp -d); cp *.v *.py *.hex Makefile.blk $T/ 2>/dev/null; cd $T
run() { rm -rf sim_build_blk results.xml; BK_P14=1 BK_R=4 BK_C=8 BK_S=8 BK_MB=2 BK_D=32 BK_N=64 BK_NV=50 BK_NBUF=3 BK_LAT=4 BK_THR=1 BK_WSRC=1 timeout 900 make -f Makefile.blk > m.log 2>&1; grep -q "bit-identical" m.log && echo "MUT $1: not detected <<<" || echo "MUT $1: detected"; }
mut() { cp $2 $2.bak; python3 -c "import sys;p,o,n=sys.argv[1:];s=open(p).read();assert o in s,o;open(p,'w').write(s.replace(o,n,1))" "$2" "$3" "$4" || { echo "MUT $1: change location not found <<<"; return; }; run "$1"; cp $2.bak $2; }
mut "adder tree <<<7 changed to <<<6" array_sk3.v "GL[l-1].r[2*k] <<< 7)" "GL[l-1].r[2*k] <<< 6)"
mut "weight half-beat select swapped" gemm_top5.v "ho[gj] ? rdw_v[(SB*C+gj)*4 +: 4] : rdw_v[(SA*C+gj)*4 +: 4]" "ho[gj] ? rdw_v[(SA*C+gj)*4 +: 4] : rdw_v[(SB*C+gj)*4 +: 4]"
mut "high / low planes swapped" attn_top.v "(WW < SK4) ? {1'b0, q14[KI*16 + 7 +: 7]} : {1'b0, q14[KI*16 +: 7]}" "(WW < SK4) ? {1'b0, q14[KI*16 +: 7]} : {1'b0, q14[KI*16 + 7 +: 7]}"
mut "14-bit softmax without rounding" softmax.v "+ 30'd32768;   // e * 16383" "+ 30'd0;   // e * 16383"
mut "second word address not incremented" attn_top.v "aw_addr <= aw_addr + 16'd1; aw_data <= pdat;" "aw_data <= pdat;"
mut "every-other-cycle issue removed" attn_top.v "&& !(p14 && tg);" ";"
cd /; rm -rf $T
