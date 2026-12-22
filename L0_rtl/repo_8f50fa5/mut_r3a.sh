#!/bin/bash
# R3a mutation test: deliberately break one spot; the MLP blocking tests must report an error (done in a temporary copy, original files untouched)
T=$(mktemp -d); cp *.v *.py *.hex Makefile.mlp $T/ 2>/dev/null; cd $T
run() { rm -rf sim_build_mlp results.xml; ML_BIAS=1 ML_FBN=2 ML_R=4 ML_C=4 ML_S=2 ML_MB=2 ML_DM=16 ML_F=32 ML_I8=1 ML_NBUF=3 ML_LAT=4 ML_THR=1 ML_WSRC=1 timeout 900 make -f Makefile.mlp > m.log 2>&1; grep -aq "MLP R=" m.log && echo "MUT $1: not detected <<<" || echo "MUT $1: detected"; }
mut() { cp $2 $2.bak; python3 -c "import sys;p,o,n=sys.argv[1:];s=open(p).read();assert o in s,o;open(p,'w').write(s.replace(o,n,1))" "$2" "$3" "$4" || { echo "MUT $1: change location not found <<<"; return; }; run "$1"; cp $2.bak $2; }
mut "middle block does not add the previous block's partial sum" outfuse3.v "((am == 2'd1) ? 25'sd0 : \$signed({ac11[23], ac11}))" "25'sd0"
mut "last block does not add the residual" outfuse3.v "+ \$signed({{3{r12[15]}}, r12});" "+ 19'sd0;"
mut "middle block does not write the accumulation buffer" gemm_top5.v ".we(o_we && (accm == 2'd1 || accm == 2'd2))" ".we(o_we && (accm == 2'd1))"
mut "second copy of down mult not used (bias added repeatedly)" mlp_top.v "((ch_on && fc != 16'd0) ? cfg_db : 16'd0)" "16'd0"
mut "row scale without offset" gemm_top5.v "(cfg_rsrow ? ridx_rs : ridx) + {4'd0, rsoff_u}" "(cfg_rsrow ? ridx_rs : ridx)"
mut "A start step without offset" gemm_top5.v "mbc <= 0; aadr <= {4'd0, abase_u}; adv_p <= 1;" "mbc <= 0; aadr <= 0; adv_p <= 1;"
mut "down weight block offset not accumulated" mlp_top.v "wofs_d <= wofs_d + wstep_d;" "wofs_d <= wofs_d;"
cd /; rm -rf $T
