#!/bin/bash
# O1 mutation test: deliberately break one spot of O1a / O1b / O1c; the full-layer test (LC_VM=63) must report an error (done in a temporary copy)
T=$(mktemp -d); cp *.v *.py *.hex Makefile.lc $T/ 2>/dev/null; cd $T
one() { rm -rf sim_build_lc results.xml; env LC_MAXCYC=200000 LC_VM=63 LC_VW=4 "$@" timeout 900 make -f Makefile.lc > m.log 2>&1; grep -a "LC R=" m.log | grep -aq "bit-identical"; }
run() { if one LC_R=4 LC_C=4 LC_S=2 LC_MB=2 LC_DM=16 LC_H=2 LC_D=8 LC_F=32 LC_I8=1 LC_NBUF=3 LC_LAT=4 LC_THR=1 LC_WSRC=1 LC_W4P=0 LC_FBN=0 \
        && one LC_N1A=1 LC_R=4 LC_C=8 LC_S=4 LC_MB=4 LC_DM=32 LC_H=2 LC_D=16 LC_F=128 LC_I8=0 LC_NBUF=3 LC_LAT=4 LC_THR=2 LC_WSRC=0 LC_W4P=1 LC_FBN=8; then echo "MUT $1: not detected <<<"; else echo "MUT $1: detected"; fi; }
mut() { cp $2 $2.bak; python3 -c "import sys;p,o,n=sys.argv[1:];s=open(p).read();assert o in s,o;open(p,'w').write(s.replace(o,n,1))" "$2" "$3" "$4" || { echo "MUT $1: change location not found <<<"; return; }; run "$1"; cp $2.bak $2; }
mut "pj residual copy address row index swapped" pj_top.v "((b * cfg_mb + qcmb) * R + qci)" "((b * cfg_mb + qci) * R + qcmb)"
mut "pj row max not cleared at row start" pj_top.v "(s1_f || s1_m > smx_rd)" "(s1_m > smx_rd)"
mut "attention output stream address without head offset" layer_core.v "sx_wa <= pv_rb[15:0] + hh * cfg_dh + pv_nb;" "sx_wa <= pv_rb[15:0] + pv_nb;"
mut "mlp sum of squares without per-channel shift" mlp_top.v "<< {y1_u[yi*3 +: 3], 1'b0};" ";"
mut "mlp sum of squares not cleared at row start" mlp_top.v "y4_f ? y4_t : (ss_rd + y4_t)" "(ss_rd + y4_t)"
mut "mlp N1 does not wait for the pipeline to finish" mlp_top.v "wire n1_hold = syc && ys_busy;" "wire n1_hold = 1'b0;"
mut "projection output stream row-start flag wrong" layer_core.v "sy_first <= (py_nb == 16'd0);" "sy_first <= 1'b0;"
cd /; rm -rf $T
