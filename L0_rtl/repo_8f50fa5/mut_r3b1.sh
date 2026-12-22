#!/bin/bash
# R3b-1a mutation test: deliberately break one spot; the no-copy test must report an error (done in a temporary copy, original files untouched)
T=$(mktemp -d); cp *.v *.py *.hex Makefile.mlp $T/ 2>/dev/null; cd $T
run() { rm -rf sim_build_mlp results.xml; ML_VM=1 ML_BIAS=1 ML_R=4 ML_C=4 ML_S=2 ML_MB=2 ML_DM=16 ML_F=32 ML_I8=1 ML_NBUF=3 ML_LAT=4 ML_THR=1 ML_WSRC=1 timeout 900 make -f Makefile.mlp > m.log 2>&1; grep -aq "MLP R=" m.log && echo "MUT $1: not detected <<<" || echo "MUT $1: detected"; }
mut() { cp $2 $2.bak; python3 -c "import sys;p,o,n=sys.argv[1:];s=open(p).read();assert o in s,o;open(p,'w').write(s.replace(o,n,1))" "$2" "$3" "$4" || { echo "MUT $1: change location not found <<<"; return; }; run "$1"; cp $2.bak $2; }
mut "gbuf write address off by one" mlp_top.v "wire [9:0] gb_wa = (fz || nocp) ? ow_wa[9:0] : ge_q[9:0];" "wire [9:0] gb_wa = (fz || nocp) ? (ow_wa[9:0] + 10'd1) : ge_q[9:0];"
mut "gbuf write not limited to the gate phase (up overwrites gate)" mlp_top.v "wire gb_we = (fz || nocp) ? (ow_we && state == ST_G1W) : g1c_q;" "wire gb_we = (fz || nocp) ? ow_we : g1c_q;"
mut "residual not written during N2" mlp_top.v "r_we <= !rst && (rc_v || (nocp && n2_v));" "r_we <= !rst && rc_v;"
mut "residual write address row index and row block swapped" mlp_top.v "((b * cfg_mb + cmb) * R + ci)" "((b * cfg_mb + ci) * R + cmb)"
cd /; rm -rf $T
