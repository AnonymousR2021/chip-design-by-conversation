#!/bin/bash
# F1b mutation test: deliberately break what this change touched; the tests must report an error (done in a temporary copy)
T=$(mktemp -d); cp *.v *.py *.hex Makefile.mlp $T/ 2>/dev/null; cd $T
run0() { rm -rf sim_build_mlp results.xml; ML_R=4 ML_C=4 ML_S=2 ML_MB=2 ML_DM=16 ML_F=16 ML_I8=1 ML_NBUF=3 ML_LAT=4 ML_THR=1 ML_WSRC=1 timeout 900 make -f Makefile.mlp > m.log 2>&1; grep -aq "bit-identical" m.log && echo "MUT $1: not detected <<<" || echo "MUT $1: detected"; }
run3() { rm -rf sim_build_mlp results.xml; ML_VM=3 ML_VW=4 ML_FBN=8 ML_BIAS=1 ML_R=4 ML_C=4 ML_S=2 ML_MB=2 ML_DM=16 ML_F=64 ML_I8=1 ML_NBUF=3 ML_LAT=4 ML_THR=1 ML_WSRC=1 timeout 900 make -f Makefile.mlp > m.log 2>&1; grep -aq "bit-identical" m.log && echo "MUT $1: not detected <<<" || echo "MUT $1: detected"; }
mut() { r=$1; shift; cp $2 $2.bak; python3 -c "import sys;p,o,n=sys.argv[1:];s=open(p).read();assert o in s,o;open(p,'w').write(s.replace(o,n,1))" "$2" "$3" "$4" || { echo "MUT $1: change location not found <<<"; return; }; $r "$1"; cp $2.bak $2; }
mut run0 "row base does not accumulate on row change" mlp_top.v "end else begin ci <= ci + 1; xrb <= xrb + cfg_db;" "end else begin ci <= ci + 1;"
mut run0 "row base does not accumulate on block change" mlp_top.v "else begin cmb <= cmb + 1; xrb <= xrb + cfg_db;" "else begin cmb <= cmb + 1;"
mut run0 "RC base not reset to zero" mlp_top.v "rcm <= 0; rcb <= 0;" "rcm <= 0;"
mut run0 "RC base does not accumulate" mlp_top.v "end else begin rcr <= rcr + 1; rcb <= rcb + cfg_db; end" "end else begin rcr <= rcr + 1; end"
mut run3 "group valid bit one cycle early" mlp_top.v "zp_v1b[gzg] <= !rst && zp_v1[gzg];" "zp_v1b[gzg] <= !rst && zq_run;"
mut run3 "group inv not updated per row" mlp_top.v "if (zp_v1[gzg]) zp_inv[gzg*23 +: 23] <= inv_rd;" "if (zp_v1[gzg] && zp_inv == 0) zp_inv[gzg*23 +: 23] <= inv_rd;"
cd /; rm -rf $T
