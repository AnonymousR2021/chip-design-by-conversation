#!/bin/bash
# N1b-2 mutation test: deliberately break one spot; the decode tests must report an error (done in a temporary copy, original files untouched)
T=$(mktemp -d); cp *.v *.py *.hex Makefile.da Makefile.dc $T/ 2>/dev/null; cd $T
rda() { rm -rf sim_build_da results.xml; DA_P14=1 DA_DL=8 DA_HG=2 DA_SEED=3 DA_IDLE=0.3 DA_NCFG=10 timeout 900 make -f Makefile.da > m.log 2>&1; grep -aq "DA DL=" m.log && echo "MUT $1: not detected <<<" || echo "MUT $1: detected"; }
rdc() { rm -rf sim_build_dc results.xml; DC_N1=1 DC_C=4 DC_HG=2 DC_LAT=4 DC_THR=1 DC_SEED=1 DC_NOISE=0.0 DC_DM=32 DC_H=4 DC_D=8 DC_F=48 DC_QKN=1 DC_T0=5 DC_NTOK=2 DC_WSRC=-1 timeout 1500 make -f Makefile.dc > m.log 2>&1; grep -aq "DC C=" m.log && echo "MUT $1: not detected <<<" || echo "MUT $1: detected"; }
mut() { r=$1; shift; cp $2 $2.bak; python3 -c "import sys;p,o,n=sys.argv[1:];s=open(p).read();assert o in s,o;open(p,'w').write(s.replace(o,n,1))" "$2" "$3" "$4" || { echo "MUT $1: change location not found <<<"; return; }; $r "$1"; cp $2.bak $2; }
mut rda "14-bit probability without rounding" decode_attn.v "- p3_e[gh] + 32768) >> 16;" "- p3_e[gh]) >> 16;"
mut rda "p x V uses only the low 8 bits" decode_attn.v "\$signed({1'b0, v0_pv[h3*16 +: 15]})" "\$signed({1'b0, v0_pv[h3*16 +: 8]})"
mut rdc "second pass without u" vec_unit.v ".u1(pu_rd), .u2(pu_rd)" ".u1(pu_rd), .u2({(L*3){1'b0}})"
mut rdc "16-bit table used as 8-bit" vec_unit.v "g1 <= l16_e ? lut" "g1 <= 1'b0 ? lut"
mut rdc "mode bit miswired" dec_core.v ".cfg_p14(dmode[2])" ".cfg_p14(dmode[0])"
cd /; rm -rf $T
