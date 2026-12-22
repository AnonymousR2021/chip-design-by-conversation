#!/bin/bash
#SBATCH -J npu_synf2n
#SBATCH -p day
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -o logs/synf2n_%j.txt
# F2-n hard block 16x16x8 synthesis (Yosys, same flow as GDS round 1 step_gds_f2c.sh: synthesis only, SRAM renaming) + SRAM macros (fakeram-format LEF / LIB).
#   Results go to chip3/syn/net_F2-n/. Clock-gate fanout is still checked (< 10000); also counts the instances of local replica registers (en_rep). Does not modify the repository.
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
CH=$(readlink -f $NPU/chip3); cd $CH || exit 1
SIF=$NPU/images/orfs.sif; K=sg_r16c16s8; G=$CH/syn/net_F2-n; G1=$CH/syn/gds_F2-c; GE=$CH/syn/net_F2-m
echo "start $(date)  node $(hostname)  git $(git log --oneline | head -1)"
H=$(git log --format=%h --grep="^F2-n:" -1); [ -n "$H" ] || { echo "F2-n commit not found <<<"; exit 1; }
[ -s $G1/sram/gen_sram_fr.py ] && [ -s $G1/macros.txt ] || { echo "gen_sram_fr.py / macros.txt missing in the round-1 directory <<<"; exit 1; }
FILES="array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v"
rm -rf $G; mkdir -p $G/sram
W=$(mktemp -d); STG=$(mktemp -d)
awk '/^B64EOF$/{f=0} f{print} /base64 -d <<.B64EOF./{f=1}' $NPU/step_f1b_hpc.sh | base64 -d | tar xzf - -C $W || { echo "failed to extract helper scripts <<<"; exit 1; }
tar -C $CH --exclude=./.git --exclude='./sim_build*' --exclude='./syn/out*' --exclude='./syn/gds*' --exclude='./syn/net*' --exclude='*.vcd' --exclude='*.fst' -cf - . | tar -C $STG -xf -
for f in $FILES syn/run_syn.py; do git show $H:$f > $STG/$f || { echo "failed to get $H:$f <<<"; exit 1; }; done
grep -q "F2-f" $STG/gemm_top5.v && grep -q "EN_REP_DEFINED" $STG/tile5.v && grep -q "keep_hierarchy" $STG/syn/run_syn.py && grep -q "u_en_ln" $STG/outfuse3.v && grep -q "u_rst_r" $STG/array_ov3.v && grep -q "ks_last" $STG/gemm_top5.v && grep -q "F2-j" $STG/outfuse3.v && grep -q "F2-k" $STG/outfuse3.v && grep -q "rr \[0:13\]" $STG/tile5.v && grep -q "u_lch" $STG/gemm_top5.v && grep -q "u_i8t" $STG/gemm_top5.v && grep -q "csa41" $STG/outfuse3.v && grep -q "prod_x" $STG/array_ov3.v || { echo "the extracted files do not contain the F2-f ~ F2-n changes <<<"; exit 1; }
(cd $STG && python3 $W/addscale.py > /dev/null && python3 $W/addvw4.py > /dev/null) || { echo "failed to patch the temporary copy <<<"; exit 1; }

echo "== 1) Yosys synthesis ($H)  $(date +%H:%M)"
APPTAINERENV_SYN_PDK=asap7 APPTAINERENV_SYN_CG=1 APPTAINERENV_SYN_OUTD=syn/out_p APPTAINERENV_SYN_NOSTA=1 APPTAINERENV_SYN_TLIM=36000 \
  apptainer exec --cleanenv -B $STG:/work --pwd /work $SIF bash -c "python3 syn/run_syn.py $K" > $G/1_yosys.txt 2>&1
O=$STG/syn/out_p/$K
[ -s $O/netlist.v ] && [ -s $O/macros.txt ] || { tail -20 $G/1_yosys.txt; echo "synthesis failed <<<"; rm -rf $W $STG; exit 1; }
grep "^SYN\[" $G/1_yosys.txt | cut -c1-200
cp $O/netlist.v $O/macros.txt $G/
cp $O/netlist_src.v $G/ 2>/dev/null && echo "   also saved netlist_src.v with source line numbers (critical paths can later be traced to RTL file:line)" || echo "   [note] no netlist_src.v"
echo "   done $(date +%H:%M)  netlist $(du -h $G/netlist.v | cut -f1)"
echo "   flip-flops: F2-m $(grep -c "DFF" $GE/netlist.v)  ->  F2-n $(grep -c "DFF" $G/netlist.v)  (should be equal);  clock gates: F2-m $(grep -c ICGx $GE/netlist.v)  ->  F2-n $(grep -c ICGx $G/netlist.v)  (expected about 4,967 -> 2,919)"
NI=$(grep -c ICGx $G/netlist.v); [ "$NI" -lt 3500 ] || { echo "   clock gates did not decrease ($NI) <<<"; rm -rf $W $STG; exit 1; }
# number of copies (record only): after flattening, each keep_hierarchy instance leaves one .clk alias
for p in "LCH\[[0-9]+\]\.u_lch" "CFS\[[0-9]+\]\.u_i8" "CFS\[[0-9]+\]\.u_p14" "CFR\[[0-9]+\]\.u_i8" "u_i8t" "u_p14t"; do
  echo "   instances $p: $(grep -cE "assign .$p\.clk *=" $G/netlist.v)"; done
if cmp -s $G/macros.txt $G1/macros.txt; then echo "   SRAM macro types / counts same as F2-c"; else echo "   [note] SRAM macros differ from F2-c:"; diff $G1/macros.txt $G/macros.txt | sed 's/^/     /'; fi

echo "== 2) SRAM macros (fakeram format, same generator scripts as rounds 1 ~ 3)"
cp $STG/syn/gen_sram.py $G1/sram/gen_sram_fr.py $G/sram/
python3 $G/sram/gen_sram_fr.py $G/sram $(awk '{print $1, $2, $3}' $G/macros.txt) || { echo "SRAM macro generation failed <<<"; rm -rf $W $STG; exit 1; }
rm -rf $W $STG
echo "== 3) clock-gate fanout: F2-m (reference) / F2-n"
echo "   F2-m:"; python3 $NPU/jobs/icg_fanout.py $GE/netlist.v 10000 | sed "s/^/     /"
echo "   F2-n:"; python3 $NPU/jobs/icg_fanout.py $G/netlist.v 10000 | tee $G/icg_fanout.txt | sed "s/^/     /"
grep -q "^ICGFAN OK" $G/icg_fanout.txt || { echo "maximum clock-gate fanout still >= 10000 (other large gates remain, check with icg_who.py) <<<"; exit 1; }
echo "end $(date)  (results: $G)"
