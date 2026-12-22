#!/bin/bash
#SBATCH -J v12_resyn
#SBATCH -p day
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -o v12/resyn_%j.out
# Isolated re-synthesis of the F2-n GEMM block (proof for release link RTL -> netlist).
# Same steps as release_v1/.../step_syn_f2n.sh, but ALL output goes to $SCR/v12/resyn.
# Read-only on: chip3 repo (git show / git status only), chip3/syn/net_F2-n, step_f1b_hpc.sh, release_v1.
NPU=${NPU:-$HOME/npu}
SCR=${SCR:-/scratch/$USER}
source $NPU/npu_env.sh
CH=$(readlink -f $NPU/chip3); SIF=$NPU/images/orfs.sif; K=sg_r16c16s8
G0=$CH/syn/net_F2-n                     # original result (reference, read-only)
OUT=$SCR/v12/resyn                      # only place this job writes (plus its own temp dirs)
case "$OUT" in $SCR/v12/*) ;; *) echo "bad OUT"; exit 1;; esac
rm -rf $OUT; mkdir -p $OUT $SCR/v12/tmp
echo "== start $(date)  $(hostname)"
H=$(git -C $CH log --format=%h --grep="^F2-n:" -1); [ -n "$H" ] || { echo "no F2-n commit <<<"; exit 1; }
echo "   F2-n commit: $(git -C $CH log --format='%h %ad %s' --date=iso -1 $H)"
echo "   repo HEAD  : $(git -C $CH log --oneline -1)"
git -C $CH status --porcelain > $OUT/git_status.txt; echo "   working-tree changes vs HEAD: $(grep -vc '^??' $OUT/git_status.txt) tracked, $(grep -c '^??' $OUT/git_status.txt) untracked (list in git_status.txt)"
echo "   helper source md5 (jobs copy vs release_v1 copy):"
md5sum $NPU/step_f1b_hpc.sh $NPU/release_v1/L1_hardblock/source_chain/scripts/step_f1b_hpc.sh | sed 's/^/     /'
W=$(mktemp -d -p $SCR/v12/tmp); STG=$(mktemp -d -p $SCR/v12/tmp)
awk '/^B64EOF$/{f=0} f{print} /base64 -d <<.B64EOF./{f=1}' $NPU/step_f1b_hpc.sh | base64 -d | tar xzf - -C $W || { echo "helper extract failed <<<"; exit 1; }
md5sum $W/addscale.py $W/addvw4.py | sed 's/^/   helper /' | tee $OUT/helpers_md5.txt
cp $W/addscale.py $W/addvw4.py $OUT/
tar -C $CH --exclude=./.git --exclude='./sim_build*' --exclude='./syn/out*' --exclude='./syn/gds*' --exclude='./syn/net*' --exclude='*.vcd' --exclude='*.fst' -cf - . | tar -C $STG -xf -
FILES="array_ov3.v array_sk3.v outfuse3.v tile5.v gemm_top5.v"
for f in $FILES syn/run_syn.py; do git -C $CH show $H:$f > $STG/$f || { echo "git show $H:$f failed <<<"; exit 1; }; done
grep -q "F2-f" $STG/gemm_top5.v && grep -q "EN_REP_DEFINED" $STG/tile5.v && grep -q "keep_hierarchy" $STG/syn/run_syn.py && grep -q "u_en_ln" $STG/outfuse3.v && grep -q "u_rst_r" $STG/array_ov3.v && grep -q "ks_last" $STG/gemm_top5.v && grep -q "F2-j" $STG/outfuse3.v && grep -q "F2-k" $STG/outfuse3.v && grep -q "rr \[0:13\]" $STG/tile5.v && grep -q "u_lch" $STG/gemm_top5.v && grep -q "u_i8t" $STG/gemm_top5.v && grep -q "csa41" $STG/outfuse3.v && grep -q "prod_x" $STG/array_ov3.v || { echo "F2-f..F2-n markers missing <<<"; exit 1; }
echo "   RTL md5 (from git $H, before patches):"; (cd $STG && md5sum $FILES syn/run_syn.py) | sed 's/^/     /' | tee $OUT/rtl_md5_git.txt
echo "   compare with release_v1 rtl_8f50fa5:"
RR=$NPU/release_v1/L1_hardblock/source_chain/rtl_8f50fa5
for f in $FILES syn/run_syn.py; do cmp -s $STG/$f $RR/$f && echo "     SAME $f" || echo "     DIFF $f <<<"; done
(cd $STG && python3 $W/addscale.py > $OUT/addscale.txt && python3 $W/addvw4.py > $OUT/addvw4.txt) || { echo "patch failed <<<"; exit 1; }
echo "   RTL md5 after patches (what Yosys reads):"; (cd $STG && md5sum $FILES) | sed 's/^/     /' | tee $OUT/rtl_md5_patched.txt
mkdir -p $OUT/rtl_patched; (cd $STG && cp $FILES $OUT/rtl_patched/)
echo "== Yosys  $(date +%H:%M)"
APPTAINERENV_SYN_PDK=asap7 APPTAINERENV_SYN_CG=1 APPTAINERENV_SYN_OUTD=syn/out_p APPTAINERENV_SYN_NOSTA=1 APPTAINERENV_SYN_TLIM=36000 \
  apptainer exec --cleanenv -B $STG:/work --pwd /work $SIF bash -c "yosys -V; python3 syn/run_syn.py $K" > $OUT/1_yosys.txt 2>&1
O=$STG/syn/out_p/$K
[ -s $O/netlist.v ] || { tail -20 $OUT/1_yosys.txt; echo "synthesis failed <<<"; exit 1; }
head -1 $OUT/1_yosys.txt | sed 's/^/   /'
cp $O/netlist.v $O/macros.txt $OUT/
echo "== compare  $(date +%H:%M)"
md5sum $G0/netlist.v $OUT/netlist.v $G0/macros.txt $OUT/macros.txt | sed 's/^/   /'
if cmp -s $G0/netlist.v $OUT/netlist.v; then echo "RESYN netlist SAME (bit-identical)"
else
  echo "RESYN netlist DIFF"
  echo "   lines $(wc -l < $G0/netlist.v) vs $(wc -l < $OUT/netlist.v); DFF $(grep -c DFF $G0/netlist.v) vs $(grep -c DFF $OUT/netlist.v); ICG $(grep -c ICGx $G0/netlist.v) vs $(grep -c ICGx $OUT/netlist.v)"
  diff $G0/netlist.v $OUT/netlist.v | head -20 | cut -c1-160 | sed 's/^/   /'
fi
cmp -s $G0/macros.txt $OUT/macros.txt && echo "RESYN macros SAME" || echo "RESYN macros DIFF"
rm -rf $W $STG
echo "== end $(date)"
