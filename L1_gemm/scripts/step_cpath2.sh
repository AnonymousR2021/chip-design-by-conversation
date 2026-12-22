#!/bin/bash
#SBATCH -J npu_cpath
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=120G
#SBATCH -t 4:00:00
#SBATCH -o logs/cpath2_%j.txt
# Worst-path classification v2 (read-only; second attempt: corner libraries mounted at /cornerlib -- the first attempt mounted them at /lib, hiding the container's system libraries so openroad would not start): can look after CTS (STAGE=cts: 4_cts.odb + estimated parasitics) or final (STAGE=final: 6_final.odb + SPEF), start / end labeled with RTL register names.
#   Usage: GDSDIR=<GDS dir> STAGE=cts|final CORNERS="TT" sbatch step_cpath2.sh  (TT / SS for setup, FF for hold; libraries from LIBSRC/lib_<corner>)
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif; NP=${NP:-50}; STAGE=${STAGE:-final}; CORNERS=${CORNERS:-"TT SS FF"}
G=${GDSDIR:?set the GDS directory with GDSDIR=...}; RS=$G/orfs/results/asap7/gemm16x16x8/base
LIBSRC=${LIBSRC:-$(readlink -f $NPU/chip3)/syn/gds_F2-e_r8b/mcsta}
Q=$G/cpath_$STAGE
echo "start $(date)  node $(hostname)  GDS dir $G  stage $STAGE  corners $CORNERS  $NP per corner"
if [ $STAGE = cts ]; then DB=4_cts.odb; SDC=4_cts.sdc; else DB=6_final.odb; SDC=6_final.sdc; fi
for f in $RS/$DB $RS/$SDC $G/netlist.v $NPU/jobs/path_stats.py; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
[ $STAGE = final ] && { [ -s $RS/6_final.spef ] || { echo "missing 6_final.spef <<<"; exit 1; }; }
for C in $CORNERS; do [ $(ls $LIBSRC/lib_$C/*.lib 2>/dev/null | wc -l) -ge 4 ] || { echo "no $LIBSRC/lib_$C <<<"; exit 1; }; done
rm -rf $Q; mkdir -p $Q
for C in $CORNERS; do
  D=max; [ $C = FF ] && D=min
  { for l in $LIBSRC/lib_$C/*.lib; do echo "read_liberty /cornerlib/lib_$C/$(basename $l)"; done
    for l in $G/sram/*.lib; do echo "read_liberty /gds/sram/$(basename $l)"; done
    echo "read_db /res/$DB"; echo "read_sdc /res/$SDC"
    if [ $STAGE = cts ]; then
      echo 'set rc /OpenROAD-flow-scripts/flow/platforms/asap7/setRC.tcl'
      echo 'if {[file exists $rc]} { source $rc; puts "RC_OK" } else { puts "NO_SETRC" }'
      echo 'set_propagated_clock [all_clocks]'
      echo 'estimate_parasitics -placement; puts "PARA_EST"'
    else
      echo 'read_spef /res/6_final.spef; puts "SPEF_OK"'; echo 'set_propagated_clock [all_clocks]'
    fi
    echo "report_checks -path_delay $D -from [get_clocks clk] -to [get_clocks clk] -group_path_count $NP -endpoint_path_count 1 -fields {fanout cap slew input_pins} -digits 1"
  } > $Q/p_$C.tcl
  apptainer exec --cleanenv -B $RS:/res -B $G:/gds -B $LIBSRC:/cornerlib $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && openroad -no_splash -exit /gds/cpath_$STAGE/p_$C.tcl" > $Q/p_$C.txt 2>&1 &
done
wait
echo "   OpenSTA done $(date +%H:%M)"
for C in $CORNERS; do
  D="setup (frequency)"; [ $C = FF ] && D="hold"
  echo; echo "======== $C corner, $D, $STAGE: worst $NP endpoints ========"
  grep -ohE "SPEF_OK|RC_OK|NO_SETRC|PARA_EST" $Q/p_$C.txt | tr '\n' ' ' | sed 's/^/   /'; echo
  grep -aE "^(Error|ERROR)" $Q/p_$C.txt | head -3 | sed "s/^/   [$C] /"
  grep -qE "SPEF_OK|PARA_EST" $Q/p_$C.txt || { echo "   [$C] OpenSTA did not reach the parasitics step, last 8 lines:"; tail -8 $Q/p_$C.txt | sed "s/^/      /"; continue; }
  python3 $NPU/jobs/path_stats.py $Q/p_$C.txt 15 $G/netlist.v | sed 's/^/   /'
done
echo; echo "end $(date)  (full text: $Q/p_*.txt)"
