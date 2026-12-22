#!/bin/bash
#SBATCH -J npu_abs24
#SBATCH -p day
#SBATCH -c 4
#SBATCH --mem=120G
#SBATCH -t 4:00:00
#SBATCH -o logs/npu/abs24_%j.txt
# Hierarchical tile step 1 (read-only). v2: timing models use only the clock definition (6_final.sdc is not read; its I/O false_paths left version 1 without hold arcs): generate the abstract from the frozen hard block (round 24, eco24) -- LEF (outline / pins / blockages) + timing model .lib for the SS / FF corners.
#   Industry: once a hard block is frozen, what goes to the level above is the abstract (LEF + per-corner .lib); the level above uses SS for setup and FF for hold.
#   Also checks power: which layers the hard block's power / ground pins are on, and which layers the power grid (special wires) uses.
#     An earlier trial assembly (round-16 abstract) reported PDN-0006: the hard block's power pins are on M6 and the tile power grid could not connect -> this decides how power is connected in the hierarchical tile.
#   Usage: sbatch step_abs24.sh   (optional GDSDIR=..., OUT=...)
NPU=${NPU:-$HOME/npu}
source $NPU/npu_env.sh
SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
G=${GDSDIR:-$SCR/eco24}; RS=$G/orfs/results/asap7/gemm16x16x8/base; O=${OUT:-$SCR/abs_eco24}
echo "start $(date)  node $(hostname)  hard block $G  output $O"
for f in $RS/6_final.odb $RS/6_final.sdc $RS/6_final.spef; do [ -s $f ] || { echo "missing $f <<<"; exit 1; }; done
for C in SS FF; do [ $(ls $G/mcsta/lib_$C/*.lib 2>/dev/null | wc -l) -ge 4 ] || { echo "no $G/mcsta/lib_$C <<<"; exit 1; }; done
echo "   SRAM .lib: $(ls $G/sram/*.lib 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"
[ $(ls $G/sram/*.lib 2>/dev/null | wc -l) -ge 1 ] || { echo "no $G/sram/*.lib <<<"; exit 1; }
rm -rf $O; mkdir -p $O
# SRAM libraries per corner: use this corner's (_FF_) if present, otherwise the one without _FF_ (SS / single corner)
sram_libs() { local C=$1 fs; fs=$(ls $G/sram/*.lib | grep "_${C}_" ); [ -n "$fs" ] || fs=$(ls $G/sram/*.lib | grep -v "_FF_"); echo $fs; }
for C in SS FF; do
  c=$(echo $C | tr A-Z a-z)
  { for l in $G/mcsta/lib_$C/*.lib; do echo "read_liberty /gds/mcsta/lib_$C/$(basename $l)"; done
    for l in $(sram_libs $C); do echo "read_liberty /gds/sram/$(basename $l)"; done
    cat << TCL
read_db /res/6_final.odb
# define the clock only (6_final.sdc has the "I/O hold not repaired" false_path, which would leave no hold arcs in the .lib)
create_clock -name clk -period 1000 [get_ports clk]
read_spef /res/6_final.spef
set_propagated_clock [all_clocks]
puts "LOAD_OK"
TCL
    if [ $C = SS ]; then cat << 'TCL'
if {[catch {write_abstract_lef -bloat_occupied_layers /out/gemm_top5.lef} e]} {
  puts "LEF_BLOAT_FAIL: $e"
  if {[catch {write_abstract_lef /out/gemm_top5.lef} e2]} { puts "LEF_FAIL: $e2" } else { puts "LEF_OK (plain)" }
} else { puts "LEF_OK (bloat_occupied_layers)" }
set blk [ord::get_db_block]
foreach t [$blk getBTerms] {
  set st [$t getSigType]
  if {$st ne "POWER" && $st ne "GROUND"} continue
  set L {}
  foreach bp [$t getBPins] { foreach b [$bp getBoxes] { lappend L [[$b getTechLayer] getName] } }
  set cnt {}; foreach l [lsort -unique $L] { lappend cnt "$l x[llength [lsearch -all $L $l]]" }
  puts "PWRPIN [$t getName] $st [join $cnt {, }]"
}
foreach n [$blk getNets] {
  if {![$n isSpecial]} continue
  set L {}
  foreach sw [$n getSWires] { foreach w [$sw getWires] { if {[$w isVia]} continue; lappend L [[$w getTechLayer] getName] } }
  set cnt {}; foreach l [lsort -unique $L] { lappend cnt "$l x[llength [lsearch -all $L $l]]" }
  puts "PWRNET [$n getName] [$n getSigType] [join $cnt {, }]"
}
TCL
    fi
    cat << TCL
if {[catch {write_timing_model -library_name gemm_top5_$c -cell_name gemm_top5 /out/gemm_top5_$c.lib} e]} { puts "LIB_FAIL: \$e" } else { puts "LIB_OK" }
TCL
  } > $O/abs_$c.tcl
  apptainer exec --cleanenv -B $RS:/res -B $G:/gds -B $O:/out $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; } && openroad -no_splash -exit /out/abs_$c.tcl" > $O/abs_$c.txt 2>&1 &
done
wait
echo "   OpenROAD done $(date +%H:%M)"
for c in ss ff; do grep -aE "LOAD_OK|LEF_|LIB_|^(Error|ERROR)" $O/abs_$c.txt | head -6 | sed "s/^/   [$c] /"; done
echo "== 1) LEF"
if [ -s $O/gemm_top5.lef ]; then
  echo "   $(du -h $O/gemm_top5.lef | cut -f1), size $(grep -m1 -E '^\s*SIZE' $O/gemm_top5.lef | xargs), pins $(grep -c -E '^\s*PIN ' $O/gemm_top5.lef)"
  echo "   power / ground pins in the LEF:"; awk '/^ *PIN /{p=$2} /^ *OBS/{p=""} /^ *END /{if($2==p)p=""} /USE (POWER|GROUND)/{u[p]=$2} /LAYER/ && (p in u){l[p" "$2]++} END{for(k in l) print "     "k" x"l[k]}' $O/gemm_top5.lef | sort
else echo "   no LEF <<<"; fi
echo "== 2) hard-block power (odb)"
grep -a "^PWRPIN" $O/abs_ss.txt | sed 's/^/   /'; [ -n "$(grep -a '^PWRPIN' $O/abs_ss.txt)" ] || echo "   no power / ground pins (BTerm) in the odb <<<"
grep -a "^PWRNET" $O/abs_ss.txt | sed 's/^/   /'
echo "== 3) .lib"
for c in ss ff; do
  f=$O/gemm_top5_$c.lib
  if [ -s $f ]; then echo "   $c: $(du -h $f | cut -f1), pins $(grep -c -E '^\s*pin *\(' $f), buses $(grep -c -E '^\s*bus *\(' $f), setup arcs $(grep -c 'setup_rising' $f), hold arcs $(grep -c 'hold_rising' $f), output arcs (rising_edge) $(grep -c 'timing_type *: *rising_edge' $f)"
    [ "$(grep -c hold_rising $f)" -gt 0 ] || echo "   $c: no hold arcs <<<"
  else echo "   $c: no .lib <<<"; fi
done
[ -s $O/gemm_top5.lef ] && [ -s $O/gemm_top5_ss.lib ] && [ -s $O/gemm_top5_ff.lib ] && grep -q hold_rising $O/gemm_top5_ff.lib || exit 1
echo "end $(date)  (output $O)"
