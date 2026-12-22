#!/bin/bash
# step_prov.sh -- read-only provenance audit: are npu_tile / npu_array in the chip GDS exactly the same as their respective frozen sources
# Usage: sbatch -p bigmem -c 4 --mem=560G -t 3:00:00 -J prov -o $SCR/v12/prov.out --wrap "bash $NPU/v2/v11/step_prov.sh"
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
OUT=$SCR/v12/prov; mkdir -p $OUT
TILE=$SCR/tilev13/orfs/results/asap7/npu_tile/base; [ -f $TILE/6_final.gds ] && TG=6_final.gds || TG=6_1_merged.gds
CLU=$NPU/frozen/clu_v1
echo "== provenance audit (read-only)  $(date)  $(hostname)"
echo "   tile source $TILE/$TG"; echo "   cluster source   $CLU/clu_v1.gds.gz"; echo "   chip     $NPU/frozen/chip_v1p1/chip_v1p1.gds.gz"
cat > $OUT/prov.py << 'PY'
import pya, time
def sig(ly, name):
    c = ly.cell(name)
    if c is None: return None
    per = {}
    for li in ly.layer_indexes():
        n = c.shapes(li).size()
        if n: info = ly.get_info(li); per["%d/%d" % (info.layer, info.datatype)] = n
    kids = sorted(set(ly.cell(k).name for k in c.each_child_cell()))
    b = c.dbbox()
    return dict(per=per, kids=kids, inst=c.child_instances(), own=sum(per.values()),
                bbox=(round(b.left, 3), round(b.bottom, 3), round(b.right, 3), round(b.top, 3)))
def load(p):
    t0 = time.time(); ly = pya.Layout(); ly.read(p); print("read", p, round(time.time() - t0), "s", flush=True); return ly
chip = load("/f/chip_v1p1.gds.gz")
for name, src in (("npu_tile", "/t/TILEGDS"), ("npu_array", "/c/clu_v1.gds.gz")):
    ly = load(src)
    a, b = sig(ly, name), sig(chip, name)
    if a is None or b is None:
        print("PROV", name, "missing in", "source" if a is None else "chip", flush=True); continue
    for k, s in (("source", a), ("chip", b)):
        print(" ", name, k, "bbox", s["bbox"], "own", s["own"], "inst", s["inst"], "kinds", len(s["kids"]), flush=True)
    same = a["per"] == b["per"] and a["bbox"] == b["bbox"] and a["inst"] == b["inst"] and a["kids"] == b["kids"]
    if not same:
        for L in sorted(set(a["per"]) | set(b["per"])):
            if a["per"].get(L) != b["per"].get(L): print("   DIFF layer", L, a["per"].get(L), b["per"].get(L))
        if a["kids"] != b["kids"]: print("   DIFF kinds only_src", sorted(set(a["kids"]) - set(b["kids"]))[:10], "only_chip", sorted(set(b["kids"]) - set(a["kids"]))[:10])
    print("PROV", name, "SAME" if same else "DIFFERENT", flush=True)
    del ly
PY
sed -i "s#/t/TILEGDS#/t/$TG#" $OUT/prov.py
apptainer exec --cleanenv -B $TILE:/t -B $CLU:/c -B $NPU/frozen/chip_v1p1:/f -B $OUT:/o $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }; LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8 QT_QPA_PLATFORM=offscreen klayout -zz -r /o/prov.py" 2>&1 | tail -40
echo "== end $(date)"
