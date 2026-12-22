#!/bin/bash
# step_gcmp.sh -- read-only: compares the gemm_top5 layout of pdn25 with the gemm_top5 in the final chip GDS to see whether they are the same
# Usage: sbatch -p bigmem -c 4 --mem=560G -t 2:00:00 -J gcmp -o $SCR/v12/gcmp.out --wrap "bash $NPU/v2/v11/step_gcmp.sh"
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
A=${GDIR:-$SCR/pdn25}/orfs/results/asap7/gemm16x16x8/base; FZ=$NPU/frozen/chip_v1p1; OUT=$SCR/v12/gcmp; mkdir -p $OUT
echo "== gcmp  $(date)  $(hostname)  comparison source $A"
echo "-- where the GEMM block GDS comes from in the tile scripts:"; grep -h -n "gemm_top5.*gds\|6_final.gds\|GDS_FILES\|ADDITIONAL_GDS" $NPU/jobs/tileh*/step_tile_h_v9e.sh $SCR/tilev13/config.mk 2>/dev/null | head -10
cat > $OUT/cmp.py << 'PY'
import pya, time
def sig(path, name):
    t0 = time.time(); ly = pya.Layout(); ly.read(path)
    c = ly.cell(name)
    if c is None: return None
    per = {}
    for li in ly.layer_indexes():
        n = c.shapes(li).size()
        if n: info = ly.get_info(li); per["%d/%d" % (info.layer, info.datatype)] = n
    kids = sorted(set(ly.cell(k).name for k in c.each_child_cell()))
    inst = c.child_instances()
    b = c.dbbox()
    print("read", path, round(time.time() - t0), "s", flush=True)
    return dict(per=per, kids=kids, inst=inst, bbox=(round(b.left,3), round(b.bottom,3), round(b.right,3), round(b.top,3)), own=sum(per.values()))
a = sig("/a/6_final.gds", "gemm_top5")
b = sig("/f/chip_v1p1.gds.gz", "gemm_top5")
for k, s in (("pdn25", a), ("chip_v1p1", b)):
    if s is None: print(k, "no gemm_top5"); continue
    print(k, "bbox", s["bbox"], "own_shapes", s["own"], "instances", s["inst"], "child_kinds", len(s["kids"]), flush=True)
if a and b:
    same_layers = a["per"] == b["per"]
    print("SAME_PER_LAYER_COUNTS", same_layers)
    print("SAME_BBOX", a["bbox"] == b["bbox"], "SAME_INSTANCE_COUNT", a["inst"] == b["inst"], "SAME_CHILD_KINDS", a["kids"] == b["kids"])
    if not same_layers:
        for L in sorted(set(a["per"]) | set(b["per"])):
            if a["per"].get(L) != b["per"].get(L): print("  DIFF layer", L, a["per"].get(L), b["per"].get(L))
    print("VERDICT", "SAME" if (same_layers and a["bbox"] == b["bbox"] and a["inst"] == b["inst"] and a["kids"] == b["kids"]) else "DIFFERENT")
PY
apptainer exec --cleanenv -B $A:/a -B $FZ:/f -B $OUT:/o $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }; LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8 QT_QPA_PLATFORM=offscreen klayout -zz -r /o/cmp.py" 2>&1 | tail -40
echo "== end $(date)"
