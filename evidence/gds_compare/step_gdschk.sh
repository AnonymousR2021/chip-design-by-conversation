#!/bin/bash
# step_gdschk.sh -- read-only: checks whether each hierarchy cell in the final GDS (gemm_top5 / npu_tile / npu_array / sram_*) has real geometry
# Usage: sbatch -p bigmem -c 4 --mem=560G -t 2:00:00 -J gdschk -o $SCR/v11/gdschk.out --wrap "bash $NPU/v2/v11/step_gdschk.sh"
NPU=${NPU:-$HOME/npu}; SIF=$NPU/images/orfs.sif; SCR=${SCR:-/scratch/$USER}
FZ=$NPU/frozen/chip_v1p1; OUT=$SCR/v11/gdschk; mkdir -p $OUT
echo "== gdschk  $(date)  $(hostname)"
cat > $OUT/chk.py << 'PY'
import pya, time
t0 = time.time()
ly = pya.Layout(); ly.read("/f/chip_v1p1.gds.gz")
print("load", round(time.time() - t0), "s  cells", ly.cells(), flush=True)
top = ly.top_cell(); print("top", top.name, flush=True)
want = ["gemm_top5", "npu_tile", "npu_array", "npu_chip"]
names = [ly.cell(i).name for i in range(ly.cells())]
srams = sorted(n for n in names if n.startswith("sram_"))
print("sram cells", srams, flush=True)
def own(c):
    return sum(c.shapes(li).size() for li in ly.layer_indexes())
def rec(c, lim=50000000):
    n = 0
    for li in ly.layer_indexes():
        it = c.begin_shapes_rec(li)
        while not it.at_end():
            n += 1; it.next()
            if n >= lim: return str(lim) + "+"
    return n
for n in want + srams:
    cc = ly.cell(n)
    if cc is None:
        print("CELL", n, "not found", flush=True); continue
    print("CELL", n, "bbox_um", round(cc.dbbox().width(), 2), "x", round(cc.dbbox().height(), 2),
          "own_shapes", own(cc), "children", cc.child_cells(), flush=True)
for n in ["gemm_top5", "npu_tile"] + srams[:2]:
    cc = ly.cell(n)
    if cc is None: continue
    print("REC", n, "shapes incl. children:", rec(cc), round(time.time() - t0), "s", flush=True)
# which cells does gemm_top5 contain (names only, first 30)
cc = ly.cell("gemm_top5")
if cc is not None:
    kids = set()
    it = cc.each_child_cell()
    for k in it: kids.add(ly.cell(k).name)
    print("gemm_top5 child kinds", len(kids), sorted(kids)[:30], flush=True)
print("done", round(time.time() - t0), "s", flush=True)
PY
apptainer exec --cleanenv -B $FZ:/f -B $OUT:/o $SIF bash -c "cd /OpenROAD-flow-scripts && { [ -f env.sh ] && source env.sh > /dev/null 2>&1; true; }; LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8 QT_QPA_PLATFORM=offscreen klayout -zz -r /o/chk.py" 2>&1 | tail -40
echo "== end $(date)"
