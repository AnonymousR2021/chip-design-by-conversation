# NPU chip v1.1 — RTL to GDS (ASAP7)

This repository holds the code that was actually used to build the NPU chip v1.1, from RTL to the final GDS. It uses the open ASAP7 7 nm predictive PDK and the open-source flow: Yosys, OpenROAD / ORFS, KLayout, Kepler LEC, and cocotb with Icarus Verilog or Verilator.

Paper: [Chip Design by Conversation: A 125 mm² NPU Array from RTL to Layout](https://arxiv.org/abs/2612.36377) (arXiv:2612.36377). See [Citation](#citation).

These are the scripts and sources used in the build. Comments and printed messages were edited for release; the code logic is unchanged.

## Hierarchy

| Level | Block | Directory |
|---|---|---|
| L0 | RTL, tests, regressions | `L0_rtl/` |
| L1 | `gemm_top5` hard macro (`gemm16x16x8`) | `L1_gemm/` |
| L2 | `npu_tile` (GEMM macro + tile logic) | `L2_tile/` |
| L3 | `npu_array` cluster | `L3_cluster/` |
| L4 | `npu_chip` v1.0 | `L4_chip_v1.0/` |
| L5 | `npu_chip` v1.1 (final release) | `L5_chip_v1.1/` |
| — | Provenance and equivalence evidence | `evidence/` |

Final chip outline: 15577.92 µm × 8035.2 µm (`evidence/gds_compare/gdschk.out`).

## Layout

- `L0_rtl/repo_8f50fa5/`: the full RTL / verification repository at git commit `8f50fa5`. It contains the RTL, the cocotb tests, the generator scripts (`mk_core.py`, `mk_seq.py`, `mk_loop.py`), the regression and mutation scripts, and the baseline result logs (`r2_*.txt`, `baseline_times*.txt`) that the regressions compare against.
- `L0_rtl/gemm`, `L0_rtl/tile_cluster`, `L0_rtl/chip`: the RTL files that go into each hard block, exactly as they were used.
- `L0_rtl/regress/`: the acceptance and regression scripts for the F2 rounds.
- `L1_gemm/scripts/`: synthesis, ICG fan-out, floorplan / place / route, ECO, PDN, sign-off and LEF scripts for the GEMM macro. `gate_f2n.sh` regenerates its helper scripts and checks them by md5.
- `L2_tile/` … `L5_chip_v1.1/`: per-level scripts, key configs, abstracts and the frozen md5 lists, with reports and logs.
- `L4_chip_v1.0/tbchip/`: the chip-level testbench (`npu_chip.v`, `tb_array.v`, `run_chip_tb.sh`).
- `MANIFEST.tsv`: every file in this repository, with its md5, its size, the md5 of the file as used in the build, and its path in the build tree.
- `DATA.tsv`: md5 and size of the large generated outputs (GDS, netlists, SPEF, ODB). These are not in git. The final GDS is attached to the [v1.1 release](https://github.com/AnonymousR2021/chip-design-by-conversation/releases).
- `ZENODO.tsv`: the md5 list of the companion data archive (run logs and generated synthesis outputs, kept in their original form).

Paths are set with two environment variables:

```bash
export NPU=$HOME/npu            # project tree
export SCR=/scratch/$USER       # scratch area for flow runs
```

Scripts use `${NPU:-$HOME/npu}` and `${SCR:-/scratch/$USER}` as defaults. The `#SBATCH` lines are for a Slurm cluster; change the partition and account names for your own site.

## Provenance chain (v1.1)

1. RTL at commit `8f50fa5` was resynthesized, and the result is the same as the archived netlist `9a4935eb…` (`evidence/resyn`, `evidence/step_resyn.sh`).
2. The ICG fan-out step gives the r22 netlist, and Kepler LEC reports it IDENTICAL to the synthesized netlist (`evidence/lec`, `evidence/step_lecg.sh`, `evidence/lecg.py`).
3. The GDS files at each level were compared and are the SAME as the frozen ones (`evidence/gds_compare`).
4. The final v1.1 GDS is `chip_v1p1.gds.gz`, md5 `40b54a57782d9e2f47c3a3ed0578c6a1` (`L5_chip_v1.1/frozen/md5.txt`).

## Release checks

- **Code.** With comments removed, each released file matches the file used in the build, apart from message text and the md5 pins that depend on it.
- **Synthesis.** The released RTL synthesizes to the same netlist as the archived one.
- **Regression.** The F2 regression passes on the released RTL, bit-exact and with identical cycle counts.
- **Syntax.** Every file was checked with `bash -n`, Python `ast.parse`, or Tcl `info complete`.

## Requirements

ASAP7 PDK, OpenROAD-flow-scripts, Yosys, KLayout, Kepler-formal (LEC), Python 3 with cocotb, and Icarus Verilog and/or Verilator.

## Citation

If you use this code or the GDS, please cite the paper ([PDF](https://arxiv.org/pdf/2612.36377)):

```bibtex
@misc{dong2026chipdesign,
  title         = {Chip Design by Conversation: A 125 mm$^2$ {NPU} Array from {RTL} to Layout},
  author        = {Dong, Shaohua},
  year          = {2026},
  eprint        = {2612.36377},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AR},
  url           = {https://arxiv.org/abs/2612.36377}
}
```

## License

Apache License 2.0; see [LICENSE](LICENSE). Files derived from third-party projects, such as platform scripts from OpenROAD-flow-scripts, and the ASAP7 PDK remain under their own licenses.
