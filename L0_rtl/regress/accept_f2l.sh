#!/bin/bash
# F2-l regression acceptance (runs automatically in the job chain): bash accept_f2l.sh <regression job id>
#   checks: F2-l regression "all passed" (results bit-identical; cycles identical to F2-k; LCH / CFG / ENF_ERROR 0 times) / work tree only changes gemm_top5.v.
#   Commits only if all hold (cycle baseline unchanged, no replacement needed).
NPU=${NPU:-$HOME/npu}
cd $NPU/chip3 || exit 1
fail() { echo "<<< stopped: $1 -- nothing was changed, later jobs will be cancelled automatically; paste this log to Claude"; exit 1; }
J=$1; L=$NPU/logs/regress_f2l_$J.txt; O=$NPU/logs/reg_f2l
[ -n "$J" ] && [ -f "$L" ] || fail "regression log $L not found"
grep -q "^end " $L || fail "regression did not end normally"
echo "== 1) repository state"
if git log --oneline | head -3 | grep -q " F2-l:"; then echo "   F2-l already committed, skipping"; exit 0; fi
git log --oneline | head -1 | grep -q " F2-k:" || fail "the latest commit is not F2-k"
[ "$(git diff HEAD --name-only -- '*.v' syn/run_syn.py baseline_times.txt r2_run_ld.txt r2_run_pd.txt r2_top.txt | sort | tr '\n' ' ')" = "gemm_top5.v " ] || { git status --short -uno; fail "the changed files are not F2-l's gemm_top5.v"; }
grep -q "F2-l" gemm_top5.v && grep -q "u_lch" gemm_top5.v || fail "no F2-l change in gemm_top5.v"
[ $O/new_times.txt -nt $NPU/gate_f2l.sh ] && [ -s $O/prefill_full.txt ] || fail "results in logs/reg_f2l are older than gate_f2l.sh / no prefill full text (not from this regression)"
echo "   work tree only changes gemm_top5.v; logs/reg_f2l is the output of this regression"
echo "== 2) regression check (results bit-identical; cycles identical to F2-k)"
grep -q "^summary: F2-l regression all passed" $L || { tail -30 $L; fail "regression did not fully pass"; }
c=$(cat $L $O/*.txt | grep -a "LCH_ERROR" | grep -vc "times"); [ "$c" = 0 ] || fail "LCH_ERROR $c times"
c=$(cat $L $(ls $O/*.txt | grep -v prefill_full) | grep -a "CFG_ERROR" | grep -vc "times"); [ "$c" = 0 ] || fail "CFG_ERROR $c times"
c=$(cat $L $(ls $O/*.txt | grep -v prefill_full) | grep -a "ENF_ERROR" | grep -vc "times"); [ "$c" = 0 ] || fail "ENF_ERROR $c times"
grep -E "^23/23|^passed \(|^run_|changed numbers|^result: |_ERROR" $L | sed 's/^/   /'
echo "== 3) commit F2-l"
git add gemm_top5.v
git commit -q -F - << MSG || fail "commit F2-l"
F2-l: start signal start_q && !busy_r computed one cycle early, replicated 23 times per region (results and cycles unchanged)

Worst-path analysis: after CTS in round 14 (F2-k) the worst 11 TT paths are all clock-gating checks starting from start_q (fanout 35),
through start_q && !busy_r over long wires (16.5 buffer stages, 390 ps of wire) to the clock gates of the control registers of each group in gemm_top5
(stall_cnt -320 ps, address / DMA / resid / output counter); the SS worst -733 ps is also this path. 757.8 MHz after CTS.
gemm_top5: lch_n = next-cycle value of !rst && start && !busy_r (matching the state machine term by term), en_rep replicated R + 7 times:
each AMB bank (lv clear) / m_re / o_we / generator / DMA / resid / output counter / stall_cnt.
Main state machine: normal updates unchanged; the initialization in the start cycle moved later and overridden per group with the local copy (later assignment wins, same result).
Simulation assertion: each copy must equal start_q && !busy_r (LCH_ERROR).
Regression $J: results bit-identical, cycles identical to F2-k, LCH / CFG / ENF_ERROR 0 times (details in logs/regress_f2l_$J.txt).

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
MSG
echo "   $(git log --oneline | head -1)"
[ -z "$(git status --short -uno -- '*.v' syn/run_syn.py)" ] || { git status --short -uno; fail "uncommitted changes remain"; }
echo "== done: F2-l committed"
