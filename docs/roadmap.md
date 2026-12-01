# Project Roadmap and Milestones

**Course:** CMSC473

**Team:** Praharsh Nanduri, Kiran Manoj, Prannav Chettipalayam, Varun Kota

**Status reviewed:** November 30, 2026, main `5a8dd7b` plus local readiness edits.

## Completed research

| Workstream | Current status | Evidence |
|---|---|---|
| Data and traditional baselines | Implemented and evaluated on the study-specific cohorts | [Results overview](../README.md) |
| Video boxes and pose | Implemented and investigated; measurement and look-ahead limitations remain | [H1 results](h1_results.md), [pose study](h1_pose_round.md) |
| Single and multi-agent LLMs | Frozen H2 complete; advantage over the matched LLM is configuration-specific | [H2 experiments](../experiments/h2/README.md) |
| Unified comparison and player skill | Experiments 10 and 11 complete, exploratory; planned comparisons inconclusive | [10](../experiments/h2/10_matched_feature_comparison/README.md), [11](../experiments/h2/11_player_skill_retrieval/README.md) |
| H1 robustness and failure analysis | Complete as exploratory studies; round 3 adds no detectable held-out gain | [Round 3](h1_round3.md), [H1 log](h1_experiments.md) |

Completion means saved experimental evidence exists; it does not mean a hypothesis was
confirmed. H1's test interval includes zero. The seven-feature follow-ups retain release-selection
and full-clip-filter look-ahead, and development CV needs fold-aware history validation.

## Remaining delivery work

1. Review the readiness changes and [current verification record](final_reproducibility_audit.md#current-readiness-check-november-30-2026).
2. Prepare and review the final paper and slides against the [claim audit](final_research_claim_audit.md).
3. Rehearse the [artifact-based demo](final_demo_readiness.md) on the presentation machine.
4. Confirm course requirements, responsibilities, and submission. These deliverables are not
   verified by the research results or local checks.

See the [phase checklist](phases.md) for exact completion boundaries. Its archived October 27
plan preserves the early schedule and technical recipes; its old branch and machine states are
historical. Reproduction of frozen runs must follow their pinned implementations.

No active-branch ownership is inferred from old roadmap entries. This readiness pass does not
run new experiments, acquire data, prepare the final paper/slides, commit, push, or submit.
