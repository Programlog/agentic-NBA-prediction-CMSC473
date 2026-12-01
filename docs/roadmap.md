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

We have saved results for these studies, including the inconclusive ones. H1's test interval
includes zero. Even the seven-feature follow-ups still use future frames to select releases
and filter boxes. We also need to check how player history is built across development folds.

## Remaining delivery work

1. Review the readiness changes and [current verification record](final_reproducibility_audit.md#current-readiness-check-november-30-2026).
2. Prepare and review the final paper and slides against the [claim audit](final_research_claim_audit.md).
3. Rehearse the [artifact-based demo](final_demo_readiness.md) on the presentation machine.
4. Confirm course requirements, responsibilities, and submission. These deliverables are not
   verified by the research results or local checks.

The [phase checklist](phases.md) has the detailed status and an archived October 27 plan.
That archive describes the branches and machines at the time; it does not assign today's work.
Use the pinned code for frozen-study reproduction. The paper, slides, rehearsal, and submission
are separate delivery tasks.
