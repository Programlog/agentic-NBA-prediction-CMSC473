# Project Roadmap and Milestones

**Course:** CMSC473 · **Team:** Praharsh Nanduri, Kiran Manoj, Prannav Chettipalayam, Varun Kota

**Status reviewed:** November 30, 2026, main `5a8dd7b` plus local readiness edits.

**Summary:** all research is done and saved, including inconclusive results. What remains is
delivery: review, paper, slides, demo rehearsal and submission.

## Completed research

| Workstream | Status | Evidence |
|---|---|---|
| Data and traditional baselines | Implemented and evaluated on each study's cohort | [Results overview](../README.md) |
| Video boxes and pose | Done; measurement and look-ahead limits remain | [H1 results](h1_results.md), [pose study](h1_pose_round.md) |
| Single vs multi-agent LLMs | Frozen H2 done; the advantage holds only for that configuration | [H2 experiments](../experiments/h2/README.md) |
| Unified comparison, player skill | Experiments 10 and 11 done (exploratory); planned comparisons inconclusive | [10](../experiments/h2/10_matched_feature_comparison/README.md), [11](../experiments/h2/11_player_skill_retrieval/README.md) |
| H1 robustness and failure analysis | Done (exploratory); round 3 finds no detectable held-out gain | [Round 3](h1_round3.md), [H1 log](h1_experiments.md) |

Open caveats:

- H1's test interval includes zero.
- Even the seven-feature follow-ups use future frames to pick releases and filter boxes.
- How player history is built across development folds still needs a check.

## Remaining delivery work

1. Review the readiness changes and the
   [current verification record](final_reproducibility_audit.md#current-readiness-check-november-30-2026).
2. Write and review the paper and slides against the [claim audit](final_research_claim_audit.md).
3. Rehearse the [artifact-based demo](final_demo_readiness.md) on the presentation machine.
4. Confirm course requirements, responsibilities and submission. The research results and
   local checks do not cover these.

The [phase checklist](phases.md) has detailed status and an archived October 27 plan. That
archive reflects the branches and machines of the time, not today's assignments. Reproduce
frozen studies with their pinned code.
