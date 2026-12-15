---
type: Experiment
title: Mimir2 architecture findings through 2026-10-28
description: Measured XXS scratch results and separate continual-pretraining implications.
status: draft
confidence: medium
last_updated: 2026-10-28
---
# Evidence and limits

The DFM15 XXS campaign uses fresh initialization, seed 0, 20,000 steps and a
common token budget. It is not a continual-pretraining experiment. Configuration
inspection found no initialize_from/resume checkpoint. Final-window means below
use 200 logged training batches at steps 19005–20000, not held-out loss.
Engram/MoE/MoS roughly double the 5.505M parameters excluding input embeddings and
LM head. Those excluded matrices contain 134.218M parameters: total model size
only increases from about 139.7M to 145.2M. Dense mixtures are not FLOP-matched.
No replicated seeds, statistical significance or matched wall-clock conclusion
is established. Evidence: [extracted results](../../qualification/architecture-findings-2026-10-28.json).

| Configuration | Mean training loss |
|---|---:|
| Baseline | 2.60631 |
| Engram | 2.58491 |
| L MoE | 2.58474 |
| Balanced L MoE | 2.59370 |
| L MoS | 2.67969 |
| Balanced L MoS | 2.67681 |
| Muon original matrix rate | 3.62950 |
| Muon matrix rate ×100 | 2.34397 |

The original Engram/MoE near-tie persists. Balancing slightly worsens MoE loss
and only marginally improves MoS loss; it is not demonstrated to improve loss
universally. The balanced flag also changes softmax affinities to sigmoid, so
this is not a clean bias-controller-only ablation. These mixtures operate in L;
H-only MoE plus L MoS, persistent H and per-branch L mixtures were not tested in
this campaign.

Supersedes the preliminary negative Muon interpretation: the ×100 run finished
and has 10.1% lower training loss than baseline without added parameters. This
is an optimizer configuration result, not an architectural capacity result.
The multiplier applies to hidden matrix updates and their decoupled weight decay;
auxiliary AdamW rates stay unchanged. No completed ×300 metrics were found.

# Downstream qualification

Extracted only successful Inspect logs referenced by per-task receipts. Tasks
are incomplete across models and no complete leaderboard average is asserted.
Training loss does not consistently predict these generation-based task scores.
For example baseline/MoE/balanced-MoE BoolQ accuracies are 50.44/53.17/54.08%; ARC
accuracies are 22.97/25.69/25.55%. However DROP F1 is lower for all capacity
variants than baseline. The ×100 Muon run improves ARC (24.71% versus 22.97%) but
not GSM8K (0.53% versus 0.68%) or small Danish PIQA (38.89% versus 54.63%, n=108).
This is mixed evidence, not demonstrated general downstream superiority.

Many scores remain weak, and balanced-MoS DROP exhausted the output cap on every
request at the observed near-complete snapshot. Generation termination/answer
format behavior can therefore obscure architectural comparisons. This does not
establish whether learned EOS behavior or a template/inference issue caused it.

# Continual-pretraining implications (not measured outcomes)

Additive gated memories and cloned experts offer migration paths that can retain
the starting computation when appropriately initialized. N-gram alpha starts at
zero; expert upcycling clones source weights. Exact output preservation must be
verified for the selected feature combination. Controlled ramps and separate
rates for existing/new parameters are plausible experiments, not established
CPT gains. Weight-only initialization is distinct from exact optimizer/EMA/data
continuation. Explicit CPU upcycling helpers can clone supported optimizer state
only with matching optimizer type and slot structure.

H/L expert composition and residual branches are independent configuration axes.
Persistent H avoids collapsing retained H streams at every depth boundary;
branch-specific L mixing avoids feeding an identical expert mixture to every H
branch. Top-1 routing cannot provide different mixtures of selected experts;
at least two selected experts are required. These extensions have native CPU
correctness tests but no measured learning advantage here, and the pinned
export/serving path rejects them. Looped recurrence with zero H provides an
L-only recursion control, but changes state flow/backprop allocation and is not
a semantics-preserving switch for a pretrained hierarchical checkpoint.

For scratch training, the immediate evidence favors optimizer calibration before
expensive capacity expansion; Engram and L MoE merit further ablation. For CPT,
compare identity-preserving additions/upcycling against an unchanged continued
baseline, evaluating both adaptation and retained capabilities. Neither proposal
is a claim that the combined configurations have already been trained.
