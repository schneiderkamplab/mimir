---
type: Implementation Record
title: Recurrent cross-state Transformers and vLLM adapters
description: Opt-in H/L cross-attention export and serving, with explicit qualification limits.
status: draft
confidence: high
last_updated: 2026-11-22
---
# Cross-state serving

`recurrent_cross_attention=true` replaces each H/L input addition with gated
cross-attention: normalized receiving state supplies query/gate, normalized
other state supplies key/value; receiving residual is retained. Each direction
shares its weights across calls but every recurrent call owns independent KV.
Supported scope is PrefixLM, one stack expert, no invocation gates. Default
behavior remains unchanged. With H2/L3, cache depth increases by eight slots.

Both dependency patches include the opt-in implementation. Transformers uses
split gate/Q/K/V weights; vLLM packs gate/Q and K/V separately and uses its
existing PrefixLM paged attention backend. Native cross projection conversion
is strict; tensor shape and key completeness are checked by model loading.
The modular Transformers source accompanies generated implementation changes.
`tools/refresh_cross_state_patches.py --check` verifies patch application against
fork HEADs and Python syntax without modifying installed forks.

Qualification on 2026-11-22 included 17 Transformers tests plus 16 subtests passed,
including default regressions, cross-state future/batch isolation and cache
parity. Nine existing vLLM CPU contract tests and three added cross projection/
cache-layout tests passed. The source training repository separately checked
native packed PrefixLM logits against strict-converted HF logits and two
cached decode positions (one passing CPU test). These are not GPU-serving
qualification. A full CPU run completed with 370 passes, 28 subtests, 4 skips and 4 environment failures (one missing Git metadata, three missing Inspect AI). The Git metadata case passed after restoring access to repository provenance. Real vLLM prefill/decode remains pending;
no training experiment has been queued based on these partial checks.

Shared-filesystem source discovery stalled in uninterruptible reads. A local
checkout from `git archive HEAD`, with the reproducible patches applied, ran
the focused tests successfully. The fallback Python required the pinned newer
Hugging Face Hub and tokenizers packages. Installed environments and active
production jobs were not changed. Use local scratch for disposable checks.

## GPU qualification and deployment completed (2026-11-22)

Superseding the pending GPU status above: both B200 nodes passed actual BF16
vLLM eager TP1 prefill and cached decoding: three prompts, twelve generated
tokens, 16 cache slots, maximum full-vocabulary log-probability difference from
Transformers of 0.003933. FLASH_ATTN was selected explicitly; FlashInfer sampling
was disabled to avoid an unrelated compiler startup dependency. A fixed 64 MiB
KV cache kept qualification bounded. CUDA-graph/compiled serving is unqualified.
Evidence is under `qualification/cross-state-20261122/`.

The source project's scheduler queued 17,632 rows after the current complete
B-fullBP run and before B-cycles, using isolated adapter sources and the
qualified eager mode. Its canonical tokenizer matched six reference samples.
No existing training Python installation or serving fork was replaced.

The three remaining evaluation-only CPU checks could not be requalified in the fallback environment: importing Inspect AI stalled in shared dependency reads. The bounded retry was stopped; model/export/serving qualification above passed.

The archived qualification logs use placeholders for local paths. The original test outcomes are preserved.
