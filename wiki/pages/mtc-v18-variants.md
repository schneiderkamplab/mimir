---
type: Runbook
title: MTC v1.8 training variants
description: Rebuild and verification of DFM15-daen and DFM15-decontaminated.
status: draft
confidence: high
last_updated: 2026-12-21
---
# MTC v1.8 training variants

The 2026-12-21 clarification supersedes the DFM11-daen spelling. The
requested historical DA/EN corpus is DFM15-daen. See the
[variant commands](../../MTCv1.8/README.md) and
[shared MTC lineage](training-corpus-rebuild.md).

The [DA/EN builder](../../tools/build_mtc_v18_daen.py) needs the direct
agreement-backed lineage and both math conditioning maps. Source selection
precedes sampling. The original source decisions retain 393,154,086 rows
across 15,513 tasks. The frozen selection records the historical language
screening, including its limitations for mixed prose and code. Replaying
source lengths from the historical pool reproduced all 12 index hashes
and 298,658,095,777 sampled tokens across three epochs. The reconstructed
65,536-entry tokenizer and the complete 331,478,973-token extension matched
their historical hashes. Seven complete retokenized shards
matched their original receipts, covering each generation from DFM11 to
DFM15 and the GSM and linguistic quality additions. Full retokenization
and the 630 GB backing copy have not been repeated.

The [decontaminated builder](../../tools/build_mtc_v18_decontaminated.py)
excludes agreement data. Its new check-indices command matched all 16
arrays in the historical corpus. The verify command also streams retained
token blocks. A fixture tests block boundaries and corruption detection.
The earlier full block comparison is documented in the shared runbook.
The combined CPU run covered 30 tests for MTC v1.5, v1.8 and DFM16.
