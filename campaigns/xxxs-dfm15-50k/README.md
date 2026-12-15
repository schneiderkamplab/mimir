# XXXS DFM15 50K architecture comparison

Four fresh seed-0 runs: baseline, L MoE (four experts/top-1), L MoS (three
stacks/top-1), and contextual n-gram memory (orders 2/3, 6,400 buckets, four
heads). XXXS uses width 128, one 128-dimensional attention head, three H and three
L layers, with the existing hierarchical recurrence. Dense expert execution,
shared MoS state and default-disabled bias balancing are retained.

All four use Muon with matrix LR multiplier 100, base/auxiliary LR 0.00022,
automatic recurrence scaling and the existing 2K-step optimizer warmup. This is
a common optimizer choice informed by XXS results, not a qualified optimum for
XXXS. Each run receives 50K steps ×196,608 tokens =9,830,400,000 tokens from the
same DFM15 sampled corpus. Checkpoints are saved every 5K; evaluation occurs at
50K using EMA export. No previous checkpoint initializes these runs.

Capacity excludes embeddings/head: baseline 1,671,168; MoE 3,442,188; MoS
3,342,723; Engram 3,342,336. MoE is 2.99% above the doubling target; the recipe
explicitly permits 4% rather than silently altering expert width/depth. These
runs match capacity approximately, not FLOPs. Counts are in parameters.json.

Preparation uses `tools/prepare_xxs_ablation.py --recipe
campaigns/xxxs-dfm15-50k/recipe.json` plus explicit corpus/tokenizer/template and
output paths. It initially holds all jobs. The scheduled runtime campaign is
`.runtime/campaigns/xxxs-dfm15-50k`; preparation.json identifies its live local-disk
SQLite queue under /var/tmp, and runner.json records the one coordinator.
The runtime scheduled-plan.json includes serving CUDA, isolated EuroEval,
PIQA data and interpreter settings; these machine-specific paths are not defaults.

Training is serial on eight GPUs and waits for unrelated GPU users. Each run has
40 evaluation jobs, TP=1, with dynamic GPU assignment. DROP's 9,535 frozen sample
IDs are partitioned into eight disjoint shards and merged with the original
sample/pass statistics. The prompt and generation cap are unchanged. The next
training run depends on terminal evaluations, not successful publication.
