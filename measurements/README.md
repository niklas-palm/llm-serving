# Measurements

The rows behind the numbers in [docs/tuning.md](../docs/tuning.md), as data. One file for throughput
and latency, one for output quality, one for agentic quality. Every row carries the conditions it was measured under, so a
number can be compared with another only when those columns match.

| File | One row is | Rows |
|---|---|---|
| `benchmarks.csv` | one concurrency level of one benchmark run: hardware, engines, model, weights, KV precision, topology, flags, kernels, prompt shape, cache state, and the results (req/s, tokens/s, p50/p95/p99, time to first token where streamed, decode speed per request) | 5,000+ |
| `quality.csv` | one metric of one evaluation of one served configuration: family, model, weights, KV precision, thinking setting, task, setting, score, standard error | 370+ |
| `agentic.csv` | one metric of one agentic benchmark on one served configuration: family, model, weights, KV precision, engines, benchmark, metric, value, n, harness | 270+ |

All rows are vLLM 0.28.0 in this project's container except where `engine_version` says otherwise: the
0.29.0 rows dated 2026-09-16 (Gemma 4) and 2026-09-25 (the 0.29.0 halves of an A/B against 0.28.0 on one host;
0.29.0 measured within ±5% of 0.28.0 on the same models), and every row dated 2026-09-29 to 2026-10-01, which
reads 0.30.0. Those last are large models on one 8 x B200 host (`p6-b200.48xlarge`) and one 8 x H100 host
(`p5.48xlarge`), both through Capacity Blocks in us-west-2. They include image-input rows on Qwen3.8-Flash-Next,
sent the way `scripts/benchmark.py --images` sends them: their `prompt_tokens` is the text only and `flags`
names the images. Rows dated 2026-10-24 and 2026-10-25 come from one 8 x B200 host on spot in ap-south-1,
eight engines at TP=1 unless `topology` says otherwise, on the version `engine_version` names (0.29.0, 0.30.0
or 0.32.0), every run with `--ignore-eos`; the quality rows of that date ran at 0.75 utilisation with the
model's full context, and the `notes` column says when a drafter was on. Rows dated 2026-10-25 and 2026-10-26 in ap-northeast-1 come from one 8 x H100 host (`p5.48xlarge`) on spot, on the version `engine_version` names; `flags` says when a kernel was forced. Rows dated 2026-10-29 come from one 8 x B200 host (`p6-b200.48xlarge`) on spot in ap-south-1, on the topology the `topology` column names; `flags` says when FlashInfer autotuning was off, the drafter, and the long-context budget. Rows dated 2026-11-05 come from one `g7e.2xlarge` on spot in ap-south-1, every pair back to back on that host: 0.29.0 against 0.32.0 on the version `engine_version` names, `kernels` naming the fp8 MoE kernel and `flags` saying when `VLLM_MOE_USE_DEEP_GEMM=0` chose it; the quality rows of that date ran at 0.80 utilisation with a 2,048-token prefill chunk, as the 2026-09-25 ones. Rows dated 2026-11-06 come from one 8 x H100 host (`p5.48xlarge`) on spot in ap-northeast-1, eight engines at TP=1, every pair on that host; `kernels` names the fp8 MoE kernel and `flags` says when it was forced. Of those, the `ref` rows at 1,000-token unique prompts of c18h-v32-q30-triton ran at 0.29 to 0.54x of the same configuration's other run (its other shapes within 2%): the first shape after that deploy, cause not established, so compare that tag on its other shapes. Rows dated 2026-11-27 come from one `g7e.2xlarge` and one 8 x B200 host (`p6-b200.48xlarge`), both on spot in ap-south-1, every pair back to back on its host: on g7e 0.32.0 against 0.34.0 and 0.34.0's KV sizing and block size, `flags` naming what changed, and Inkling 2 Mini in its day-0 image (`engine_version` names it); on B200 each fp8 MoE kernel, `flags` naming the forced one (c19b-q30-triton repeats vLLM's own pick, which is FlashInfer on B200), and two new models with and without their drafters, `topology` naming the engines; the quality rows of that date ran at 0.80 utilisation with a 2,048-token prefill chunk. Rows dated 2026-12-02 are Amazon's Ergo on one 8 x B200 host on spot in ap-south-1, from vLLM's Ergo image, every pair on that host: `flags` names the drafter and the running cap (`max-num-seqs`), `topology` the attention layout; the `ttft*` shapes of c20-ergo-dspark and c20-ergo read 0 for time to first token (the benchmark then missed the `reasoning` delta field Ergo streams its thinking in) and their `ttftr*` repeats carry it; its GSM8K rows are the full test set at the model's sampling defaults with reasoning on; c20-ergo8's longout row at 512 in flight has 235 failed requests (cause not established) and c20-ergo-dspark's ttftr1k row at 256 has one. Rows dated 2026-12-05 are Qwen4-35B-A3B-FP8 from vLLM's Qwen4 image and the shipped Qwen3-30B on vLLM 0.34.0, all on one `g7e.2xlarge` on spot in ap-south-1: `kv_cache` names nvfp4 or fp8, `flags` the drafter and where the n-gram table lived; the decode, longout and cap2000 shapes ran without `--ignore-eos`, so their answer lengths differ between the two models and those rows do not compare them; its GSM8K rows are at each model's sampling defaults, with thinking on and off. All are measured through the CloudFront endpoint
from an in-region client with `scripts/benchmark.py` (60 to 120 s per level after warm-up) and
`scripts/quality.py` (lm-evaluation-harness 0.4.13; the quality rows dated 2026-09-10 are the standard
suite, evaluation deployments at 0.80 utilisation with a 2,048-token prefill chunk, thinking off; the Gemma 4 rows
dated 2026-09-16 ran at 0.75 with a 3,072-token chunk, their log-likelihood tasks wrapped in the chat template
and without wikitext, as the `notes` column says). The agentic rows are the published scaffolds run against the endpoint with the serving defaults: BFCL v4 (bfcl-eval), tau2-bench with Claude Sonnet 4.5 as the fixed user simulator and judge, mini-swe-agent on SWE-bench Verified graded by the official harness, and `scripts/extraction.py`. `concurrency_total` is requests in flight across the whole fleet or host;
`concurrency_per_engine` divides by `engines`. `cache` is `unique` (a nonce in front of every prompt),
`shared` (one prefix for all), or the multi-turn conversations of `turns` > 1.

Reading it:

```bash
# one model, unique prompts, all hardware: req/s at 64 per engine
python3 - <<'PY'
import csv
for r in csv.DictReader(open("measurements/benchmarks.csv")):
    if r["model"].endswith("30B-A3B-Instruct-2507-FP8") and r["shape"] == "ref" and r["cache"] == "unique" \
       and float(r["concurrency_per_engine"]) == 64:
        print(f'{r["date"]} {r["instance"]:18} {r["flags"][:40]:40} {float(r["rps"]):6.1f} req/s  p95 {r["p95_s"]} s')
PY
```

Two runs of the same configuration differ by about ±4% on throughput and ±25% on the p95 of time to
first token; treat smaller differences as noise. Rows are appended, never rewritten: a new engine
version gets new rows with its own `engine_version`, and the old ones stay for the comparison.
