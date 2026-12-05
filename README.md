# LLM Serving with vLLM

Deploy an open-weight LLM with [vLLM](https://github.com/vllm-project/vllm) on AWS GPU instances behind
a load balancer, with an OpenAI-compatible API.

Any model vLLM serves: `modelId` is a Hugging Face repo id, and the stack derives the GPUs per engine
from the model's size. It has served over twenty models from 8B to 1.6T parameters, dense,
mixture-of-experts and hybrid, in bf16, fp8 and five 4-bit formats, on one GPU and on eight; the table in
[Configure](#configure) lists them with the settings each needed beyond `modelId`.

Three GPU families: **g7e** (RTX PRO 6000 Blackwell, 96 GB, one to eight GPUs) is the default and where most
measurements were made; **p5** (H100, 80 GB) and **p6-b200** (B200, 179 GB, eight GPUs) run the models
that need several large GPUs, usually bought as a [Capacity Block](#capacity-blocks). The shipped default
is a model that fits one g7e GPU with room for a large cache.

This is a vLLM deployment, not a generic container host. The entrypoint turns the config keys into vLLM
flags, the tuning doc measures vLLM settings, and the dashboard reads vLLM's own metrics (queue depth,
KV cache, time to first token, request sizes, prefix cache hits). Another engine would mean replacing
`container/serve`, the `tuning` block and the metrics shortlist in the stack.

One CDK stack, one config file. You get an endpoint serving the **Responses API**
(`/v1/responses`) and **Chat Completions** (`/v1/chat/completions`), authenticated with an API key.

```
  HTTPS + Bearer key                   VPC origin      internal      ECS service (1..N engines)
  ────────────────►  CloudFront  ───────────────────►  ALB  ──────►  on GPU instances, running vLLM
```

The defaults come from measurements on this hardware; [docs/tuning.md](docs/tuning.md) has the numbers and
says which GPU each was measured on.
[docs/troubleshooting.md](docs/troubleshooting.md) is organised by symptom.

**What it costs:** one `g7e.2xlarge` is about $3.30/hour on-demand, the shipped 16 about $53/hour;
idle at zero instances about $60/month. An 8-GPU p5 or p6-b200 costs many times one g7e per hour, usually
prepaid for the length of a Capacity Block. Details and how to stop paying: [Operating](#operating).

---

## Quickstart

The default fleet is **16 `g7e.2xlarge`**, autoscaling to 24: 128 vCPU at the minimum, 192 at the
ceiling. Request the G-instance quota for that before deploying (see [Check your quota](#check-your-quota));
a fresh account rarely has it. With less quota, lower `instanceCount` and `maxInstanceCount` in
`config.local.yaml` to what fits, and raise them later. For a first deployment, set `useSpot: true` there
too: on-demand g7e.2xlarge had no capacity in several regions on the same afternoon while spot launched in
a minute more often than not.

```bash
pip install -r requirements.txt && npm install -g aws-cdk

# Edit config.yaml: region, instanceType, modelId.
# Pick a region that has g7e and check the quota matching your `useSpot` setting; see "Before you start".

# Build the serving image. Runs in CodeBuild, not on your machine; ~10-15 min.
python3 scripts/build_image.py --write-config

# Deploy. ~15 min for infrastructure (CloudFront is the slow part), then several more while the model loads.
cd infra && cdk bootstrap && cdk deploy && cd ..

# Print the endpoint, the key, a ready-to-paste curl and Python snippet,
# and the exact smoke-test command with your values already filled in.
python3 scripts/endpoint_info.py

# Then run the smoke test it printed: health, both APIs, streaming, 64 concurrent requests.
```

[Deploy](#deploy) has the detail behind each step.

**The endpoint is HTTPS out of the box**: a CloudFront URL with its own certificate; no domain,
certificate, or hosted zone needed. See [Access](#access) for the one limit.

---

## Before you start

- An AWS account and credentials
- The **AWS CLI**, configured
- Permissions to create: CloudFormation, EC2, ECS, ELB, ECR, S3, CodeBuild, Secrets Manager, CloudFront,
  and IAM, including `iam:CreateRole`, `iam:PutRolePolicy` **and `iam:PassRole`** (the scripts create a
  CodeBuild service role and pass it)
- Node.js 20 or 22 LTS (for the CDK CLI; newer majors work but jsii warns) and Python 3.11 or 3.12.
  `requirements.txt` pins exact versions; loosen them if you must, but they are what was tested
- A virtualenv; system and Homebrew Python refuse `pip install` without one:
  `python3 -m venv .venv && source .venv/bin/activate`

**Docker is not required.** The image is built in CodeBuild, so Docker Hub → build → ECR stays inside
AWS, with no cross-architecture risk from an ARM laptop building x86_64.

**There is no AMI to build.** The stack resolves the **ECS-optimised Amazon Linux 2023 GPU AMI** from
its SSM public parameter at deploy time; the same config works in any region, and driver updates arrive
by redeploying. Do not use the Amazon Linux **2** GPU AMI: its driver is too old, the instance registers
with **zero** GPUs, and tasks hang forever. See [docs/troubleshooting.md](docs/troubleshooting.md).

### Check your quota

The most common reason a deployment never gets an instance. Increases can take hours. **Spot and
on-demand have separate quotas.**

| Quota | Code | Typical default |
|---|---|---|
| All G and VT Spot Instance Requests (g7e) | `L-3819A6DF` | **64 vCPU** |
| Running On-Demand G and VT instances (g7e) | `L-DB2E81BA` | 64–768 vCPU (varies) |
| All P Spot Instance Requests (p5, p6-b200) | `L-7212CCBC` | often 0 |
| Running On-Demand P instances (p5, p6-b200) | `L-417A185B` | often 0 |

Quotas count vCPU, so the number you need is vCPU per instance times instance count:

| Instance | GPUs | GPU memory | vCPU | Host RAM | Quota family |
|---|---|---|---|---|---|
| `g7e.2xlarge` | 1 × RTX PRO 6000 | 96 GiB | 8 | 64 GiB | G |
| `g7e.4xlarge` | 1 × RTX PRO 6000 | 96 GiB | 16 | 128 GiB | G |
| `g7e.8xlarge` | 1 × RTX PRO 6000 | 96 GiB | 32 | 256 GiB | G |
| `g7e.12xlarge` | 2 × RTX PRO 6000 | 192 GiB | 48 | 512 GiB | G |
| `g7e.24xlarge` | 4 × RTX PRO 6000 | 384 GiB | 96 | 1 TiB | G |
| `g7e.48xlarge` | 8 × RTX PRO 6000 | 768 GiB | 192 | 2 TiB | G |
| `p5.4xlarge` | 1 × H100 | 80 GiB | 16 | 256 GiB | P |
| `p5.48xlarge` | 8 × H100 | 640 GiB | 192 | 2 TiB | P |
| `p6-b200.48xlarge` | 8 × B200 | 1,432 GiB | 192 | 2 TiB | P |

The shipped default of 16 `g7e.2xlarge` needs 128 vCPU of G quota.

For p5 and p6-b200 the quota is rarely the obstacle; capacity is, and a Capacity Block (below) is the
usual way in. **Otherwise check the quota that matches your `useSpot` setting**, or the stack succeeds and
no instance ever launches:

```bash
# useSpot: false (the shipped default) -> on-demand quota
aws service-quotas get-service-quota --region <region> \
  --service-code ec2 --quota-code L-DB2E81BA

# useSpot: true -> spot quota, which is the one people hit
aws service-quotas get-service-quota --region <region> \
  --service-code ec2 --quota-code L-3819A6DF
```

A new account's on-demand G quota is often lower than the table suggests, sometimes 0. To request an
increase:

```bash
aws service-quotas request-service-quota-increase --region <region> \
  --service-code ec2 --quota-code L-DB2E81BA --desired-value 96
```

Requests of roughly +50% over the current value are most likely to be approved automatically.

### Check for capacity

Quota and offerings say what you are allowed to launch, not what exists right now. On-demand g7e has had
no capacity in whole regions for hours at a time, and nothing tells you in advance. The eight-GPU H100 and
B200 runs behind the docs used spot or a Capacity Block. Spot has a signal:

```bash
aws ec2 get-spot-placement-scores --region <region> --region-names <region> \
  --instance-types g7e.2xlarge --target-capacity 6 --single-availability-zone \
  --query 'SpotPlacementScores[].[AvailabilityZoneId,Score]' --output text     # 10 is best, 1 is none
```

For on-demand there is no such API; the only test is a launch. The cheap version is one instance per
zone, terminated the moment it exists (a minute of billing when it succeeds, an immediate
`InsufficientInstanceCapacity` when it does not), in any subnet you have:

```bash
aws ec2 run-instances --region <region> --instance-type g7e.2xlarge --subnet-id <subnet> --count 1 \
  --image-id "$(aws ssm get-parameter --region <region> --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 --query Parameter.Value --output text)" \
  --query 'Instances[0].InstanceId' --output text   # then terminate it
```

Add `--instance-market-options MarketType=spot` to probe the spot pool instead; the two pools differ, and
an account may be able to get one and not the other.

Deploy step 3 shows how to read the same answer from a running deploy within minutes rather than after
CloudFormation's wait of up to three hours.

### Capacity Blocks

For the large GPU sizes, a Capacity Block for ML is often the only way in: you buy one or more instances
for a fixed window (a day, a week), paid up front, in one zone. Find and buy one:

```bash
aws ec2 describe-capacity-block-offerings --region <region> --instance-type p5.48xlarge \
  --instance-count 1 --capacity-duration-hours 24 \
  --query 'CapacityBlockOfferings[].[CapacityBlockOfferingId,AvailabilityZone,StartDate,UpfrontFee]' --output text
aws ec2 purchase-capacity-block --region <region> --capacity-block-offering-id <id> --instance-platform Linux/UNIX
```

Then set its id, the type, and its zone plus one more for the load balancer:

```yaml
# config.local.yaml
capacityBlockId: cr-0123456789abcdef0
instanceType: p5.48xlarge
availabilityZones: ["us-west-2c", "us-west-2a"]
useSpot: false
```

The stack reads the block at synth, launches the instances into it and only in its zone, and refuses a
type or zone that does not match. Three rules follow from how a block works:

- **Nothing launches before the start.** Deploy with both counts at 0 any time before, so the endpoint and
  CloudFront are ready, and raise the counts once the block is active.
- **EC2 terminates the instances 30 minutes before the end.** Park before that. The block is prepaid, so
  a late park costs no money, only the work in flight.
- **The block is the purchase model.** `useSpot` must be false.

### Check the instance type exists where you are deploying

g7e is not in every region:

```bash
aws ec2 describe-instance-type-offerings --region <region> \
  --location-type availability-zone \
  --filters Name=instance-type,Values=g7e.2xlarge \
  --query 'InstanceTypeOfferings[].Location'
```

Empty means pick another region. Fewer zones than the region has (`us-east-2`: three zones, g7e in two)
means launches into the missing zone fail with `Unsupported` and the group retries elsewhere; list the
zones in `availabilityZones` if you want to avoid the noise.

---

## Configure

Everything lives in [`config.yaml`](config.yaml), which documents each setting. The minimum config:

```yaml
region: us-east-2
instanceType: g7e.2xlarge
modelId: Qwen/Qwen3-30B-A3B-Instruct-2507
```

**Models this stack has served**, and what each needed beyond `modelId`. Everything else is derived or
measured default. Sizes are the checkpoint's, GPUs are per engine:

| Model | Kind | GPUs | Formats served | Beyond `modelId` |
|---|---|---|---|---|
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | MoE, 3B active | 1 | bf16, load-time fp8, publisher fp8; NVFP4 and GPTQ of the earlier release | nothing: the shipped default |
| `Qwen/Qwen3-Coder-30B-A3B-Instruct` | MoE, 3B active | 1 | bf16, fp8, AWQ, NVFP4 | `toolCallParser: qwen3_coder` |
| `Qwen/Qwen3-8B`, `Qwen/Qwen3-32B` | dense, thinking | 1 | bf16, fp8, AWQ, NVFP4 | `toolCallParser: hermes`; thinking off through `extraArgs`, or `reasoningParser: qwen3` |
| `Qwen/Qwen3.8-27B` | dense, thinking | 1 | bf16, fp8, NVFP4 | as above |
| `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | dense | 1 | bf16, fp8, NVFP4 (Red Hat builds) | `extraArgs: --tokenizer-mode mistral --config-format mistral --load-format mistral` for the official checkpoint; the NVFP4 build also needs `--limit-mm-per-prompt '{"image": 0}'`; `toolCallParser: mistral` |
| `Qwen/Qwen3-Next-80B-A3B-Instruct-FP8` | hybrid linear-attention MoE | 1 | fp8 | `maxModelLen: 32768` on a 96 GB card; its MTP head is one line in `extraArgs` (*Speculative decoding with EAGLE-3* in docs/tuning.md) |
| `openai/gpt-oss-120b` | MoE, MXFP4 | 1 | MXFP4 (the only build) | `toolCallParser: openai`, `reasoningParser: openai_gptoss`, `kvCacheDtype: auto`; `estimatedParamsBillions: 120` |
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` | hybrid MoE, NVFP4 | 1 | NVFP4 | `extraEnv: {VLLM_USE_FLASHINFER_MOE_FP4: "0", VLLM_NVFP4_GEMM_BACKEND: marlin}` and `gpuMemoryUtilization: 0.90` for a stable start |
| `Qwen/Qwen3-235B-A22B-Instruct-2507` | MoE, 22B active | 4 or 8 (H100) | publisher fp8 (block-quantised), bf16 | fp8: `tensorParallel: 4` and two engines per host, or 8 with `enableExpertParallel` (block-quantised weights refuse TP=8 without it); bf16: TP=8 with `maxModelLen: 32768` |
| `google/gemma-4-26B-A4B-it` | MoE, 3.8B active, hybrid sliding/global attention | 1 | bf16, Red Hat fp8, NVIDIA NVFP4 | `toolCallParser: gemma4` and `reasoningParser: gemma4`, the second even with thinking off (*Tool calling*); with the Red Hat, NVIDIA or Google builds `quantization: ""` (they declare their own method and the load-time flag conflicts: troubleshooting *does not match the quantization*); Apache-2.0, no token needed |
| `google/gemma-4-31B-it` | dense, hybrid attention | 1 | bf16, Red Hat fp8, Google QAT W4A16, NVIDIA NVFP4 | as above; in bf16 also `maxModelLen: 131072`: its 262k context does not fit next to 62 GB of weights on a 96 GB card (*Will my model fit?*) |
| `google/gemma-4-12B-it` | dense, encoder-free multimodal | 1 | bf16, Red Hat fp8, Google QAT W4A16 | as above |
| `Qwen/Qwen4-35B-A3B-FP8` (vLLM's Qwen4 image) | MoE, 3B active, linear and sparse attention, image and video in | 1 | publisher fp8 | the config below |

Served on eight H100s or eight B200s with vLLM 0.30.0, or 0.34.0 where the row says so. DeepSeek-V4-Flash
was also served on 0.32.0; the others were not re-run on later releases. Give all of them `extraEnv: {VLLM_ENGINE_READY_TIMEOUT_S: "1200"}` (troubleshooting, *never
becomes ready*), and raise `healthCheckGraceMinutes` for a first start longer than 30 minutes (*Health-check
grace for a slow first start* in docs/tuning.md):

| Model | Kind | GPUs | Formats served | Beyond `modelId` |
|---|---|---|---|---|
| `deepseek-ai/DeepSeek-V4-Flash-0731` | MLA MoE, sparse attention | 4 per engine | publisher (fp8, MXFP4 experts); NVIDIA's NVFP4 build failed on the recipe's MoE kernel | `extraArgs: --trust-remote-code --tokenizer-mode deepseek_v4 --block-size 256`; parsers `deepseek_v4`; `dataParallel: 4` with `enableExpertParallel` for long prompts (*The exception: MLA models*), at 0.90 on H100; its DSpark drafter is one `--speculative-config` (*How speculative decoding works*) |
| `deepseek-ai/DeepSeek-V4-Pro-0813` | MLA MoE, 1.6T | 8 (B200) | publisher | as Flash, `dataParallel: 8`, `maxModelLen: 24576`; use the dated repo, the undated one has no DSpark drafter |
| `zai-org/GLM-5.3` | MoE, 753 GB fp8 | 8 fp8, 4 NVFP4 (B200) | publisher fp8, NVIDIA NVFP4 | parsers `glm47`; it always thinks |
| `zai-org/GLM-5.3-Flash` | MoE | 2 to 8 | publisher fp8, NVIDIA NVFP4 | parsers `glm47`; on H100 TP=8 and `kvCacheDtype: auto` (the recipe: no fp8 KV on Hopper); it always thinks |
| `moonshotai/Kimi-K2.6` | MoE, 1T, native INT4 | 4 or 8 (B200) | INT4 | `extraArgs: --trust-remote-code --default-chat-template-kwargs '{"thinking": false}'` for thinking off; parsers `kimi_k2`; `kvCacheDtype: auto`; does not fit 8 × H100 at 32k |
| `MiniMaxAI/MiniMax-M2.7` | MoE | 2 (B200), 4 (H100) | publisher fp8 | `extraArgs: --trust-remote-code`; parsers `minimax_m2` |
| `MiniMaxAI/MiniMax-M3.1-Flash` (0.34.0) | MoE, sparse attention, 428B | 4 per engine (B200) | publisher | `kvCacheDtype: auto`, `extraArgs: --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype": "fp8"}' --block-size 128 --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}' --disable-hybrid-kv-cache-manager`, `extraEnv: {VLLM_FLOAT32_MATMUL_PRECISION: "high"}`, `maxModelLen: 131072`; parsers `minimax_m3`. The later `--kv-cache-dtype` wins: the recipe's NVFP4 KV cache needs CUDA 13.4 and the image has 13.0. Ran with `VLLM_ENGINE_READY_TIMEOUT_S: "3600"` and a start of about 12 minutes; its DSpark drafter is one `--speculative-config` |
| `Amazon-FMR/Ergo` (vLLM's Ergo image) | MoE, 1.1T / 55B active, sliding window on 3 of 4 layers | 8 (B200) | publisher MXFP4 experts; MXFP8 only without the drafter | the config below |
| `Qwen/Qwen3.8-Flash-Next-FP8` | hybrid MoE, multimodal | 4 or 8 (H100) | publisher fp8 | `kvCacheDtype: auto` (refuses fp8), `gpuMemoryUtilization: 0.85`, `enableExpertParallel`, `extraEnv: {VLLM_PLE_CPU_OFFLOAD: "1"}`, `extraArgs: --moe-backend triton --no-enable-flashinfer-autotune`; parsers `qwen3_coder` / `qwen3` |
| `Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8` | MoE, 35B active | 8 (H100) | publisher fp8 | `maxModelLen: 32768`; `toolCallParser: qwen3_coder` |
| `stepfun-ai/Step-3.7-Flash-FP8` | MoE | 4 (H100) | publisher fp8 | `extraArgs: --trust-remote-code`; parsers `step3p5` |

`XiaomiMiMo/MiMo-V2.6-Flash-RL` (fp8) does not load on vLLM 0.27 to 0.30; the fix (vllm#57508, #58142) is
on vLLM's main branch.
Inkling 2 is not in vLLM 0.34.0. `thinkingmachines/Inkling-2-Mini` served on one g7e from vLLM's day-0 image
(`vllm/vllm-openai:inkling-2-mini` as the Dockerfile's base, parsers `inkling`); its DSpark drafter fails there at
start (`no kernel image is available for execution on the device`). `Inkling-2-Small` did not load in its day-0
image on eight B200s (an assertion on its quantisation config, with or without `--quantization inkling2`).

Amazon's Ergo is not in a vLLM release yet. It served on one `p6-b200.48xlarge` from vLLM's Ergo image
(`FROM vllm/vllm-openai:amazon-fmr-ergo` in `container/Dockerfile` and a `TAG` of its own in `scripts/build_image.py`;
the tag moves, the build measured was 7fd7b0f) with the command vLLM's recipe site gives for eight B300s. Copy the
whole command, not only a preset's arguments in the recipe file: its strategy adds `--enable-expert-parallel`
(`enableExpertParallel` below), and the image refuses to start without it:

```yaml
instanceType: p6-b200.48xlarge
modelId: Amazon-FMR/Ergo
estimatedParamsBillions: 313     # the 626 GB checkpoint at the stack's 2 bytes a parameter
healthCheckGraceMinutes: 60      # the first start fetched 583 GiB in 19 min and served after 32
toolCallParser: ergo
reasoningParser: ergo
tuning:
  tensorParallel: 8
  enableExpertParallel: true
  maxNumBatchedTokens: 8192
extraArgs: >-
  --tool-strict-level function --override-generation-config '{"max_new_tokens": 131072}' --async-scheduling
  --moe-backend deep_gemm_mega_moe --attention-backend FLASHINFER --kv-cache-dtype-skip-layers sliding_window
  --enable-batch-sharded-sampling
  --attention-config '{"disable_flashinfer_q_quantization": true, "use_trtllm_attention": true, "flashinfer_balanced_decode": true, "flash_attn_balanced_decode": true}'
  --speculative-config '{"method": "dspark", "model": "Amazon-FMR/Ergo-dspark", "num_speculative_tokens": 8, "attention_backend": "FLASH_ATTN", "draft_sample_method": "probabilistic", "rejection_sample_method": "block"}'
  --draft-kv-pool
extraEnv:
  VLLM_USE_RUST_FRONTEND: "1"
  VLLM_ENGINE_READY_TIMEOUT_S: "3600"
  VLLM_ERGO_SP_FUSED_ALL_GATHER_MIN_ROWS: "2048"
  VLLM_ENABLE_GEMM_RS: "1"
  PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True"
  VLLM_ENABLE_STARTUP_PLAN: "0"  # this build refuses a saved startup plan on a restart (troubleshooting)
```

Measured with it (vLLM's Ergo image, 1k-token prompts and 190-token answers unless named):
- **Throughput:** 37.7 requests a second at 256 in flight on unique prompts, 64.8 on cached ones. Leave `maxNumSeqs`
  at the stack's 256: the recipe's 64 caps unique prompts at 22 from 64 in flight on, and the requests above 64 wait
  (time to first token 8.6 s at 256).
- **The drafter pays at every load:** without it 0.83x at the stack's cap and 0.77x at the recipe's (medians over 25
  rows, none faster), and one request decodes at 99 instead of 242 tokens a second (448 on a long answer).
- **Time to first token**, streamed, the first token of its reasoning: 46 ms alone, 0.15 s at 64 in flight with
  the recipe's cap; 0.45 s for a 32k prompt, 1.5 s for 100k, and 42 s for one prompt of 1,002,300 tokens sent from
  Europe (its upload included), which still found the fact hidden in it.
- **KV cache:** 72 and 71 GiB per GPU hold 14M tokens at the recipe's cap and 8.3M at 256 with the drafter, 17M
  without it at either cap: only the 16 global-attention layers keep the whole context. Shared
  prefixes come from the cache (94% of prompt tokens on a shared 1k prefix), and cached 16k and 32k prompts serve
  within 10% of cached 1k ones.
- **Answers:** GSM8K 97.3% +- 0.5 on the full test set at its sampling defaults (temperature 1.0, top_p 0.99).
  It always reasons unless asked not to: `"chat_template_kwargs": {"enable_thinking": false}` gave the same short
  answers in 3 to 13 tokens instead of 60 to 180. Tool calls (parallel and chained), strict tool schemas and
  `json_schema` output came back right, and `/v1/responses` works.
- **Other layouts:** attention DP2 x TP4 (64 requests per half) matched it overall, 1.00x over 25 rows (0.59 to
  1.12x), and 0.86x on 1k unique prompts at 512 in flight. The MXFP8 build failed at start with the drafter (an NCCL
  error during warm-up, cause not established); without it, at `maxModelLen` 131072 and utilisation 0.97, it held
  150 GiB of weights and 1.7M tokens of KV per GPU and served 0.77x of MXFP4 without the drafter, with the same GSM8K
  within error.

Qwen4-35B-A3B is not in a vLLM release yet either. Its FP8 build served on one `g7e.2xlarge` from vLLM's Qwen4 image
(`FROM vllm/vllm-openai:qwen4` and a `TAG` of its own; the build measured was f247de7) with the command vLLM's recipe site
gives for an RTX Pro 6000, plus one change. The recipe keeps the model's 20 GB n-gram table in host RAM, which the
container's 38 GiB on this instance (0.60 of 64 GiB) cannot hold: the engine was killed for memory twice. Keeping the table
on the GPU fits (`--engram-config`):

```yaml
instanceType: g7e.2xlarge
modelId: Qwen/Qwen4-35B-A3B-FP8
estimatedParamsBillions: 60   # 39.7 GB of weights and the 20.5 GB n-gram table, both on the GPU
toolCallParser: qwen4
reasoningParser: qwen4
tuning:
  kvCacheDtype: auto          # the nvfp4 below replaces it
extraArgs: >-
  --trust-remote-code --max-model-len auto --disable-flashinfer-autotune
  --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3, "index_share_for_mtp_iteration": true}'
  --engram-config '{"cpu_offload": false}'
extraEnv:
  VLLM_USE_RUST_FRONTEND: "1"
  VLLM_ENGINE_READY_TIMEOUT_S: "1800"
```

Measured with it on that host, against the shipped Qwen3-30B-A3B on the same host (1k-token prompts, 190-token answers):
- **Speed:** ahead on unique prompts at low load (1.12 to 1.24x at 8 in flight), behind at 64 (0.86 to 0.93x), and at
  the median, 1.07x; one request decodes at 216 tokens a second against 166.
- **Many requests at once:** at most 79 ran at a time with its cache full, so above that requests wait: median time to
  first token 4.5 s at 128 in flight and 12.4 s at 256, against Qwen3's 0.41 and 0.46 s. Why each request takes that much cache is not
  established.
- **Shared prefixes:** its cache keeps 2,176-token blocks (`Setting attention block size to 2176 tokens` in the log), and
  a 1k shared prefix got no cache hits at all. Cached 1k and 4k prompts served 0.70x of Qwen3's at the median (0.48 to
  1.02x, about half at 64 in flight). A 4k shared prefix fills one block and served 1.8x its unique rate at 64 in flight.
- **Long prompts:** median time to first token 0.90 s at 32k and 2.8 s at 100k, against 1.6 and 11.9 s, likely because 30
  of its 40 layers are linear attention. The cache holds 4.2M tokens, so the full 1,048,576 context fits; one prompt of 1,009,144 tokens still
  found the fact hidden in it.
- **Answers:** GSM8K 97.1% +- 0.5 on the full test set at its thinking defaults, 96.5% with thinking off, against Qwen3's
  96.2%: level within error. The chart test image, strict tool schemas, parallel and chained tool calls and `json_schema` output came back right.
- **Thinking:** `reasoning_effort: low` reasons less (195 and 212 tokens against 457 and 316 at `high` on one equation, two
  runs); `xhigh` and `high` were not distinguishable on three prompts. `reasoning_effort: none` turns thinking off, and so
  do `chat_template_kwargs` with `reasoning_effort: off` or `enable_thinking: false`; `reasoning_effort: off` as a request
  field is a 400.
- **nvfp4 KV:** 1.7x the tokens of fp8 KV and 1.10x its speed, with the same GSM8K.
- **The MTP drafter:** 1.17x, and 216 against 157 tokens a second for one request.
- **The n-gram table read from disk** (`'{"disk_offload": true}'`): 19 GiB freed on the GPU for 69% more cache, at
  0.89x the speed.
- **`--language-model-only`:** frees about 1 GiB.

Formats, kernels and what each one costs in throughput and in answers are in *Choosing a model to host*,
*Quantisation is two independent decisions* and the two quality sections of
[docs/tuning.md](docs/tuning.md); *Will my model fit?* covers the size check. A model not in the table is
not a problem: set `modelId`, set `estimatedParamsBillions` if it is not roughly 30B, add the tool parser
for its family, and read the `[serve] vllm serve ...` line in the task log for anything the engine asks for.

**The weights are a choice.** For the shipped model, the config quantises the bf16 checkpoint to fp8 at load time.
Smaller weights of the same model run faster and need fewer instances; measured on this GPU with unique
1,000-token prompts, per instance at the same load:

| `modelId` | `quantization` | input tok/s per instance, 96 requests each on an 8-instance fleet | note |
|---|---|---|---|
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | `"fp8"` | 14,900 | shipped default |
| `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` | `""` | same | publisher's fp8; half the download |
| `nvidia/Qwen3-30B-A3B-NVFP4` | `""` | 19,100 (+28%) | 4-bit, built from the earlier thinking release of the model, not Instruct-2507. A calibrated 4-bit build costs 0.5 to 2 points on the standard suite and about one point of tool-calling accuracy against its own bf16 (*What quantisation costs in answers* and *What quantisation costs an agent* in docs/tuning.md) |
| any of the above + EAGLE-3 speculator in `extraArgs` | | +24% to +41% | one line; see [docs/tuning.md](docs/tuning.md) |

bf16 with no quantisation measured 55 to 63% of fp8's throughput, and fp8 costs nothing measurable in answers on any
task or agent benchmark. Details, and the caveats, in *Quantisation is two independent decisions* and *Speculative
decoding with EAGLE-3* in [docs/tuning.md](docs/tuning.md).

**Three more decisions before the first deploy**, each one key, each measured in [docs/tuning.md](docs/tuning.md):

| If | Set | Because |
|---|---|---|
| anything but a plain chat client will call it (an agent framework, a coding agent, your own tool-calling harness) | `toolCallParser` to the model family's parser (`hermes` for Qwen3, `qwen3_coder`, `openai` for gpt-oss, `gemma4` for Gemma 4, `llama3_json`, `mistral`) | without it a request with `tools` gets the tool call back as text and the agent stalls silently (*Tool calling*) |
| the model thinks (Qwen3 thinking builds, gpt-oss) | thinking off through `extraArgs: --default-chat-template-kwargs '{"enable_thinking": false}'`, or `reasoningParser` when you want the chain of thought separated from the answer | the chain of thought is the capacity setting: 1.7 to 3.5 times the tokens per answer, and it eats every answer cap (*Reasoning models*) |
| traffic is multi-turn conversations and each client keeps its own cookies | `stickySessions: true` | the prefix cache is per engine; round robin hit it 21% of the time on eight engines, stickiness 75% (*Prefix caching is a routing decision*). Leave it off behind a gateway: the cookie pins a client's cookie jar, and a gateway is one client, so it would pin all traffic to one engine unless it replays the cookie per end-user session |

`AGENTS.md` turns these into the questions to ask before deploying for someone else.

The shipped fleet defaults are sized for a production workload; `config.yaml` shows the arithmetic:

```yaml
instanceCount: 16          # 128 vCPU: request the quota first, or lower it in config.local.yaml
maxInstanceCount: 24       # autoscaling ceiling; equal to instanceCount = fixed fleet
useSpot: false             # on-demand: the safer default. Spot is often the only way to GET these GPUs
quantization: "fp8"
```

`useSpot: false` is the safer default, but **spot is frequently the only pool with capacity** for this
GPU class, with its own, smaller quota. If on-demand cannot find instances, set `useSpot: true`. See
[Spot and instance protection](#spot-and-instance-protection).

One engine per GPU is **derived, not configured**: `replicas: 0` means "GPUs ÷ tensorParallel", so a
`g7e.48xlarge` gets eight engines. Any single g7e size works: ECS places one-GPU tasks until the
instance's GPUs are used, and the weights are downloaded once per instance for all of its engines. This
is measured on the 2-GPU size and follows the same path up to 8. One size per stack: mixing sizes in one
fleet is not supported, because a capacity provider's Auto Scaling group cannot weight instances by GPU
count. For a model that fits one GPU, several small instances are cheaper per GPU than one large one and
lose one engine, not eight, to a spot reclaim (*Choosing an instance type* in
[docs/tuning.md](docs/tuning.md)). For a model that needs several GPUs, set `tensorParallel` to the
smallest degree that fits and let `replicas: 0` fill the rest: two TP=4 engines measured 22.5 req/s on
eight H100s where one TP=8 engine measured 13.4 (*Topology* in [docs/tuning.md](docs/tuning.md)).

**Sizing and scaling, in short.** One g7e.2xlarge engine sustains about 16,000 input tokens/s at fp8 for the
shipped model (a dense 27B in fp8 measured about a third of it; measure yours with `scripts/benchmark.py`);
divide by your average input tokens per request for its requests/s. Size `instanceCount` for steady
state from that, and derive the autoscaling threshold rather than keeping the shipped one:

```
scalingRequestsPerTarget  =  (16,000 ÷ average input tokens per request)  × 60  × 0.85
```

Autoscaling is burst insurance, not a saving: about 11 minutes to usable capacity, and a slow shrink.
The measurements and the procedure to confirm the threshold on your own traffic are in
[docs/tuning.md](docs/tuning.md): *Sizing a fleet, and when to autoscale*, *scalingRequestsPerTarget:
derive it, do not inherit it*, and *What autoscaling actually does, measured*. To see the request shapes
you are actually serving, the dashboard's engine rows show average tokens in and out per request
(*Engine metrics* in the same doc).

### Values you would rather not commit

`config.local.yaml` is **gitignored** and deep-merged over `config.yaml`, so it only needs the keys you
change:

```yaml
# config.local.yaml
region: eu-west-1
instanceCount: 2
maxInstanceCount: 2
```

The API key lands here too, generated on first deploy (see [Notes](#notes-and-limitations)).
`SERVING_IMAGE` and `API_KEY` are the two environment variables that override both files, for a build-and-deploy
pipeline; an **empty** variable counts as unset. `region` is **not** settable this way: `$AWS_REGION` is
often set to something unrelated.

### Two deployments in one region

`stackName` (default `GpuLlmServing`) names the stack, and every account-wide name (the VPC origin, the
dashboard, the alarms, the metric namespace) is built from it. A second deployment in the same region
needs only its own `config.local.yaml` with a different name, for example in a second clone:

```yaml
# config.local.yaml
stackName: GpuLlmServingB200
```

`scripts/build_image.py` and `scripts/endpoint_info.py` read it from the same files. Changing it on a
running deployment does not rename the stack; it creates a second one beside it.

### Access

The endpoint is `https://<id>.cloudfront.net`, printed by `python3 scripts/endpoint_info.py` and in the
`Endpoint` stack output. CloudFront reaches the load balancer through a **VPC origin**, a network
interface in the private subnets. The load balancer is internal and admits only CloudFront's addresses,
so the hop carrying your API key never crosses the public internet. Plain `http://` gets a 403 from
CloudFront, not a redirect (a redirect would turn POST into GET).

CloudFront is a pass-through, not a cache: nothing cached, every header forwarded, compression off,
**streaming works**. One limit:

**A non-streamed answer must finish within 120 seconds.** The read timeout resets on every byte, so a
streamed response can run as long as it likes; a non-streamed one gets a 504 after 120 s while the
engine finishes anyway. 120 s is the most the default quota allows. At ~30 tokens/s per request on a
busy engine, that is roughly 3,000 tokens. Agent frameworks send long steps, tens of thousands of prompt tokens
on a busy engine, and hit this limit as `504`s that no retry fixes. For anything long, stream:

```bash
curl -sN -X POST "$ENDPOINT/v1/responses" -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' \
  -d '{"model": "'$MODEL'", "input": "Write a long story.", "max_output_tokens": 4000, "stream": true}'
```

**Why there is no secret "origin header".** That header defends a *public* origin. This one is internal,
reachable only through the VPC origin, and the load balancer already validates a header on every
request: your API key. If you make the load balancer internet-facing, add the header the same day.

**TLS.** The default `*.cloudfront.net` certificate accepts TLS 1.0 and 1.1 as well as 1.2, and that
cannot be raised without a custom domain and certificate. If your compliance bar requires TLS 1.2 only,
that is the one reason to add a domain: `domain_names`, `certificate` and `minimum_protocol_version` on
the distribution.

**Anyone with the key can call it, from anywhere.** To restrict by network, attach an AWS WAF web ACL
with an IP set to the distribution (`web_acl_id` on the `Distribution` in `infra/serving_stack.py`).
Not included: it is a cost and a policy decision.

**What it costs**: roughly $0.01 per 10,000 requests plus $0.085/GB out. At 100 requests/second
sustained, about $280/month, under 1% of the shipped fleet. VPC origins are free.

### Before you change the tuning block

Leave it alone unless you have a reason; [docs/tuning.md](docs/tuning.md) has a section per setting.
Two decisions to make *before* deploying:

**Quantise the weights.** The largest effect available, most of all when prompts do *not* share a
prefix. At each precision's latency-passing knee, bf16 sustained **7,903 input tok/s per GPU against
15,941 for FP8**: roughly **twice the fleet** for the same work, from lower throughput at matched load
and a lower usable load (64 concurrent per GPU against 128). Use a publisher's official FP8 build as
`modelId` if one exists. If not, `quantization: "fp8"` measured level with an official build.

**If you leave the weights unquantised, set `kvCacheDtype: auto`.** fp8 cache with bf16 weights runs out
of VRAM under load, and the lower utilisation that survives it is slower than not doing it at all.
`cdk synth` warns when the weights fill more than half the card.

Instance choice, topology, operating concurrency, and what *not* to bother with:
[docs/tuning.md](docs/tuning.md).

### Spot and instance protection

Spot instances are reclaimed with two minutes' notice; normally the ASG launches a replacement. You can
protect a hard-won instance by suspending the ASG processes that can take it away:

```bash
REGION=eu-west-2        # the region in your config
ASG=$(aws cloudformation describe-stacks --stack-name GpuLlmServing --region "$REGION" \
  --query 'Stacks[0].Outputs[?OutputKey==`AsgName`].OutputValue' --output text)

aws autoscaling suspend-processes --auto-scaling-group-name "$ASG" --region "$REGION" \
  --scaling-processes ReplaceUnhealthy Terminate AZRebalance
```

**Understand what this trades.** It also stops the ASG replacing that instance when spot reclaims it.
The phantom lingers as `InService`/`Healthy` while `describe-instances` returns
`InvalidInstanceID.NotFound`, counts toward desired capacity, and the service stays down until you
`resume-processes`. Suspend only for an experiment you are watching; never for anything unattended.

---

## Deploy

### 1. Build and push the serving image

```bash
python3 scripts/build_image.py --write-config
```

The region comes from `config.yaml`, so it cannot drift from the deployment.

**The build runs in CodeBuild, not on your machine.** The base image is ~9 GB. Roughly 10–15 minutes;
each phase is printed. It creates what it needs, only if missing, so re-running is safe:

| Created | Purpose |
|---|---|
| ECR repository `gpu-llm-serving` | holds the image; untagged images expire after 7 days |
| S3 bucket `gpu-llm-serving-build-<account>-<region>` | the build context; private and encrypted |
| IAM role `GpuLlmServingCodeBuildRole` | lets CodeBuild read the context and push to ECR |
| CodeBuild project `gpu-llm-serving-build` | the build itself |

`--write-config` writes the URI into **`config.local.yaml`** (gitignored), because the URI contains your
account id. Without the flag it prints the line to paste.

A failed build prints the failing phase and the log location. To check later:
`python3 scripts/build_image.py --status <build-id>`.

### 2. Gated model? Add your Hugging Face token (optional)

Public models need nothing here. For a gated one (Llama, Gemma 3, anything you had to click "agree" for;
Gemma 4 is Apache-2.0 and not gated),
put your Hugging Face token in Secrets Manager once and name the secret in your config. The engine reads
it as `HF_TOKEN`; the token never enters the template, the outputs or the logs.

```bash
aws secretsmanager create-secret --region <region> --name gpu-llm-serving/hf-token --secret-string "$HF_TOKEN"
```
```yaml
# config.local.yaml
hfTokenSecretName: gpu-llm-serving/hf-token
```

Without it, a gated `modelId` fails while pulling weights with a **401** in the task's log. A **403**
"not in the authorized list" means the token works but its account has not accepted that model's licence
on Hugging Face; accept it there and redeploy.

Weights are pulled from Hugging Face by the first task on each instance into a shared cache on the
instance's local NVMe drives, so restarts and further tasks on that instance download nothing. The
entrypoint fetches them before the engine starts, in parallel byte ranges with a hash check per file
(docs/tuning.md, "The weights download first, in parallel"). Every
supported type has those drives, from 1.9 TB on a `g7e.2xlarge` to 30 TB on a `p5.48xlarge`; they are
wiped when the instance goes, like the cache itself.

### 3. Deploy

```bash
cd infra
cdk bootstrap        # first time in this account+region only
cdk deploy
cd ..                # the commands in steps 4 and 5 run from the repo root
```

One value is **looked up at synth time**: the id of CloudFront's managed prefix list, which differs per
region and is what the load balancer's security group admits. So `cdk deploy` needs credentials and a
resolvable account id (`CDK_DEFAULT_ACCOUNT`, set by the CLI from your profile). The result is cached in
`infra/cdk.context.json`, gitignored because it holds your account id.

Roughly 15 minutes for the infrastructure, then several more while the container pulls the image and
loads the model.

**Check the instance launched, a few minutes in.** This is the step that fails, and it fails quietly:
the ASG reports the reason within seconds, but CloudFormation keeps waiting on the ECS service for up to
three hours before it gives up.

```bash
REGION=eu-west-2        # the region in your config
ASG=$(aws autoscaling describe-auto-scaling-groups --region "$REGION" \
  --query 'AutoScalingGroups[?starts_with(AutoScalingGroupName,`GpuLlmServing`)].AutoScalingGroupName|[0]' --output text)
aws autoscaling describe-scaling-activities --region "$REGION" --auto-scaling-group-name "$ASG" \
  --max-items 3 --query 'Activities[].[StatusCode,StatusMessage]' --output text
```

`Successful` means an instance is up and the model is loading. `We currently do not have sufficient
g7e.2xlarge capacity` means on-demand has none right now, and it will not get any soon: run
`cdk destroy`, set `useSpot: true`, and deploy again. A quota error means the quota check above was
skipped. More cases: [docs/troubleshooting.md](docs/troubleshooting.md), *the ASG never launches an
instance*.

Once an instance is up, watch the model load:

```bash
CLUSTER=$(aws cloudformation describe-stacks --stack-name GpuLlmServing --region "$REGION" \
  --query 'Stacks[0].Outputs[?OutputKey==`ClusterName`].OutputValue' --output text)
SERVICE=$(aws ecs list-services --cluster "$CLUSTER" --region "$REGION" \
  --query 'serviceArns[0]' --output text | awk -F/ '{print $NF}')
aws ecs describe-services --cluster "$CLUSTER" --services "$SERVICE" --region "$REGION" \
  --query 'services[0].{running:runningCount,desired:desiredCount,pending:pendingCount}'
```

### Changing the model, tuning or image later

Edit the config and `cdk deploy` again. Changes that touch only the fleet size, alarms or dashboard do
not restart engines. A change to the task definition (model, tuning, image, extraArgs) restarts every
engine, and how that plays out depends on whether the fleet has a spare GPU:

| Fleet | What ECS does | Measured |
|---|---|---|
| Fixed (`maxInstanceCount` equal to `instanceCount`) | No GPU is free, so it stops engines to make room: one first, the rest once that one is healthy. | 6 engines, same image: 5 healthy for 5 min, then 1 for 6 min, no full outage. 6 engines, new model: 0 healthy for 2 min, 503 for 5, back to full in 10. |
| Headroom (`maxInstanceCount` above `instanceCount`, as shipped, and quota for one more instance) | The capacity provider adds an instance, new engines start there before old ones stop, one at a time. | Reported by a tester: ~24 min, no outage. Not measured here. |

Pick by what you can afford: a fixed fleet redeploys in about a reload time but drops the endpoint for
part of it; headroom keeps the endpoint up and costs an extra instance until the ~15-minute managed
scale-in returns it. The deployment settings behind this are `min_healthy_percent=0` and the circuit
breaker being off, both in `infra/serving_stack.py` with the reasons. A `minHealthyPercent` of 100 on a
fixed fleet would never finish: no new engine can be placed until an old one stops.

### 4. Call it

```bash
python3 scripts/endpoint_info.py
```

Prints the endpoint, key, model name, dashboard URL, a `curl` and Python snippet, and the smoke-test and benchmark commands with your values filled in. Everything it shows
is a stack output:

| Output | What it is |
|---|---|
| `Endpoint` | base URL: `https://<id>.cloudfront.net` |
| `ResponsesApi` | full URL of `/v1/responses`, the primary interface |
| `ChatCompletionsApi` | full URL of `/v1/chat/completions` |
| `DistributionId` | the CloudFront distribution, for `aws cloudfront` commands |
| `PurchaseModel` | `spot` or `on-demand`, as deployed |
| `ApiKeyValue` | the key to send as `Authorization: Bearer <key>` |
| `ModelName` | the model id to put in requests |
| `DashboardUrl`, `DashboardName` | the CloudWatch dashboard |
| `ClusterName`, `AsgName`, `LogGroup` | for the operational commands below |
| `ResolvedTensorParallel`, `ContainerMemoryMib` | what the derivation chose |

### 5. Test it

Step 4 prints this command with your values substituted. In full:

```bash
python3 scripts/test_endpoint.py "<Endpoint output>" --key "<ApiKeyValue output>"
```

Checks health, both API shapes, streaming, and 64 concurrent requests. If anything fails, see
[docs/troubleshooting.md](docs/troubleshooting.md).

That is a smoke test. To find what the fleet holds up to, sweep concurrency:

```bash
python3 scripts/benchmark.py "<Endpoint output>" --key "<ApiKeyValue output>" \
  --concurrency 64,128,256,512 --input-tokens 1000 --output-tokens 190 --seconds 90
```

One row per level: requests/sec, tokens/sec, p50/p95/p99, and the decode speed one request saw. Size on
the aggregate columns at the highest level whose p95 is inside your budget. Use your own prompt shape;
whether prompts share a prefix changes the answer by about 2×, and set `maxInstanceCount` equal to
`instanceCount` first so autoscaling does not move under the measurement. How to read the results:
*Choosing an operating concurrency* in [docs/tuning.md](docs/tuning.md).

---

## Calling the endpoint

Authentication is `Authorization: Bearer <key>`, the header every OpenAI-compatible client and gateway
sends. Requests without a valid key get a `403` from the load balancer and never reach the model. The
model name is the `modelId` you configured (`ModelName` output); `/v1/models` returns it. Read
[what this key is and is not](#notes-and-limitations) before putting anything sensitive behind it.

```bash
ENDPOINT=...; API_KEY=...; MODEL=...      # the three outputs, or copy from scripts/endpoint_info.py
```

### Responses API: the primary interface

```bash
curl -X POST "$ENDPOINT/v1/responses" \
  -H "Authorization: Bearer $API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model": "'$MODEL'", "input": "Explain load balancing in two sentences."}'
```

### Chat Completions: the compatibility option

For clients already written against Chat Completions. New code should use the Responses API.

```bash
curl -X POST "$ENDPOINT/v1/chat/completions" \
  -H "Authorization: Bearer $API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model": "'$MODEL'", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 128}'
```

### With the OpenAI SDK

Not a dependency of this project; `pip install openai`. No custom headers: the key is the API key.

```python
from openai import OpenAI

client = OpenAI(base_url=f"{ENDPOINT}/v1", api_key=API_KEY)

print(client.responses.create(model=MODEL, input="Hello").output_text)              # prefer this
print(client.chat.completions.create(                                             # existing clients
    model=MODEL, messages=[{"role": "user", "content": "Hello"}]).choices[0].message.content)
```

### Behind an AI gateway

Register it as an OpenAI-compatible provider:

| setting | value |
|---|---|
| base URL | `<Endpoint>/v1` |
| API key | `ApiKeyValue`, sent as `Authorization: Bearer` |
| model | `ModelName` |
| timeout | streamed requests have no limit; non-streamed must finish within 120 s, see [Access](#access) |

Nothing else is needed. The gateway's own auth, rate limits and logging sit in front; this endpoint sees
one shared key from the gateway. Leave `stickySessions` off behind a gateway: with one client and one
cookie jar it would pin every request to a single engine.

### Available endpoints

| Endpoint | Purpose |
|---|---|
| `POST /v1/responses` | **Responses API, the primary interface** |
| `GET /v1/responses/{id}` | retrieve a response |
| `POST /v1/responses/{id}/cancel` | cancel |
| `POST /v1/chat/completions` | Chat Completions, for existing clients |
| `POST /v1/completions` | legacy text completion |
| `GET /v1/models` | list served models |
| `GET /health` | health check (used by the load balancer) |
| `GET /metrics` | Prometheus metrics |

Streaming works on all generation endpoints via `"stream": true`. For token counts while streaming, add
`"stream_options": {"include_usage": true}`; otherwise a streaming response omits usage.

### If you need auth that holds a real secret

The key above is a gate, not a secret (see [Notes](#notes-and-limitations)). To authenticate with a
value that never enters the template, let the **engine** check it: vLLM accepts `--api-key`, injected
from Secrets Manager as an ECS task secret, the same way `HF_TOKEN` is. Clients change nothing; they
already send `Authorization: Bearer`. Trade-off: rejection moves from the load balancer to the engine,
so unauthenticated requests reach the container. `/health` stays open, since vLLM authenticates only
`/v1*`.

**API Gateway is a poor fit here:** its integration timeout caps at **30 seconds**, and long or streamed
generations routinely exceed that. Measured here, a 760-token completion took ~17 s.

---

## Operating

### Watching it run

Every deployment creates a CloudWatch dashboard and two alarms. The URL is a stack output;
`endpoint_info.py` prints it:

```bash
python3 scripts/endpoint_info.py     # Dashboard  https://<region>.console.aws.amazon.com/...
```

Widgets are titled as questions (*Is it slow?*, *Are the engines up?*, *Did AWS give us the
instances?*). Alarms:
`<stack>-engines-unhealthy` and `<stack>-load-balancer-erroring`; set `alarmTopicArn` in config.yaml to
notify an SNS topic. Set `latencyAlarmSeconds` for a third, `<stack>-too-slow`, on p95; it has no
default because "too slow" depends on the caller.

Top rows come from the load balancer and Auto Scaling group. The bottom three rows come from inside the
engines: a sidecar in every task scrapes vLLM's metrics and publishes queue depth, KV cache usage,
preemptions, time to first token, request sizes by band and the prefix cache hit rate, which say *why*
a fleet is slow and what shape of traffic it is serving. The band edges are `promptTokenBands` and
`outputTokenBands` in `config.yaml`; any of the engine's bucket edges, fewer for less noise (*Request-size
bands* in [docs/tuning.md](docs/tuning.md)). See *Watching a running fleet* and *Engine metrics* in
[docs/tuning.md](docs/tuning.md), which also covers overload (the container queues indefinitely; it
never returns "busy").

### What it costs

**While serving**, GPU instances dominate. Spot is typically 40–70% cheaper than on-demand.

**While idle**, with the GPU count at zero: load balancer (~$16–20/month), NAT gateway (~$32/month plus
data), storage for the image, and about $7/month for the ten engine metrics plus one series per band
edge plus one (custom metrics are billed per name, not per task).

**Autoscaling does not reliably reduce this**: a fleet that grew during a spike shrinks over 45–60
minutes (see [Notes](#notes-and-limitations)). To stop paying, scale to zero.

### Scale to zero without tearing down

Removes all GPU cost while keeping the stack, endpoint and configuration:

```yaml
# config.local.yaml
instanceCount: 0
maxInstanceCount: 0
```

Deploy. The empty fleet is then what the template says, so it survives later deploys. Instances are gone
about **5 minutes** after the deploy finishes (the termination hook drains each one first). Both values
must be zero; zeroing only one is rejected at synth, because autoscaling would otherwise hold the floor.

To come back, restore the counts and deploy again; allow several minutes for the model to load.

Do not scale to zero with the CLI instead. Anything set that way is drift: the next `cdk deploy`, even a
doc-only one, restores the template's counts and the fleet comes back. If you did, and it came back, see
*you scaled the service to zero and it came back* in [docs/troubleshooting.md](docs/troubleshooting.md).

### Full teardown

```bash
cd infra && cdk destroy
```

**Park the fleet first** (`instanceCount: 0`, `maxInstanceCount: 0`, deploy), then **wait until the
GPU instances are gone**, about five minutes (the check at the end of this section). Then destroy, about
ten minutes. Destroying while the instances were still draining left the ECS service in `DRAINING` for
25 minutes, paying for idle GPUs throughout.

If the destroy ends in `DELETE_FAILED` on a subnet or the VPC, something outside the stack still holds a
network interface in it. GuardDuty Runtime Monitoring is the usual cause; the four commands that clear
it are in docs/troubleshooting.md, *cdk destroy ends in DELETE_FAILED*.

`cdk destroy` does not touch what `build_image.py` created: the ECR repository `gpu-llm-serving` (image
storage, the one that costs), the build bucket `gpu-llm-serving-build-<account>-<region>`, the CodeBuild
project and the role `GpuLlmServingCodeBuildRole`. Nor the `gpu-llm-serving/hf-token` secret if you made
one. The role is shared by every region you built in; delete it last, once no CodeBuild project remains.

```bash
REGION=eu-west-2        # the region in your config
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
aws ecr delete-repository --repository-name gpu-llm-serving --force --region "$REGION"
aws s3 rb "s3://gpu-llm-serving-build-$ACCOUNT-$REGION" --force --region "$REGION"
aws codebuild delete-project --name gpu-llm-serving-build --region "$REGION"
aws logs delete-log-group --log-group-name /aws/codebuild/gpu-llm-serving-build --region "$REGION" 2>/dev/null
for pol in $(aws iam list-role-policies --role-name GpuLlmServingCodeBuildRole --query 'PolicyNames' --output text); do
  aws iam delete-role-policy --role-name GpuLlmServingCodeBuildRole --policy-name "$pol"; done
aws iam delete-role --role-name GpuLlmServingCodeBuildRole
aws secretsmanager delete-secret --secret-id gpu-llm-serving/hf-token --force-delete-without-recovery --region "$REGION" 2>/dev/null
```

**Always confirm no GPU instances survive**:

```bash
aws ec2 describe-instances --region "$REGION" \
  --filters Name=instance-state-name,Values=running,pending \
  --query 'Reservations[].Instances[?starts_with(InstanceType, `g7e`)].[InstanceId,InstanceType]'
```

---

## Measurements

Every row behind the docs is in [measurements/](measurements/README.md). The shipped default, deployed
into an empty region and loaded with 1,000-token **unique** prompts and 190 output tokens over
`/v1/responses`:

| Instances | Concurrency | Input tok/s | Requests/sec | p95 | Errors |
|---|---|---|---|---|---|
| 1 | 128 | 16,075 | 17.2 | 7.42 s | not recorded |
| 6 | 768 | 95,645 | 102.1 | 8.38 s | 0.01% |
| 8 | 1024 | 132,772 | 141.8 | 7.60 s | 0.00% |
| 8, via CloudFront | 768 | 114,956 | 122.8 | 6.50 s | 0.01% |
| 8, direct to ALB | 768 | 113,926 | 121.7 | 6.67 s | 0.04% |
| 8 | 1920 | 178,681 | 190.8 | 11.96 s | 0.01% |

**CloudFront adds nothing measurable**; the two 768-concurrency rows are the same fleet on the same day.
Its one limit: a 40,000-token answer requested *without* streaming got CloudFront's 504 at 120 s; *with*
streaming it completed all 40,000 tokens in 252 s.

**At 1,920 concurrent, throughput stopped at the batch ceiling, not memory**: 244 of 256 batch slots in
use, KV cache at 20%, zero preemptions. See *Engine metrics* in [docs/tuning.md](docs/tuning.md).

**Fleet capacity is linear in instance count** for unique prompts. 6 instances delivered 99.2% of 6 ×
one; 8 delivered 103% of 8 ×. Measure one instance, divide your demand by it, round up. Multi-turn
traffic is the exception: its prefix-cache hits fall as the fleet grows unless sessions stick to an
engine (*Prefix caching is a routing decision* in [docs/tuning.md](docs/tuning.md)), and they fall to
zero when the conversations in flight outgrow the cache. A host-memory tier keeps evicted blocks only if it
is larger than the working set that returns: a 32 GiB tier behind a 58 GiB cache at 1.4x served no hits
(*Offloading the cache to host memory* in [docs/tuning.md](docs/tuning.md)).

**Autoscaling recovered the latency budget.** A 15-minute run at 768 concurrent scaled 6 → 8 mid-run
and averaged 111.7 rps at p95 7.11 s with 2 failures in 100,520 requests. A fixed 6 instances sat at p95
8.38 s.

Two caveats: **p99 leaves the budget long before p95** (13.10 s at 1024 concurrent while p95 read
7.60 s), and these are **unique-prompt** figures; with prefix cache hits the same hardware goes roughly
2× further.

**Two options measured after the table above, both large.** On the same fleet shape (eight
`g7e.2xlarge`, unique 1,000-token prompts, 768 concurrent): an EAGLE-3 speculator, one line in
`extraArgs`, raised throughput 24% and cut p95 from 6.33 s to 5.62 s; the NVFP4 checkpoint of the same
model raised it 28% and cut p95 to 5.06 s. Neither is the default: the speculator is tied to the model,
and a 4-bit build is a measured trade, not a free upgrade: calibrated NVFP4 costs 0.5 to 2 points on the standard
suite and about one point of tool-calling accuracy, and one uncalibrated community build passed the chat
benchmarks and failed at tool use. *Speculative decoding*, *NVFP4* and the two quality sections in
[docs/tuning.md](docs/tuning.md).

**Measured since, on other hardware and models** (all in [docs/tuning.md](docs/tuning.md) and
[measurements/](measurements/README.md)): tensor, expert and data parallelism up to eight GPUs on H100s
with a 235B model; ten other checkpoints from 8B to 235B in four families, including a hybrid
linear-attention mixture of experts on one 96 GB card; output quality of bf16, fp8, NVFP4, GPTQ and AWQ
weights and of the fp8 KV cache on the standard benchmark set (MMLU, ARC, HellaSwag, Winogrande,
TruthfulQA, GSM8K, IFEval, WikiText perplexity) across four model families; multi-turn traffic against
round-robin and sticky routing; prompts to 64,000 tokens, unique and cached, on both GPUs; structured
output; reasoning effort; KV cache offload to host memory against the GPU cache it extends;
repeatability across days and regions; agentic quality of every precision on
BFCL, τ-bench, SWE-bench Verified and structured extraction, with the tool parser in the loop and a
repeated baseline for the noise floor; a fourth family (Gemma 4: a 26B mixture-of-experts, a dense 31B and
an encoder-free 12B) in bf16, fp8, NVFP4 and the publisher's quantisation-aware int4, with its thinking
mode, its multi-token-prediction drafter, the same engine on two releases, and on eight H100s its KV
precision by attention kernel and TP=1, 2 and 4 over NVLink. On vLLM 0.30.0, through Capacity Blocks on eight B200s and eight H100s: nine models
from about 180B to 1.6T parameters at TP=2 to TP=8 with and without expert and data parallelism, MLA's
KV cache under tensor and data parallelism, speculation by GPU, NVFP4 format against layout on B200, and
image inputs. **Not measured:** autoscaling timings on fleets other than 6 → 8;
eight engines on one g7e host and a single-GPU H100 instance (no capacity found for either); code quality of a base model over an API (the
agentic runs score instruct models through an agent, which is the shape that works).

---

## Layout

```
config.yaml               the only file you need to edit
config.local.yaml         optional, gitignored: overrides merged over config.yaml
AGENTS.md                 instructions for coding agents; CLAUDE.md points here
infra/
  app.py                  CDK entry point; validates config before synthesising
  cdk.json                CDK app command and feature flags
  hardware.py             instance catalog and all derived values (pure, tested)
  serving_stack.py        VPC, ECS, GPU capacity provider, ALB, CloudFront, service, dashboard
container/
  Dockerfile              vLLM base image plus the entrypoint
  serve                   entrypoint: translate config to engine flags
scripts/
  build_image.py          build and push to ECR, via CodeBuild
  endpoint_info.py        print the endpoint, key and a ready-to-paste request
  test_endpoint.py        smoke-test a deployed endpoint
  benchmark.py            concurrency sweep: req/s, tok/s, p50/p95/p99 per level; --stream for time to
                          first token and goodput, --turns for multi-turn conversations, --schema for
                          structured output, --reasoning-effort for reasoning models, --rate for
                          requests arriving at a rate instead of a fixed number in flight
  quality.py              score the served model on the standard suite through the endpoint (lm-eval)
  extraction.py           entity extraction into a JSON object, asked three ways (schema, json_object, free)
  size_fleet.py           one engine's measured capacity -> instances and price per million tokens
LICENSE                   MIT-0
docs/
  tuning.md               choosing an instance type and tuning the engine
  troubleshooting.md      symptom → cause → fix
measurements/
  benchmarks.csv          every benchmark row behind the docs, with its conditions
  quality.csv             every quality score, with its settings
  agentic.csv             every agentic benchmark score (BFCL, tau-bench, SWE-bench, extraction), with its settings
tests/
  test_hardware.py        instance catalog, derived values, config validation
  test_template.py        properties of the synthesised template a deployment depends on
  test_app.py             config loading, validation, the API key file
  test_scripts.py         the scripts import and their --help runs; region and image follow $CONFIG
```

Run the tests with `python3 -m pytest tests/ -q`. They need no AWS credentials and cover failures that
would otherwise take a 20-minute deployment to surface.

---

## Notes and limitations

- **The endpoint is public HTTPS, gated by the API key alone.** CloudFront fronts an internal load
  balancer, so there is no plaintext hop. Anyone with the key can call it from anywhere; see
  [Access](#access) for WAF restriction and the 120 s non-streamed limit.
- **The API key is a gate, not an authorization layer, and it is not confidential.** An ALB listener
  rule cannot resolve a Secrets Manager reference, so it holds a literal value. Anyone who can read the
  stack sees the key in the CloudFormation template and the stack outputs (`ApiKeyValue`). One shared secret, no
  per-caller identity, rotation or revocation. Keeps unauthenticated traffic off the model; not
  sufficient for sensitive data. See [that section](#if-you-need-auth-that-holds-a-real-secret).
- **The key is generated once and persisted to `config.local.yaml`** on first deploy, so redeploys
  reuse it. Set `apiKey` there to control it. It is generated during the first synth and persisted, so
  the synth that runs on every later deploy reuses it rather than rotating it.
- **Autoscaling is ON in the shipped config** (`instanceCount: 16`, `maxInstanceCount: 24`) and is
  **slower than you expect** (measured on a 6 → 8 fleet). Set `maxInstanceCount` equal to `instanceCount` for a
  fixed-size fleet. Scale-out took **~11 minutes** to usable capacity (metric lag, a 3-datapoint alarm,
  then weight loading); scale-in runs **one step at a time**, so 8 → 6 took 45–60 minutes. The instance
  **outlives its task by ~15 minutes**, because the capacity provider evaluates scale-in separately.
  Size `instanceCount` for steady state; scale-out is insurance, not savings. See *Sizing a fleet* in
  [docs/tuning.md](docs/tuning.md).
- **Spot instances can be reclaimed** with two minutes' notice. Fine for evaluation, not for production
  without extra handling. See [Spot and instance protection](#spot-and-instance-protection).
- **The engine version is pinned** in `container/Dockerfile`. Flag names and API surface change between
  releases; upgrade on purpose and re-run `scripts/test_endpoint.py`.
- **Gated models need `hfTokenSecretName`.** Without it the task fails with a 401 while pulling; with a
  token whose account has not accepted the licence, a 403.
- **g7e, plus p5 and p6-b200 for large models and comparison runs.** The instance catalog in
  `infra/hardware.py` knows the six g7e sizes, two p5 sizes and `p6-b200.48xlarge`, and rejects anything
  else at synth. Another GPU family means adding its entries there; nothing else assumes g7e. Every number
  in the docs is g7e unless it says H100 or B200.
