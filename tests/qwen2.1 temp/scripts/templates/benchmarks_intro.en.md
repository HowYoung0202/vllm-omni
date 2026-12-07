This section reports measured online-serving performance on one A3 node (16 Ascend
NPUs; the test uses a subset of free cards) for Qwen-Image-2.1 (20 steps) and Qwen-Image-2.1-Turbo (fixed 8-step
distilled schedule).

**Purpose**: quantify text-to-image and multi-image edit latency and speedups
across TP1, TP2, SP2, and SP4, verify the Turbo-versus-base gain, and show how
resolution and the condition-image count affect latency.

**Method**: prompts and condition images are fixed. Each workload sends one
warmup request (dropped; it absorbs first-use kernel compilation), then N
measured requests at concurrency 1. Client-side end-to-end latency (median as
the primary metric, plus P95/P99), QPS, and peak memory are recorded. The server
is started separately for TP1, TP2, SP2, and SP4; table values are medians for
that configuration.

**Steps**:

1. Start the server: `vllm serve <model> --omni --enforce-eager --trust-remote-code`,
   adding `--num-gpus`, `--tensor-parallel-size`, or the Ulysses flags for the
   chosen profile, and wait for the port;
2. Send requests per workload: text-to-image via `/v1/images/generations`,
   multi-image edit via `/v1/images/edits` (1–4 condition images);
3. After one warmup per workload, measure N requests and write the raw result
   records;
4. Aggregate into the latency, speedup, and detail tables; only fully successful
   (`failed=0`) records are used, and failed requests are excluded.
