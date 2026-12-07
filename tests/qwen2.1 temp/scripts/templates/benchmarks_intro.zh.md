本节给出在单台 A3（16 卡昇腾 NPU，测试使用其中的空闲卡）上，对 Qwen-Image-2.1（20 步）与
Qwen-Image-2.1-Turbo（固定 8 步蒸馏网格）的在线服务性能实测结果。

**测试目的**：量化文生图与多图编辑在 TP1、TP2、SP2、SP4 四种并行配置下的时延与加速比，
验证 Turbo 相对 base 的收益，以及分辨率、条件图数量对时延的影响。

**测试方法**：固定 prompt 与条件图；每个负载先发 1 次 warmup（丢弃，覆盖首次算子编译），
再发 N 次请求，并发度为 1；记录客户端端到端时延（主指标为中位数，另含 P95/P99）、QPS
与峰值显存。服务端分别以 TP1、TP2、SP2、SP4 启动，表内数值为对应配置的中位数。

**测试步骤**：

1. 启动服务：`vllm serve <model> --omni --enforce-eager --trust-remote-code`，按档位附加
   `--num-gpus`、`--tensor-parallel-size` 或 Ulysses 参数，等待端口就绪；
2. 按负载发送请求：文生图走 `/v1/images/generations`，多图编辑走 `/v1/images/edits`
   （上传 1–4 张条件图）；
3. 每个负载完成 warmup 后测量 N 次，记录写入原始结果 JSON；
4. 汇总为时延表、加速比表与明细表；仅采用 `failed=0` 的完整记录，失败请求不参与统计。
