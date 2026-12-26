# PERF — causal-conv1d-mars 性能台账（2026-12-26 优化轮 #15）

> 方法：`mars/benchmarks/mars_perf.py`（causal_conv1d_fn 前向时延中位 n=30 +
> torch F.conv1d(groups=D) fp32 参考对拍）。真机：Mars GPU0 pin，fa-venv。
> 形状 = Mamba 族典型配置：B=1, dim=2048, seqlen=4096, width=4, bf16。

## 基线（2026-12-26 实测）

| 项 | 结果 |
|---|---|
| kernel 时延中位 | **0.073 ms**（runs 0.089→0.076 收敛） |
| vs torch conv1d fp32 参考 max abs diff | **6.12e-02**（bf16 舍入类——bf16 相对 eps ~8e-3 × 量级 O(10) 自洽） |

## 解读与优化结论

1. 亚 0.1 ms 级 kernel 时延——conv1d(width=4) 为访存 bound 轻核，GPU 面非瓶颈；
   时延方差（0.089→0.076 前几跑）为冷 cache 收敛，稳态 <0.08 ms。
2. bf16 vs fp32 参考差 = 舍入类（功能判据以仓内 pytest 门禁 fp64/参考口径为准）。
3. 复现：`CUDA_VISIBLE_DEVICES=<gpu> python mars/benchmarks/mars_perf.py`。
