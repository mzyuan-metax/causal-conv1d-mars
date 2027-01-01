# mars/ 目录说明 — causal-conv1d-mars

本目录为 causal-conv1d-mars 移植项目规范目录（总规范见本地技能 `mars-hpcc-github`，
技能不随仓推送、仅名字登记）。

## 文件索引

| 文件/目录 | 内容 |
|---|---|
| `README.md` | 本文件（目录说明 + 维护技能） |
| `QUICK_START.md` | 详细编译 / 验证 / 运行步骤（FORCE_BUILD 构建、HPCC_PATH 门槛、pytest 双口径、dweight 定界） |
| `ENV.md` | 真机环境快照（无 IP/凭据） |
| `PERF.md` | 性能台账（causal_conv1d_fn 前向时延中位 0.073 ms） |
| `PROMPT.md` | 完整移植提示词与约束 |
| `DEPS.md` | 依赖单一事实源 |
| `README.orig.md` | 上游 README 备份（原样保留） |
| `reports/` | 四态覆盖率清单（ops-coverage / api-coverage） |
| `benchmarks/` | 基准脚本与原始结果（`mars_perf.py`） |
| `samples/` | demo 案例（`causal-conv1d-fn/`：前向+反向最小用例，结果引用在案真机记录） |
| `tests/` | 功能测试套件（一键 `bash mars/tests/run_mars_tests.sh`） |
| `scripts/` | 依赖安装 + GPU 等待脚本 |

## 项目类型取舍说明

- 已知问题/取证台账现由根 `AGENTS.md` §5/§7 承载（dweight TF32 伪差定界等）；
  `docs/` 四件套（PORT-HISTORY/KNOWN-ISSUES/PORT-DIFF/UPSTREAM-TRACK）未单建，
  内容取材以 AGENTS.md 为仓内事实源（后续可按总规范拆建）。
- `models/` / `plugins/`：不适用（本仓为纯 CUDA extension 算子库，非框架/无插件面）。

## 维护技能

`mars-hpcc-github`（目录/发布规范）、`mars-hpcc-causal-conv1d`（项目专属）、
`mars-hpcc-offline-build`（离线真机构建）、`mars-hpcc-audit`（审计门禁）。
