# 4 × A800 后训练执行文档（WebShop 3B · Cov-OPSD）

## 一、实验动机与实验设计

### 1. 实验动机
在多轮交互 Agent 训练中，标准 `GRPO + OPSD` 的特权自教师会在动作决策分叉位（每条轨迹仅 1–5 个 token）持续施加同向的跨状态公共偏置，导致模型后期出现**动作固化**（推理文本正确、隐层表征保留环境信息，但输出动作锁死、不随环境反馈切换）。

我们提出 **Cov-OPSD（Distill the Difference）**：保持 99.7% 非决策推理 token 的原版蒸馏不变，仅在动作决策位引入温度校准（$\tau=2.5$）与跨样本组内去均值，剥离跨状态公共动作偏置，只蒸馏环境变化引起的相对决策差异，由 GRPO 真实环境奖励负责校准绝对动作偏好。

### 2. 实验设计（严格单变量 3 组对照）
- **基座模型**：`Qwen/Qwen2.5-3B-Instruct`（无额外 SFT，官方同起点）
- **任务环境**：WebShop（1000 商品标准小集，`max_steps=15`）+ 固定按类目匹配的 Skill 技能库 + 每步实时同步权重的在线自教师
- **训练与评测**：4 × A800 (80GB PCIe)，每组 **`150` 步**（每 `10` 步在固定 128 题验证集测一次真实成功率，训练结束后自动在完整 500 题 × 4 passes 测试集评测 `Pass@1 / Pass@4 / Mean Score`，第 `60 / 150` 步自动合并导出纯 HF 权重），采用 `TP=1`（4 路独立 vLLM）+ `LOGPROB_MICRO_BS=8` 优化后，单组预计约 **14–20 小时**，3 组串行总耗时约 **42–60 小时**（前期未收敛轮数多较慢、中后期轮数减少后会明显提速）
- **3 组对照（唯一变量为 0.3% 动作决策位上的 OPSD 处理）**：

| 序号 | 实验组名 | 步数 | 4×A800 预计耗时 | 动作决策位处理方式 | 对照目的 |
|---|---|---:|---:|---|---|
| 1 | **`skillsd_base`** | 150 步 | ~14–20 小时 | 原版 `GRPO + OPSD`（标量 `k3`） | 标准联合训练基线 |
| 2 | **`cov_opsd_fixed`** | 150 步 | ~14–20 小时 | 决策位 `Top-64` + $\tau=2.5$ + 组内去均值（$\alpha = 0$） | 验证彻底去除跨状态公共偏置的效果 |
| 3 | **`cov_opsd_adaptive`** | 150 步 | ~14–20 小时 | 决策位 `Top-64` + $\tau=2.5$ + 组内去均值 + RL Logit 余弦门控 $\alpha_k$ | 验证自适应保留与 RL 同向公共项的效果 |

---

## 二、执行步骤（按顺序复制运行）

> 所有环境、模型权重、WebShop 索引与训练日志全部落在 NAS（`/mnt/tank/milkyway/rsipo_exp -> /workspace`），系统盘 `/` 占用 **0 GB**。

### Step 1：拉取最新代码并进入容器（宿主机执行）
```bash
cd /mnt/tank/milkyway/rsipo_exp
git pull origin main
git log -1 --oneline   # 确认已拉取到最新 WebShop Cov-OPSD 脚本版本

# 若本机尚未构建过 rsipo-thin:py310 镜像，先执行一次：
# bash scripts/00_build_thin_image.sh

# 务必在 tmux 会话内启动，防止 SSH 断开中断训练
tmux new -s webshop_cov_opsd
bash scripts/03_enter_container.sh
```

### Step 2：安装 WebShop 依赖、OpenJDK 11、索引与 3B 模型（容器内执行，约 3–5 分钟）
```bash
# 若尚未初始化过基础 NAS venv（/workspace/data/venv），先执行一次：
# bash /workspace/scripts/02_setup_nas_venv.sh

bash /workspace/scripts/04_setup_webshop_a800.sh
```
脚本会自动完成：在 NAS 解压便携版 OpenJDK 11（自动配置 `JAVA_HOME / LD_LIBRARY_PATH / JVM_PATH`）、锁死现有核心包版本并增量安装 WebShop 依赖（跳过 `nmslib` 源码编译）、从 ModelScope 拉取 `Qwen/Qwen2.5-3B-Instruct`、构建 1000 商品 WebShop Lucene 索引并运行 `tests/test_cov_opsd.py` 自检。

### Step 3：设置 ModelScope Token 并启动 3 组对照训练（容器内执行，单组约 14–20 小时）
```bash
export MODELSCOPE_API_TOKEN="<填入_ModelScope_Token>"
bash /workspace/scripts/run_webshop_cov_opsd_a800.sh
```
脚本已内置全链路防中断保护：
- **显存防撞与防 OOM**：启动前强制检查 4 卡剩余显存均 `>= 68 GiB`；采用 4×A800 PCIe 优化配置（`TP=1` 4 路独立 vLLM、`GPU_MEM_UTIL=0.45`、`MICRO_BS=2`、`LOGPROB_MICRO_BS=8`、关闭 `skillsd_base` 冗余全词表 `float64` 诊断以开启 `inplace_backward`）；
- **内存与进程防卡死**：每次训练与评测前自动 `ray stop --force` 清理残留进程；评测阶段关闭多余 train Worker 并限制单 Worker JVM 堆上限（`-Xmx256m`）；
- **断点续跑与逐组上传**：已完成的训练/评测自动跳过，若某组中途异常断开会先自动归档残缺目录再干净重启；**每跑完一组即自动导出 HF 权重并增量上传至 ModelScope**，单组异常不会阻断剩余组。

---

## 三、产出与自动上传

每完成一组实验，脚本都会自动归档并增量上传：
1. **本地 NAS 产出路径**：
   - 全部日志与每 10 步验证集指标：`/workspace/logs/webshop_cov_opsd_3b_s0/{skillsd_base,cov_opsd_fixed,cov_opsd_adaptive}/`
   - 自动合并的纯 HF 权重：`/workspace/logs/webshop_cov_opsd_3b_s0/hf_exports/webshop_cov_opsd_3b_<arm>_step{60,150}/`
   - 压缩日志包：`/workspace/logs/webshop_cov_opsd_3b_s0/webshop_cov_opsd_3b_s0_logs_bundle.tar.gz`
2. **自动上传至私有 ModelScope 仓库**：**`zcy12333/CoDe-OPD-StageA-SearchQA-A800`**
   - 自动排除 `.pt` FSDP 优化器分片，仅上传压缩日志包与上述纯 HF 权重目录；
   - 全部使用 `webshop_cov_opsd_3b_*` 独立命名前缀，不会覆盖仓库内已有文件。
