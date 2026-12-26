# 4 × A800 后训练执行文档（WebShop 3B Cov-OPSD · Docker 版）

## 一、实验动机与实验设计

### 1. 实验动机
在多轮交互 Agent 中，标准 `GRPO + OPSD` 的特权自教师会在动作决策分叉位（每条轨迹 1–5 个 token）持续施加同向的跨状态公共偏置，导致模型后期出现**动作固化**（推理文本正确、内部表征保留环境信息，但输出动作锁死、不随环境反馈切换）。

我们提出 **Cov-OPSD（Distill the Difference）**：保持 99.7% 非决策推理 token 的原版蒸馏不变，仅在动作决策位引入温度校准（$\tau=2.5$）与跨样本组内去均值，把“跨状态公共动作偏置”剥离出去，只蒸馏环境变化引起的相对决策差异，由 GRPO 真实环境奖励负责校准绝对动作偏好。

### 2. 实验设计（严格单变量 3 组对照）
- **基座模型**：`Qwen/Qwen2.5-3B-Instruct`（无额外 SFT，官方同起点）
- **环境与数据**：WebShop（1000 商品标准小集，`max_steps=15`）+ 固定按类目匹配的 Skill 技能库 + 每步实时同步权重的在线自教师
- **训练规模**：4 × A800 (80GB)，每组 **`60` 步**（每 `10` 步在固定 128 题验证集测一次真实成功率，第 `30 / 60` 步自动保存 checkpoint 并导出 HF 权重），3 组串行总耗时约 **2.5–3 小时**
- **3 组对照（唯一变量为动作决策位的 OPSD 损失）**：

| 序号 | 实验组名 | 动作决策位处理方式 | 对照目的 |
|---|---|---|---|
| 1 | **`skillsd_base`** | 原版 `GRPO + OPSD`（标量 `k3`） | 复现标准联合训练基线 |
| 2 | **`cov_opsd_fixed`** | 决策位 `Top-64` + $\tau=2.5$ + 组内去均值（$\alpha = 0$） | 验证彻底去除跨状态公共偏置的效果 |
| 3 | **`cov_opsd_adaptive`** | 决策位 `Top-64` + $\tau=2.5$ + 组内去均值 + RL Logit 余弦门控 $\alpha_k$ | 验证自适应保留与 RL 同向公共项的效果 |

---

## 二、执行步骤（直接按顺序复制运行）

> 复用已有 `rsipo-thin:py310` 容器与 NAS 虚拟环境，系统盘 `/` 占用 **0 GB**，不影响原有 `RSIPO/` 目录。

### Step 1：拉取代码并进入容器（宿主机执行）
```bash
cd /mnt/tank/milkyway/rsipo_exp
git pull origin main
tmux new -s webshop_cov_opsd
bash scripts/03_enter_container.sh
```

### Step 2：一次性安装 WebShop 依赖、OpenJDK 11 与索引（容器内执行，约 3–5 分钟）
```bash
bash /workspace/scripts/04_setup_webshop_a800.sh
```

### Step 3：设置 ModelScope Token 并启动 3 组对照训练（容器内执行，约 2.5–3 小时）
```bash
export MODELSCOPE_API_TOKEN="<填入_ModelScope_Token>"
bash /workspace/scripts/run_webshop_cov_opsd_a800.sh
```

### 自动归档与上传
训练结束后脚本会自动完成两件事（目标私有仓库已默认设为 **`zcy12333/CoDe-OPD-StageA-SearchQA-A800`**）：
1. 本地保存：`/workspace/logs/webshop_cov_opsd_3b_s0/`（含全部日志、每 10 步验证集指标与 `hf_exports/webshop_cov_opsd_3b_<arm>_step{30,60}/` 纯 HF 权重）；
2. 自动上传到 ModelScope **`zcy12333/CoDe-OPD-StageA-SearchQA-A800`**：上传 `webshop_cov_opsd_3b_s0_logs_bundle.tar.gz` 及全部 `webshop_cov_opsd_3b_<arm>_step{30,60}` HF 权重目录（自动跳过 `.pt` 优化器分片，且命名前缀独立，不会覆盖仓库内已有文件）。

---

## 附录：原 ALFWorld 3B 主对照执行文档

本仓库针对 **4 × A800 (80GB PCIe, CUDA 13.2)** 实测环境配置，包含独立瘦身 `Dockerfile`、已打好补丁的 `RSIPO/` 代码（diff 见 `patches/rsipo_changes.patch`）与一键启动脚本，负责 **ALFWorld 3B 完整 4 组主对照实验**。

**两个省心设计：**
1. **独立瘦身 Docker 镜像（`< 1.2 GiB`）+ NAS 虚拟环境，绝不撑爆 8.9 GiB 系统盘**：通过 `docker/Dockerfile` 基于 `docker.1panel.live/library/ubuntu:22.04` 构建仅约 **1 GiB** 的独立运行镜像 `rsipo-thin:py310`；占空间的 PyTorch / vLLM / FlashAttention 虚拟环境、离线模型权重、缓存和训练日志全部落在 **`/mnt/tank/milkyway/rsipo_exp/`**（11 TiB NAS），与宿主机现有任务彻底隔离。
2. **A800 只管训练、不管评测**：跑完脚本会自动导出纯 HF 权重和耗时统计，验证集评测全部拉回本地做。

---

## 一、开跑前准备

1. **拉取本仓库到 NAS**（宿主机执行）：
   ```bash
   git clone https://github.com/winnk123/rsipo-alfworld-a800.git /mnt/tank/milkyway/rsipo_exp
   ```
2. **关于初始权重（免手动拷贝）**：Stage-1 SFT 初始权重已镜像到公开 ModelScope 仓库 [`zcy12333/RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld`](https://modelscope.cn/models/zcy12333/RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld)，执行下面 **Step 3** 时脚本会自动拉到 `/mnt/tank/milkyway/rsipo_exp/data/models/RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld/`（如宿主机已提前拷贝到该目录，脚本会自动跳过下载）。
3. **确认 4 张 A800 空闲**：等现有任务跑完腾出卡再启训练（启动脚本内置显存检查，任意卡剩余显存 `< 68 GB` 会自动退出，不会撞掉别人的任务）。

---

## 二、四步启动命令（直接复制执行）

### Step 1：在宿主机一键构建瘦身 Docker 镜像（约 1–2 分钟，仅占 ~1 GiB 系统盘）

```bash
cd /mnt/tank/milkyway/rsipo_exp
bash scripts/00_build_thin_image.sh
```

> 默认使用已实测可用的 `docker.1panel.live/library/ubuntu:22.04` 构建 `rsipo-thin:py310`（如需切换镜像源，可在命令前加 `BASE_IMAGE=docker.m.daocloud.io/library/ubuntu:22.04`）。构建完脚本会自动打印镜像体积与 `df -h /` 确认系统盘安全。

---

### Step 2：启动并进入训练容器（宿主机执行）

```bash
cd /mnt/tank/milkyway/rsipo_exp

# 建议先开 tmux 防 SSH 断连
tmux new -s rsipo_a800
bash scripts/03_enter_container.sh
```

> 脚本默认使用刚建好的 `rsipo-thin:py310`，并自动配置好 `--gpus all`、`--shm-size=64g`、`--ipc=host`、挂载 `/mnt/tank/milkyway/rsipo_exp -> /workspace`、关闭 HuggingFace 联网（`HF_HUB_OFFLINE=1`）、PCIe 通信参数（`NCCL_IB_DISABLE=1`），以及把 `TMPDIR / PIP_CACHE_DIR / RAY_TMPDIR / TORCH_HOME` 全部重定向到 `/workspace/data/cache`。

---

### Step 3：一次性把 Python 依赖装到 NAS 虚拟环境（容器内执行，约 8–10 分钟）

```bash
bash /workspace/scripts/02_setup_nas_venv.sh
```

脚本会完成：
1. 在 `/workspace/data/venv` 创建独立虚拟环境（全部落在 NAS，不占系统盘）；
2. 安装 `torch==2.6.0`（自带 `cu124` 运行时库，直接兼容宿主机 CUDA 13.2 驱动与 A800）、`vllm==0.8.5`、`transformers==4.51.3`、`ray==2.46.0`、预编译 `flash-attn==2.7.3`（免 `nvcc` 编译）、`alfworld==0.4.2` 与改好的 `RSIPO`；
3. 自动通过 GitHub 下载 ALFWorld 游戏文件到 `/workspace/data/alfworld`，并从 ModelScope 自动拉取 `zcy12333/RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld` 到 `/workspace/data/models/`；
4. 运行自检并打印 `df -h /` 确认系统盘无新增占用。

---

### Step 4：启动 ALFWorld 完整 4 组主对照队列（容器内执行）

```bash
bash /workspace/scripts/run_queue.sh \
  alf_pure_grpo \
  alf_early_stop_60 \
  alf_seed \
  alf_rsipo
```

* 队列会按顺序自动跑完这 4 条同机器、同起点完整对照（总计约 **39–41 小时**），每条结束自动写入 `compute_budget.json` 并合并导出 `Step 30/60/90/120/150` 纯 HF 权重（每份 6.4 GB）。
* 也可单跑其中一条：
  ```bash
  bash /workspace/scripts/run_exp.sh alf_pure_grpo
  ```

---

## 三、ALFWorld 3B 实验清单与统一 Setting

### 统一基础设置（全部 4 组严格同起点、同超参）
* **初始权重 & Reference**：统一从官方 Stage-1 SFT 权重 `RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld`（初始裸考 `58.5%`）起步；
* **基础 RL 超参**：`lr = 1e-6`，`kl_loss_coef = 0.01`（`low_var_kl`），`GROUP_SIZE = 8`，`gamma = 0.95`，非法动作惩罚 `0.1`，`16 题 × 8 局 = 128 局/步`，`max_steps = 50`，`history_length = 5`，`ppo_mini_batch_size = 256`；
* **保存频率**：每 30 步保存一次（`Step 30 / 60 / 90 / 120 / 150`，`Pure GRPO` 额外多跑到 180 步对齐总时长）。

### 实验排期（共 4 条，约 39–41 小时）

| 顺序 | 实验名 | 具体改动 | 步数 | 4×A800 预计耗时 | 目的 |
| --- | --- | --- | --- | --- | --- |
| **1** | `alf_pure_grpo` | 关 OPSD（`opd_loss_coef=0`）、关轨迹分析与 teacher 前向、关 RSIPO | 180 步 | ~9–10 小时 | 同 SFT 起点纯 GRPO 基准（150 步对齐步数，180 步对齐总时长） |
| **2** | `alf_early_stop_60` | 前 60 步保留 OPSD（`pos_adv` 门控修正，只在正优势上蒸馏）；61 步起**跳过分析与 teacher 前向**切纯 GRPO | 175 步 | ~9 小时 | 验证“只把 Skill 当冷启动 + 消除失败轨迹梯度冲突”能否追平或反超全程共演化 |
| **3** | `alf_seed` | 官方原版 SEED（全程 OPSD，无 RSIPO T6） | 150 步 | ~10 小时 | 原版 SEED 同机器、同起点完整动态曲线与中间权重对照 |
| **4** | `alf_rsipo` | 官方原版 RSIPO（全程 OPSD + T6 校验 + 在线 Skill RL） | 150 步 | ~11 小时 | 原版 RSIPO 同机器、同起点完整动态曲线与中间权重对照 |

---

## 四、运行期监控与续跑

```bash
# 1. 实时看步数、胜率与策略熵
tail -f /mnt/tank/milkyway/rsipo_exp/logs/alf_pure_grpo/train.log \
  | grep --line-buffered -E "Training Progress:|episode/success_rate|actor/entropy_loss"

# 2. 确认系统盘安全（建完瘦身镜像后应稳定剩余 ~7.5 GiB 不下降）
df -h /

# 3. 看 4 张 A800 显存与利用率
nvidia-smi
```

* 中途若意外中断，在 `run_exp.sh` 前加 `RSIPO_RESUME_MODE=auto` 重跑同一条命令即可从最近 checkpoint 自动续训。

---

## 五、跑完回传文件

每条实验输出位于 `/mnt/tank/milkyway/rsipo_exp/logs/<exp_name>/`，留以下 4 样即可：

```text
/mnt/tank/milkyway/rsipo_exp/logs/<exp_name>/
├── train.log               # 完整训练日志
├── train.rc                # 退出码（0 为正常完成）
├── compute_budget.json     # 总耗时与 GPU 卡时统计
└── exports_hf/             # 自动合并好的纯 HF 权重（global_step_30/60/90/120/150，各 ~6.4 GB）
```

> 确认 `exports_hf/` 导出无误后，`run/checkpoints/` 下占空间的 FSDP 优化器分片目录可直接删除，每条实验最终仅占约 `30–35 GB`。

### 一键打包并上传到私有 ModelScope 仓库（跳过 784 GiB `.pt` 分片）

目标私有仓库：**`zcy12333/CoDe-OPD-StageA-SearchQA-A800`**（脚本：`scripts/upload_a800_modelscope.py`）。

- **自动排除**：全部 `.pt / .pth / .ckpt / .optim` 优化器与 FSDP 分片文件。
- **默认模式（`--mode recommended`，总计约 50–55 GiB）**：
  1. `logs_and_configs.tar.{zst|gz}`：全部 `train.log`、`train.rc`、`compute_budget.json`、配置与历史记录；
  2. `trajectories_jsonl.tar.{zst|gz}`：全部 `.jsonl` 轨迹（从 ~18.8 GiB 压缩至 ~3–4 GiB）；
  3. 精选关键节点 `exports_hf/` 权重：`alf_pure_grpo`（Step `60, 150, 180`）、`alf_early_stop_60`（Step `60, 150, 175`）、`alf_seed`（Step `150`）、`alf_rsipo`（Step `150`）；
  4. `MANIFEST.json` 与 `README.md`。
- **其他模式**：`--mode minimal`（仅保留 `alf_pure_grpo` 与 `alf_early_stop_60` 的 Step `60, 150` + 压缩日志轨迹，约 30 GiB）；`--mode logs_only`（纯日志、配置与压缩轨迹，不传权重，约 3–4 GiB）。

```bash
# 1. 拉取最新脚本（宿主机执行）
cd /mnt/tank/milkyway/rsipo_exp
git pull

# 2. 先跑 dry-run 核对 [KEEP] / [SKIP] 清单与总大小（不打包、不上传）
/mnt/tank/milkyway/rsipo_exp/data/venv/bin/python scripts/upload_a800_modelscope.py \
  --logs-dir /mnt/tank/milkyway/rsipo_exp/logs \
  --mode recommended \
  --dry-run

# 3. 确认无误后在 tmux 中设置 Token 并正式上传（不占系统盘 /）
tmux new -s ms_upload
export MODELSCOPE_API_TOKEN="<填入_ModelScope_Token>"

/mnt/tank/milkyway/rsipo_exp/data/venv/bin/python scripts/upload_a800_modelscope.py \
  --logs-dir /mnt/tank/milkyway/rsipo_exp/logs \
  --stage-dir /mnt/tank/milkyway/rsipo_exp/ms_upload_staging \
  --repo-id zcy12333/CoDe-OPD-StageA-SearchQA-A800 \
  --mode recommended \
  --threads 16 \
  --unset-proxy
```

* 若宿主机不用 NAS venv，也可直接用系统 `python3`（先 `pip install -U modelscope`）。
* 若某个需要保留的目录在 `--dry-run` 中被标为 `[SKIP]`，追加 `--include-ckpt-dir <相对路径>` 强制加入。
* 若上传中途断网，重跑同一命令并加上 `--skip-pack` 即可跳过重新压缩、直接续传。
* 上传完成后核对 `https://modelscope.cn/models/zcy12333/CoDe-OPD-StageA-SearchQA-A800/files`，确认完整后可删除临时打包目录 `/mnt/tank/milkyway/rsipo_exp/ms_upload_staging`。
