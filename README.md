# 4 × A800 后训练执行文档（ALFWorld 3B 主对照）

本仓库针对 **4 × A800 (80GB PCIe, CUDA 13.2)** 实测环境配置，包含已打好补丁的 `RSIPO/` 代码（diff 见 `patches/rsipo_changes.patch`）与一键启动脚本，负责 **ALFWorld 3B 完整 4 组主对照实验**。

**两个省心设计：**
1. **不碰只剩 8.9 GiB 的系统盘**：不传、也不导入新 Docker 镜像，直接**复用宿主机现有的 AMP 镜像**起容器；独立的 Python 虚拟环境、代码、离线权重、缓存和训练日志全部落在 **`/mnt/tank/milkyway/rsipo_exp/`**（11 TiB NAS），系统盘几乎 0 新增占用。
2. **A800 只管训练、不管评测**：跑完脚本会自动导出纯 HF 权重和耗时统计，验证集评测全部拉回本地做。

---

## 一、开跑前准备

1. **拉取本仓库到 NAS**（宿主机执行）：
   ```bash
   git clone https://github.com/winnk123/rsipo-alfworld-a800.git /mnt/tank/milkyway/rsipo_exp
   mkdir -p /mnt/tank/milkyway/rsipo_exp/data/models
   ```
2. **放好离线 Stage-1 SFT 权重**（由于容器无法直连 HuggingFace，把提前下好的权重放到以下路径）：
   ```text
   /mnt/tank/milkyway/rsipo_exp/data/models/RSIPO-SFT-Qwen2.5-3B-Instruct-ALFWorld/   (~6.4 GB)
   ```
3. **查现有 AMP 镜像名并确认 4 卡空闲**：
   * 宿主机跑 `docker images` 找到正在跑 PyTorch 的 AMP 镜像 `REPOSITORY:TAG`；
   * 等 AMP 任务跑完腾出 4 张 A800 再启训练（启动脚本内置显存检查，任意卡剩余显存 `< 68 GB` 会自动退出，不会撞掉别人的任务）。

---

## 二、三步启动命令（直接复制执行）

### Step 1：复用现有 AMP 镜像进入容器（宿主机执行）

```bash
cd /mnt/tank/milkyway/rsipo_exp

# 替换成 docker images 里现有的 AMP 镜像名
export BASE_IMAGE="<现有AMP镜像:tag>"

# 建议先开 tmux 防 SSH 断连
tmux new -s rsipo_a800
bash scripts/03_enter_container.sh
```

> 脚本已自动配置 `--gpus all`、`--shm-size=64g`、`--ipc=host`、挂载 `/mnt/tank/milkyway/rsipo_exp -> /workspace`、关闭 HuggingFace 联网（`HF_HUB_OFFLINE=1`）、PCIe 通信参数（`NCCL_IB_DISABLE=1`），并把 `TMPDIR / PIP_CACHE_DIR / RAY_TMPDIR / TORCH_HOME` 全部重定向到 `/workspace/data/cache`。

---

### Step 2：一次性把独立 Python 环境装到 NAS（容器内执行，约 10 分钟）

```bash
bash /workspace/scripts/02_setup_nas_venv.sh
```

脚本会完成：
1. 在 `/workspace/data/venv` 创建独立虚拟环境（走容器内 PyPI，不改 AMP 原环境，不占系统盘）；
2. 安装 `torch==2.6.0+cu124`、`vllm==0.8.5`、`transformers==4.51.3`、`ray==2.46.0`、`flash-attn==2.7.3`、`alfworld==0.4.2` 与改好的 `RSIPO`；
3. 自动下载 ALFWorld 游戏文件到 `/workspace/data/alfworld`；
4. 运行 5 秒自检并打印 `df -h /` 确认系统盘无新增占用。

---

### Step 3：启动 ALFWorld 完整 4 组主对照队列（容器内执行）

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

# 2. 确认系统盘安全（应维持在 ~8-9 GiB 不下降）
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
