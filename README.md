# useful-scripts

日常研发中积累的实用脚本，以及技术分享、个人作品集等静态页面。

## 目录结构

```
scripts/    实用脚本，按用途分子目录（gpu / shell / storage / training / sglang）
shares/     技术分享，每个分享一个子目录，目录内自带 index.html 和配图
resume/     个人作品集站点，按方向分子目录（目前有 data/，后续加 eval/、train/ 等）
docs/       零散文档
```

静态页面（`shares/*`、`resume/`）都不依赖外部资源，进入对应目录后用 `python3 -m http.server <端口>` 即可本地预览。

## 脚本索引

### GPU

| 脚本 | 说明 |
|------|------|
| [`scripts/gpu/gpu_stress_test.py`](scripts/gpu/gpu_stress_test.py) | torch + DDP 多卡压测，三种模式：`compute`（纯矩阵乘打满算力）、`mixed`（前向+反向+优化器，模拟训练）、`memory`（占满显存）。死循环运行，Ctrl+C 停止。 |
| [`scripts/gpu/gpu_burn.py`](scripts/gpu/gpu_burn.py) | GPU 打满工具。支持按卡号选择、控制目标利用率（占空比）、按比例占用显存、限时运行。 |

### Shell 环境

| 脚本 | 说明 |
|------|------|
| [`scripts/shell/setup_env_final.sh`](scripts/shell/setup_env_final.sh) | 一键配置 zsh + oh-my-zsh。核心是把通用配置抽到 `~/.shell_common`，实现 bashrc / zshrc 安全隔离：在 zsh 里误 `source ~/.bashrc` 不会污染 prompt，同时保留原 bashrc 里的 PATH（如 `ducc`）。附带 `pcp` 并行复制函数。 |
| [`scripts/shell/install_cli_tools.sh`](scripts/shell/install_cli_tools.sh) | 在 Ubuntu / Debian 上一键安装 zsh（+ oh-my-zsh 及 `zsh-autosuggestions` / `zsh-syntax-highlighting` 插件）、codex、claude code、gemini。没有 Node.js ≥ 20 时自动下载官方包；命令软链到 `/usr/local/bin`，不用改 PATH；已有的 `~/.zshrc` 只在 `plugins=(...)` 里补插件名并自动备份。幂等，可只装指定工具：`bash scripts/shell/install_cli_tools.sh zsh claude`。 |
| [`scripts/shell/setup_agy_oneapi.sh`](scripts/shell/setup_agy_oneapi.sh) | 安装 Antigravity CLI（`agy`）并接入 OneAPI 网关。走 agy 的 Enterprise Gateway 模式（key 以 Bearer 方式发送，OneAPI 只认这种），默认用 OpenAI 协议，模型列表不指定时从网关 `/v1/models` 自动获取。网关地址和 key 写进权限 600 的 `~/.config/antigravity/gateway.env`，由 `~/.zshrc` / `~/.bashrc` 加载；最后实际发一次请求验证。幂等。 |
| [`scripts/shell/update_cli_tools.sh`](scripts/shell/update_cli_tools.sh) | 把 `agy`、codex、claude code 更新到最新版本。按每个工具实际的安装方式更新：agy 用自带的 `agy update`；codex / claude 是 npm 全局包时用 npm，codex 是「`codex-<版本>/` 目录 + 软链」的独立二进制时下载对应平台包、切换软链并保留旧目录以便回滚。没装的工具直接跳过，不会顺手安装。已是最新时什么都不改，可只更新指定工具：`bash scripts/shell/update_cli_tools.sh codex`。 |

### 存储

| 脚本 | 说明 |
|------|------|
| [`scripts/storage/afs_mount.sh`](scripts/storage/afs_mount.sh) | 从 irepo 下载 afs_mount 客户端并挂载 AFS，带日志与幂等检查。 |

### 训练

| 脚本 | 说明 |
|------|------|
| [`scripts/training/lite_sft_pipeline.sh`](scripts/training/lite_sft_pipeline.sh) | Lite SFT 一条龙：拉模型/数据 → 生成 env（自动算步数）→ 分发起训 → 多节点自检 → 起训 → 看状态。权重/数据落本地 NVMe，内网 HTTP 并行拉取。 |

### SGLang 推理

| 脚本 | 说明 |
|------|------|
| [`scripts/sglang/setup_k3_env.sh`](scripts/sglang/setup_k3_env.sh) | Kimi-K3（1.42 TiB / mxfp4）SGLang 原生环境构建，4 节点 × 8 卡 SM100 + CUDA 12.9，不走 Docker。幂等，可重复执行。 |
| [`scripts/sglang/launch_k3.sh`](scripts/sglang/launch_k3.sh) | Kimi-K3 多节点启动/停止。`--all` 经 ssh 扇出到所有节点并等待就绪，`--stop` 按进程组彻底清理占卡进程。 |

## 技术分享

| 分享 | 说明 |
|------|------|
| [`shares/rsi/`](shares/rsi/index.html) | 「RSI：让 Agent 自己改进自己」。梳理 SkillAdam、TextGrad、MemRL、SEAL、RISE、ACE 等 12 个方法，附各方法的配图（`img/`）和引用论文的 arXiv 编号。 |

## 作品集

| 页面 | 说明 |
|------|------|
| [`resume/`](resume/index.html) | 个人作品集站点。总览页按方向链接到各子目录，目前已有数据方向 `data/`，下设预训练数据管线（`data/pipeline/`）和 Agent 轨迹到 CoT 数据（`data/cot/`）两篇。 |
| [`resume/video_script.md`](resume/video_script.md) | 基于作品集内容的个人介绍视频脚本，含分镜和逐字口播稿。 |

## 使用说明

### 需要自行提供环境变量的脚本

为避免把凭据写进仓库，以下脚本的敏感信息改为从环境变量读取，**运行前必须先 export**：

```bash
# scripts/storage/afs_mount.sh
export IREPO_TOKEN=<irepo token>
export AFS_USERNAME=<afs 用户名>
export AFS_PASSWORD=<afs 密码>

# scripts/shell/setup_env_final.sh
export http_proxy=http://user:pass@host:port
export https_proxy=http://user:pass@host:port

# scripts/shell/setup_agy_oneapi.sh
export AGY_LLM_GATEWAY_URL=<OneAPI 网关根地址，不带 /v1>
export AGY_LLM_GATEWAY_API_KEY=<OneAPI key>
```

### 环境依赖

- GPU 脚本：`torch`（含 CUDA）
- `scripts/shell/setup_env_final.sh`：`zsh`、`git`、`curl`、`rsync`、`coreutils`（脚本会自动安装）
- `scripts/shell/setup_agy_oneapi.sh`：`curl`
- `scripts/shell/update_cli_tools.sh`：`npm`（更新 codex / claude code 时需要）
- `scripts/training/lite_sft_pipeline.sh`：`orterun`(openmpi)、`curl`、`rsync`
- `scripts/sglang/*`：`uv`、`nvcc`、`cuobjdump`，需配置免密 ssh 到 hostfile 中所有节点

## 说明

- 脚本中的内网地址、路径、主机名等均为特定环境配置，按需修改。
- 所有脚本均已在对应场景实际使用过，改动前建议先读懂注释里的「踩坑记录」。
