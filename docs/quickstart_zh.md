# 中文快速开始

LoopVLN 是视觉语言导航的双脑 harness：冻结的推理模型（System 2）运行外环、选择导航工具，紧凑的导航 VLA（System 1）在内环中以短动作块执行每个子目标，harness 监控每一步并把执行报告交回 System 2。

论文见 [arXiv:2612.08956](https://arxiv.org/abs/2612.08956)，项目主页见 <https://yangning-k.github.io/LoopVLN/>。

## 运行

1. 按 [安装说明](installation.md) 分别准备仿真和模型环境。
2. 按 [数据说明](data.md) 和 [评测说明](evaluation.md) 获取数据并准备评测集。
3. 获取 Qwen3.5-4B 基座模型和 LoopVLN 适配器（`LoopVLN-S1.tar.gz`，从 [Hugging Face](https://huggingface.co/Njoker/LoopVLN_S1) 下载，解压后为 `LoopVLN-model/` 目录），按 [推理说明](inference.md) 创建模型环境、启动 S1 服务，并确认 `/health` 返回 `ready`。
4. 选择支持多图像输入的 Chat Completions 服务作为 S2，设置 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`，把配置里的 `system2.model: YOUR_S2_MODEL_ID` 换成自己的模型名称，并按 [API 模板](inference.md#connect-the-navigation-application) 核对推理参数。
5. 运行 `configs/r2r.yaml` 或 `configs/rxr.yaml`。各评测集（完整 R2R-CE、OpenNav-100、RxR-CE English-1,000、RxR-CE 100 集子集）的命令见 [评测说明](evaluation.md)。

## 查看结果

运行目录保存在 `outputs/`。用 `python -m loopvln inspect <运行目录>` 检查和汇总，用 `python -m loopvln serve <运行目录>` 在本地查看每次决策、System 1 动作块和 harness 事件。

S2 的系统提示词在 [`loopvln/system2/prompt.txt`](../loopvln/system2/prompt.txt)，导航指令、观测图像和历史作为用户消息输入。
