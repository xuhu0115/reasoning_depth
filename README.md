# Reasoning Depth Boundary

本项目研究 Transformer 模型在符号链式推理任务上的**覆盖率-深度-容量瓶颈**，并通过调用大模型 API 测试其推理深度的能力边界。

---

## 目录结构

```
reasoning_depth/
├── .env                          # API Key 配置（需自行填写）
├── code/
│   ├── generate_data.py          # 数据生成
│   ├── merge_boundary_data.py    # 合并边界测试集
│   ├── eval_depth_boundary.py    # 大模型 API 评测
│   ├── dataset.py                # PyTorch Dataset / Tokenizer
│   ├── model.py                  # Transformer 模型定义
│   └── train_single_axis.py      # 单轴瓶颈实验训练框架
├── configs/
│   └── single_axis.yaml          # 实验配置
├── data/
│   ├── chain_reasoning/          # 训练 / 测试数据集
│   └── depth_boundary/           # 推理深度边界测试集
└── reference/                    # 参考论文
```

---

## 任务说明

### 符号链式推理

每个样本由若干条**推理链**组成，链内使用以下符号：

| 符号 | 含义 |
|------|------|
| `A>B` | 变量 A 的值等于变量 B |
| `X>0` / `X>1` | 变量 X 的值为常量 0 或 1 |
| `Q?:0` | 查询答案：变量 Q 的值为 0 |

**示例**（深度 d=2）：

```
输入：KOAOM>GCRGB|GCRGB>BPKON|BPKON>0|KOAOM?:?
答案：KOAOM?:0
```

模型需要沿链追踪：`KOAOM → GCRGB → BPKON → 0`，得出 `KOAOM=0`。

每个样本包含 `n_Y=5` 条独立的链，用 `,` 分隔，模型需在**一次请求**中同时回答所有查询。

---

## 快速开始

### 1. 安装依赖

```bash
pip install torch numpy matplotlib pandas wandb openai python-dotenv
```

### 2. 配置 API Key

编辑项目根目录下的 `.env`：

```
SILICONFLOW_API_KEY=sk-你的密钥
```

在[硅基流动控制台](https://cloud.siliconflow.cn)注册并获取 API Key。

### 3. 生成数据集

```bash
cd code
python generate_data.py
```

生成两类数据：
- `data/chain_reasoning/`：深度 d∈{2,4,6,8} 的训练/测试集（10k/2k 样本）
- `data/depth_boundary/`：深度 d∈{2,3,5,10,20,39,78,156,312,625,1250,2500,5000} 的边界测试集（每深度 10 样本）

### 4. 合并边界测试集

```bash
python merge_boundary_data.py
# 输出：data/depth_boundary/all_boundary.jsonl
```

### 5. 运行大模型评测

```bash
python eval_depth_boundary.py \
    --data   ../data/depth_boundary/all_boundary.jsonl \
    --models Pro/moonshotai/Kimi-K2.6 Pro/zai-org/GLM-5.1 Pro/MiniMaxAI/MiniMax-M2.5 Qwen/Qwen3.5-397B-A17B \
    --mode   both \
    --output ../results/boundary_results.json
```

参数说明：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data` | `./data/depth_boundary/all_boundary.jsonl` | 测试数据路径 |
| `--models` | 见下方模型列表 | 硅基流动模型 ID，空格分隔 |
| `--mode` | `both` | `zero_shot` / `few_shot` / `both` |
| `--output` | `./results/boundary_results.json` | 结果保存路径 |

---

## 支持的模型

脚本内置了以下模型的上下文窗口配置，用于估算安全的输入长度上限：

| 模型 ID | 上下文窗口 |
|---------|-----------|
| `Pro/moonshotai/Kimi-K2.6` | 256k tokens |
| `Pro/zai-org/GLM-5.1` | 198k tokens |
| `Pro/MiniMaxAI/MiniMax-M2.5` | 192k tokens |
| `Qwen/Qwen3.5-397B-A17B` | 256k tokens |
| `deepseek-ai/DeepSeek-R1` | 64k tokens |
| `Qwen/Qwen3-235B-A22B` | 128k tokens |

如需添加其他模型，在 `eval_depth_boundary.py` 顶部的 `MODEL_REGISTRY` 字典中补充即可。

---

## 评测方案

### 请求粒度

每次 API 请求对应**一个样本**，该样本包含 `n_Y=5` 条推理链，模型需在单次回复中同时给出所有链的答案。

### Prompt 模式

**Zero-shot**：直接输入序列，要求模型输出答案，贴近训练数据格式，干扰最少。

**Few-shot**：附带 2 个示例，帮助模型理解符号含义，适合从未见过此格式的模型。

### 评估指标

| 指标 | 含义 | 严格程度 |
|------|------|----------|
| `exact_match_rate` | 所有链全部答对才算对 | 最严格 |
| `soft_match_rate` | ≥90% 的链答对算对 | 中等 |
| `mean_chain_acc` | 平均每条链的准确率 | 最细粒度 |

### 上下文超限的处理

脚本**不预先过滤**任何样本，所有样本都直接发送给 API，由 API 报错来判断是否超限。这样可以区分两种失败原因：

- **上下文超限**（`context_limit_hit=true`）：API 返回 `context_length_exceeded` 等错误，说明序列超出模型窗口，结果不反映真实推理能力。
- **推理失败**（`context_limit_hit=false`）：序列在窗口内，模型答错，才是真实的推理能力边界。

汇总表中 `[C]` 标记表示该深度触发了上下文超限，对应的准确率数据不可信，应忽略：

```
   depth    Kimi-K2.6/zero    GLM-5.1/zero
       2     1.00             1.00
      39     0.80             0.60
     312     0.20[C]          N/A
    1250     N/A              N/A
```

**只有 `context_limit_hit=false` 的深度，准确率才反映模型的真实推理能力。**

### 关于 max_tokens 与超时

根据硅基流动的说明：

- `max_tokens` 设置为 **8192**。推理模型（DeepSeek-R1、Kimi-K2.6 等）会先输出 CoT 思考过程再给出答案，若 `max_tokens` 过小（如 512）会导致输出被截断、答案丢失。同时遵守硅基流动建议，不设为上下文长度最大值，为输入留出足够空间。
- 客户端超时设置为 **300 秒**。非流式请求在输出内容较长时容易触发 504 超时，需要将客户端超时时间设大。如遇到频繁超时，可在 `eval_depth_boundary.py` 顶部调大 `CLIENT_TIMEOUT`。

---

## 训练自己的模型（可选）

修改 `configs/single_axis.yaml` 后运行：

```bash
python train_single_axis.py --config ../configs/single_axis.yaml --exp_type depth
```

`exp_type` 可选：
- `coverage`：测试训练数据量的影响（20%~100%）
- `depth`：测试模型层数的影响（1~16 层）
- `capacity`：测试隐藏维度的影响（8~128）

训练结果和图表保存在 `configs/single_axis.yaml` 中 `output` 字段指定的目录。

---

## 结果格式

`boundary_results.json` 结构：

```json
{
  "Pro/moonshotai/Kimi-K2.6": {
    "zero_shot": {
      "2":  {
        "exact_match_rate": 1.0,
        "soft_match_rate": 1.0,
        "mean_chain_acc": 1.0,
        "context_limit_hit": false,
        "n_valid": 10,
        "n_skipped": 0,
        "samples": [...]
      },
      "312": {
        "exact_match_rate": 0.2,
        "context_limit_hit": true,
        "n_valid": 2,
        "n_skipped": 8
      }
    }
  }
}
```

每个深度下的 `samples` 列表记录每条样本的原始输出、gold 答案、pred 答案及各项指标，便于逐条分析。
