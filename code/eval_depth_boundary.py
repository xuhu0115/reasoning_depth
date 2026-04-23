"""
推理深度边界评测脚本
测试硅基流动上的大模型在不同推理深度下的链式推理能力。

用法：
    python eval_depth_boundary.py \
        --data   ./data/depth_boundary/all_boundary.jsonl \
        --models deepseek-ai/DeepSeek-R1  Qwen/Qwen3-235B-A22B \
        --mode   zero_shot \
        --output ./results/boundary_results.json

依赖：
    pip install openai python-dotenv
"""

import os
import re
import json
import time
import argparse
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
from openai import OpenAI, BadRequestError

# ──────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────

SILICONFLOW_BASE_URL = "https://api.siliconflow.cn/v1"

# 每个 depth 最多测试的样本数
MAX_SAMPLES_PER_DEPTH = 10

# API 重试参数
MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds

# 客户端超时（秒）：推理模型 CoT 输出较长，非流式请求容易 504，设大一些
CLIENT_TIMEOUT = 300

# max_tokens：推理模型（DeepSeek-R1 等）会先输出 CoT 再给答案，需要留足空间。
# 硅基流动建议不要设为上下文长度最大值，留出 10k tokens 给输入。
# 此处设为 8192，足够容纳 CoT + n_Y=5 条链的答案。
MAX_OUTPUT_TOKENS = 8192

MODEL_REGISTRY: dict[str, int] = {
    # ── 新增模型 ──────────────────────────────────────
    "Pro/moonshotai/Kimi-K2.6":        256_000,
    "Pro/zai-org/GLM-5.1":             198_000,
    "Pro/MiniMaxAI/MiniMax-M2.5":      192_000,
    "Qwen/Qwen3.5-397B-A17B":          256_000,
    # ── 原有模型 ──────────────────────────────────────
    "deepseek-ai/DeepSeek-R1":          64_000,
    "Qwen/Qwen3-235B-A22B":            128_000,
}

DEFAULT_CONTEXT_TOKENS = 32_000   # 未登记模型的保守默认值

# ──────────────────────────────────────────────
# Prompt 构造
# ──────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a symbolic reasoning engine.
You will be given a sequence of chains. Each chain uses the following notation:
  - "A>B"   means variable A passes its value to B (A equals B)
  - "X>0"   means variable X has the constant value 0
  - "X>1"   means variable X has the constant value 1
  - "Q?:?"  is the query: you must determine the value of Q

Each chain ends with a query "Q?:?". Follow the chain of equalities to find Q's value.
Multiple chains are separated by commas. Answer ALL queries in order, separated by commas.

Output format (strict): only the answers, e.g.  Q1?:0,Q2?:1,Q3?:0
Do NOT output any explanation or extra text.\
"""

FEW_SHOT_EXAMPLES = [
    {
        "input": "ABCDE>FGHIJ|FGHIJ>KLMNO|KLMNO>1|ABCDE?:?",
        "target": "ABCDE?:1",
        "depth": 2,
    },
    {
        "input": "AAAAA>BBBBB|BBBBB>0|AAAAA?:?,CCCCC>DDDDD|DDDDD>EEEEE|EEEEE>1|CCCCC?:?",
        "target": "AAAAA?:0,CCCCC?:1",
        "depth": 1,
    },
]


def build_zero_shot_prompt(input_seq: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"Input:\n{input_seq}\n\nAnswer:"},
    ]


def build_few_shot_prompt(input_seq: str) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user",      "content": f"Input:\n{ex['input']}\n\nAnswer:"})
        messages.append({"role": "assistant", "content": ex["target"]})
    messages.append({"role": "user", "content": f"Input:\n{input_seq}\n\nAnswer:"})
    return messages


# ──────────────────────────────────────────────
# 评估指标
# ──────────────────────────────────────────────

def parse_target(target_str: str) -> list[str]:
    """解析 target 字符串为列表，e.g. 'A?:0,B?:1' -> ['A?:0', 'B?:1']"""
    return [t.strip() for t in target_str.split(",") if t.strip()]


def parse_prediction(raw: str, n_chains: int) -> list[str]:
    """从模型原始输出中提取答案列表"""
    # 尝试直接按逗号切分
    raw = raw.strip()
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    # 过滤出符合 "VAR?:digit" 格式的部分
    valid = [p for p in parts if re.match(r"^\w+\?:\d+$", p)]
    return valid


def compute_metrics(pred_list: list[str], gold_list: list[str]) -> dict:
    """
    返回三种指标：
      - exact_match:   全部链答对才算对 (0/1)
      - soft_match:    答对链数 / 总链数 >= 0.9 才算对 (0/1)
      - chain_acc:     答对链数 / 总链数 (float)
    """
    n = len(gold_list)
    if n == 0:
        return {"exact_match": 0, "soft_match": 0, "chain_acc": 0.0, "n_correct": 0, "n_total": 0}

    # 对齐长度
    pred_padded = (pred_list + [""] * n)[:n]
    n_correct = sum(p == g for p, g in zip(pred_padded, gold_list))

    chain_acc   = n_correct / n
    exact_match = int(n_correct == n)
    soft_match  = int(chain_acc >= 0.9)

    return {
        "exact_match": exact_match,
        "soft_match":  soft_match,
        "chain_acc":   chain_acc,
        "n_correct":   n_correct,
        "n_total":     n,
    }


# 上下文超限错误的关键词（各家 API 措辞不同，统一匹配）
CONTEXT_LIMIT_KEYWORDS = [
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "token limit",
    "too many tokens",
    "input is too long",
    "exceeds the model",
    "reduce the length",
]


def is_context_limit_error(exc: Exception) -> bool:
    """判断异常是否由上下文超限引起。"""
    msg = str(exc).lower()
    return any(kw in msg for kw in CONTEXT_LIMIT_KEYWORDS)


# ──────────────────────────────────────────────
# API 调用
# ──────────────────────────────────────────────

# call_api 返回 (content, context_limit_hit)
#   content          : 模型回复文本，失败时为 None
#   context_limit_hit: True 表示本次失败是上下文超限导致的
def call_api(client: OpenAI, model: str, messages: list[dict]) -> tuple[Optional[str], bool]:
    for attempt in range(MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
                # 推理模型（DeepSeek-R1 等）会先输出 CoT 再给答案，需要留足空间。
                # 硅基流动建议不要设为上下文长度最大值，留出 10k tokens 给输入。
                max_tokens=MAX_OUTPUT_TOKENS,
                timeout=CLIENT_TIMEOUT,
            )
            return resp.choices[0].message.content, False
        except Exception as e:
            if is_context_limit_error(e):
                print(f"    [Context Limit] {e}")
                return None, True   # 立即返回，不重试
            print(f"    [API Error] attempt {attempt+1}/{MAX_RETRIES}: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
    return None, False


# ──────────────────────────────────────────────
# 主评测逻辑
# ──────────────────────────────────────────────

def evaluate(
    data_path: str,
    models: list[str],
    mode: str,          # "zero_shot" | "few_shot" | "both"
    output_path: str,
):
    load_dotenv()
    api_key = os.getenv("SILICONFLOW_API_KEY") or os.getenv("API_KEY")
    if not api_key:
        raise ValueError("未找到 API key，请在 .env 中设置 SILICONFLOW_API_KEY=sk-...")

    client = OpenAI(api_key=api_key, base_url=SILICONFLOW_BASE_URL, timeout=CLIENT_TIMEOUT)

    # 读取数据，按 depth 分组
    samples_by_depth: dict[int, list] = {}
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            d = s["depth"]
            samples_by_depth.setdefault(d, []).append(s)

    depths_sorted = sorted(samples_by_depth.keys())
    print(f"共 {len(depths_sorted)} 个深度：{depths_sorted}")

    modes = ["zero_shot", "few_shot"] if mode == "both" else [mode]
    results = {}   # model -> mode -> depth -> metrics

    for model in models:
        print(f"\n{'='*60}")
        print(f"模型：{model}")
        results[model] = {}

        for m in modes:
            print(f"\n  Prompt 模式：{m}")
            results[model][m] = {}

            for d in depths_sorted:
                samples = samples_by_depth[d][:MAX_SAMPLES_PER_DEPTH]
                depth_metrics = []
                context_limit_hit = False   # 该深度是否触发了上下文超限

                for idx, sample in enumerate(samples):
                    input_seq = sample["input"]

                    messages = (build_few_shot_prompt(input_seq)
                                if m == "few_shot"
                                else build_zero_shot_prompt(input_seq))

                    raw, ctx_hit = call_api(client, model, messages)

                    if ctx_hit:
                        # 上下文超限：标记本条，并跳过该深度剩余样本
                        print(f"    depth={d} sample#{idx} [CONTEXT LIMIT] 跳过该深度剩余样本")
                        depth_metrics.append({
                            "skipped":    True,
                            "depth":      d,
                            "sample_id":  sample.get("id", idx),
                            "input_len":  len(input_seq),
                            "reason":     "context_limit",
                        })
                        context_limit_hit = True
                        break   # 同一深度后续样本必然也超限，直接跳出

                    if raw is None:
                        print(f"    depth={d} sample#{idx} [API FAILED]")
                        depth_metrics.append({"skipped": True, "depth": d, "reason": "api_failed"})
                        continue

                    gold_list = parse_target(sample["target"])
                    pred_list = parse_prediction(raw, len(gold_list))
                    metrics   = compute_metrics(pred_list, gold_list)

                    record = {
                        "depth":      d,
                        "sample_id":  sample.get("id", idx),
                        "input_len":  len(input_seq),
                        "raw_output": raw[:300],
                        "gold":       gold_list,
                        "pred":       pred_list,
                        **metrics,
                    }
                    depth_metrics.append(record)

                    status = "✓" if metrics["exact_match"] else f"chain_acc={metrics['chain_acc']:.2f}"
                    print(f"    depth={d:5d}  sample#{idx}  {status}")

                # 汇总该深度的指标
                valid = [r for r in depth_metrics if not r.get("skipped")]
                if valid:
                    agg = {
                        "depth":              d,
                        "n_valid":            len(valid),
                        "n_skipped":          len(depth_metrics) - len(valid),
                        "context_limit_hit":  context_limit_hit,
                        "exact_match_rate":   sum(r["exact_match"] for r in valid) / len(valid),
                        "soft_match_rate":    sum(r["soft_match"]  for r in valid) / len(valid),
                        "mean_chain_acc":     sum(r["chain_acc"]   for r in valid) / len(valid),
                        "samples":            depth_metrics,
                    }
                else:
                    agg = {
                        "depth":             d,
                        "n_valid":           0,
                        "n_skipped":         len(depth_metrics),
                        "context_limit_hit": context_limit_hit,
                        "samples":           depth_metrics,
                    }

                results[model][m][str(d)] = agg
                if valid:
                    ctx_flag = " [CTX LIMIT]" if context_limit_hit else ""
                    print(f"    depth={d:5d}  exact={agg['exact_match_rate']:.2f}  "
                          f"soft={agg['soft_match_rate']:.2f}  chain_acc={agg['mean_chain_acc']:.2f}{ctx_flag}")

    # 保存结果
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存至：{output_path}")

    # 打印汇总表
    print_summary(results, depths_sorted, modes)


def print_summary(results: dict, depths: list, modes: list):
    print(f"\n{'='*60}")
    print("汇总（exact_match_rate，[C] 表示该深度触发上下文超限）")
    print(f"{'='*60}")
    header = f"{'depth':>8}" + "".join(f"  {(m[:6]+'/'+model.split('/')[-1])[:22]:>22}" for model in results for m in modes)
    print(header)
    for d in depths:
        row = f"{d:>8}"
        for model in results:
            for m in modes:
                entry = results[model][m].get(str(d), {})
                val   = entry.get("exact_match_rate")
                ctx   = entry.get("context_limit_hit", False)
                if val is None:
                    cell = "N/A"
                else:
                    cell = f"{val:.2f}" + ("[C]" if ctx else "   ")
                row += f"  {cell:>22}"
        print(row)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="推理深度边界评测")
    parser.add_argument("--data",    default="./data/depth_boundary/all_boundary.jsonl",
                        help="合并后的 JSONL 数据文件")
    parser.add_argument("--models",  nargs="+",
                        default=[
                            "Pro/moonshotai/Kimi-K2.6",
                            "Pro/zai-org/GLM-5.1",
                            "Pro/MiniMaxAI/MiniMax-M2.5",
                            "Qwen/Qwen3.5-397B-A17B",
                        ],
                        help="硅基流动模型 ID 列表")
    parser.add_argument("--mode",    choices=["zero_shot", "few_shot", "both"],
                        default="both", help="Prompt 模式")
    parser.add_argument("--output",  default="./results/boundary_results.json",
                        help="结果输出路径")
    args = parser.parse_args()

    evaluate(
        data_path=args.data,
        models=args.models,
        mode=args.mode,
        output_path=args.output,
    )
