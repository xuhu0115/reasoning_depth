"""
将 depth_boundary 目录下各深度的测试文件合并为单个 JSONL 文件。
每行一个样本，附带 depth 字段，便于评测脚本直接读取。

用法：
    python merge_boundary_data.py \
        --input_dir ./data/depth_boundary \
        --output    ./data/depth_boundary/all_boundary.jsonl
"""

import json
import argparse
from pathlib import Path


DEPTHS = [5000, 2500, 1250, 625, 312, 156, 78, 39, 20, 10, 5, 3, 2]


def merge(input_dir: str, output: str, n_Y: int = 5):
    input_dir = Path(input_dir)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    with open(output, "w", encoding="utf-8") as fout:
        for d in DEPTHS:
            path = input_dir / f"boundary_d{d}_nY{n_Y}.json"
            if not path.exists():
                print(f"[WARN] 文件不存在，跳过：{path}")
                continue
            with open(path, encoding="utf-8") as f:
                samples = json.load(f)
            for s in samples:
                s["depth"] = d          # 确保 depth 字段存在
                fout.write(json.dumps(s, ensure_ascii=False) + "\n")
                total += 1
            print(f"  depth={d:5d}  {len(samples)} 条  -> 累计 {total}")

    print(f"\n合并完成：{total} 条样本 -> {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="./data/depth_boundary")
    parser.add_argument("--output",    default="./data/depth_boundary/all_boundary.jsonl")
    parser.add_argument("--n_Y",       type=int, default=5)
    args = parser.parse_args()
    merge(args.input_dir, args.output, args.n_Y)
