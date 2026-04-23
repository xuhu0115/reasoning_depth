import random
import json
from typing import List, Tuple, Dict
from pathlib import Path

class ChainDataGenerator:
    """符号化链式推理数据生成器（修正版）"""
    
    def __init__(
        self,
        n_Y: int = 12,
        d: int = 4,
        c_max: int = 2,
        var_length: int = 5,
        train_vocab: str = None,
        test_vocab: str = None
    ):
        self.n_Y = n_Y
        self.d = d
        self.c_max = c_max
        self.var_length = var_length
        self.train_vocab = train_vocab or "ABCDEFGHIJKLMNOPQR"
        self.test_vocab = test_vocab or "STUVWXYZ"
        
    def generate_variable_name(self, vocab: str, used_set: set) -> str:
        """生成不重复的 5 字符变量名"""
        max_attempts = 1000
        for _ in range(max_attempts):
            var_name = ''.join(random.choices(vocab, k=self.var_length))
            if var_name not in used_set:
                used_set.add(var_name)
                return var_name
        raise ValueError(f"无法生成新的变量名 (Vocab: {vocab}, Used: {len(used_set)})")
    
    def generate_single_chain(self, vocab: str, used_set: set, shuffle_internal: bool = True) -> Tuple[str, int]:
        """
        生成单条推理链（修正版：链内顺序随机化）
        
        【修正点】：推理步骤顺序随机化，常量赋值位置随机化
        """
        # 生成 d+1 个变量
        variables = []
        for _ in range(self.d + 1):
            var = self.generate_variable_name(vocab, used_set)
            variables.append(var)
        
        # 随机采样常量值
        constant = random.randint(0, self.c_max - 1)
        
        # 构建推理步骤（d 个传递关系）
        reasoning_steps = []
        for i in range(self.d):
            reasoning_steps.append(f"{variables[i]}>{variables[i+1]}")
        
        # 常量赋值语句
        constant_assignment = f"{variables[-1]}>{constant}"
        
        # 查询和答案（固定在最后，作为目标）
        query_answer = f"{variables[0]}?:{constant}"
        
        # 【关键修正】：随机化链内顺序
        if shuffle_internal:
            # 将推理步骤和常量赋值混合后随机打乱
            all_parts = reasoning_steps + [constant_assignment]
            random.shuffle(all_parts)
        else:
            # 保持原始顺序（推理步骤 + 常量赋值）
            all_parts = reasoning_steps + [constant_assignment]
        
        # 拼接完整链（查询答案始终在最后）
        chain_str = "|".join(all_parts) + "|" + query_answer
        
        return chain_str, constant
    
    def generate_sample(self, vocab: str, shuffle_chains: bool = True, shuffle_internal: bool = True) -> Dict:
        """
        生成单个样本
        
        【修正点】：增加 shuffle_internal 参数控制链内随机化
        """
        sample_used_set = set()
        chains = []
        constants = []
        
        for _ in range(self.n_Y):
            chain_str, const = self.generate_single_chain(vocab, sample_used_set, shuffle_internal)
            chains.append(chain_str)
            constants.append(const)
        
        # 随机打乱链的顺序
        if shuffle_chains:
            combined = list(zip(chains, constants))
            random.shuffle(combined)
            chains, constants = zip(*combined)
            chains = list(chains)
            constants = list(constants)
        
        input_sequence = ",".join(chains)
        target_parts = []
        for i in range(self.n_Y):
            last_part = chains[i].split("|")[-1]
            target_parts.append(last_part)
        target_sequence = ",".join(target_parts)
        
        return {
            "input": input_sequence,
            "target": target_sequence,
            "constants": constants,
            "n_chains": self.n_Y,
            "depth": self.d,
            "vocab_size_used": len(sample_used_set)
        }
    
    def generate_dataset(
        self,
        n_samples: int,
        is_train: bool = True,
        save_path: str = None,
        shuffle_chains: bool = True,
        shuffle_internal: bool = True  # 【新增参数】
    ) -> List[Dict]:
        """生成完整数据集"""
        vocab = self.train_vocab if is_train else self.test_vocab
        
        dataset = []
        for i in range(n_samples):
            sample = self.generate_sample(vocab, shuffle_chains, shuffle_internal)
            sample["id"] = i
            sample["is_train"] = is_train
            dataset.append(sample)
            
            if (i + 1) % 1000 == 0:
                print(f"已生成 {i + 1}/{n_samples} 个样本")
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(dataset, f, ensure_ascii=False, indent=2)
            print(f"数据集已保存至：{save_path}")
        
        return dataset
    
    def generate_epoch_data(self, dataset: List[Dict], shuffle_internal: bool = True) -> List[Dict]:
        """
        为每个 epoch 生成打乱顺序的数据

        【修正点】：每个 epoch 重新随机化链内顺序
        """
        epoch_dataset = []
        for sample in dataset:
            # 1. 先按 "," 切分得到各条链，再对每条链按 "|" 处理
            chain_blocks = sample["input"].split(",")

            new_chain_blocks = []
            for chain in chain_blocks:
                parts = chain.split("|")

                # 分离查询答案（最后部分）
                query_answer = parts[-1]
                other_parts = parts[:-1]

                # 随机打乱推理步骤和常量赋值
                if shuffle_internal:
                    random.shuffle(other_parts)

                # 重新拼接
                new_chain = "|".join(other_parts) + "|" + query_answer
                new_chain_blocks.append(new_chain)

            # 2. 打乱链间顺序
            random.shuffle(new_chain_blocks)

            new_sample = sample.copy()
            new_sample["input"] = ",".join(new_chain_blocks)
            epoch_dataset.append(new_sample)

        random.shuffle(epoch_dataset)
        return epoch_dataset


def generate_all_datasets(
    output_dir: str = "./data",
    n_train: int = 10000,
    n_test: int = 2000,
    n_Y: int = 12,
    depths: List[int] = None,
    c_max: int = 2,
    shuffle_internal: bool = True  # 【新增参数】
):
    """生成所有实验所需的数据集"""
    if depths is None:
        depths = [4]
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    datasets_info = {}
    
    for d in depths:
        print(f"\n{'='*60}")
        print(f"生成推导深度 d={d} 的数据集（链内随机化：{shuffle_internal}）")
        print(f"{'='*60}\n")
        
        generator = ChainDataGenerator(n_Y=n_Y, d=d, c_max=c_max, var_length=5)
        
        # 生成训练集
        train_path = f"{output_dir}/train_d{d}_nY{n_Y}.json"
        train_data = generator.generate_dataset(
            n_samples=n_train,
            is_train=True,
            save_path=train_path,
            shuffle_internal=shuffle_internal
        )
        
        # 生成测试集
        test_path = f"{output_dir}/test_d{d}_nY{n_Y}.json"
        test_data = generator.generate_dataset(
            n_samples=n_test,
            is_train=False,
            save_path=test_path,
            shuffle_internal=shuffle_internal
        )
        
        datasets_info[f"d{d}"] = {
            "train_path": train_path,
            "test_path": test_path,
            "n_train": len(train_data),
            "n_test": len(test_data),
            "n_Y": n_Y,
            "depth": d,
            "c_max": c_max,
            "shuffle_internal": shuffle_internal
        }
        
        # 验证数据格式
        print(f"\n验证数据格式:")
        print(f"训练集样本示例（前 200 字符）:")
        print(f"  {train_data[0]['input'][:200]}...")
        print(f"\n测试集样本示例（前 200 字符）:")
        print(f"  {test_data[0]['input'][:200]}...")
        
        # 验证链内随机化效果
        print(f"\n链内顺序随机化验证:")
        sample = train_data[0]
        chains = sample["input"].split("|")
        chain_length = d + 2
        for i in range(min(3, sample["n_chains"])):
            start = i * chain_length
            chain_parts = chains[start:start + chain_length]
            print(f"  链{i+1}: {' | '.join(chain_parts)}")
    
    # 保存配置
    config_path = f"{output_dir}/dataset_config.json"
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(datasets_info, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print(f"所有数据集生成完成!")
    print(f"配置信息保存至：{config_path}")
    print(f"{'='*60}\n")
    
    return datasets_info


def generate_depth_boundary_testset(
    output_dir: str = "./data/depth_boundary",
    n_Y: int = 5,
    n_samples_per_depth: int = 10,
    depths: List[int] = None,
    c_max: int = 2,
):
    """
    生成用于测试模型推理深度边界的测试集。
    链内顺序固定（shuffle_internal=False），每个深度生成固定数量的样本。
    """
    if depths is None:
        depths = [5000, 2500, 1250, 625, 312, 156, 78, 39, 20, 10, 5, 3, 2]

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    all_results = {}

    for d in depths:
        print(f"生成 depth={d} 的测试样本 ({n_samples_per_depth} 个)...")
        generator = ChainDataGenerator(n_Y=n_Y, d=d, c_max=c_max, var_length=5)
        data = generator.generate_dataset(
            n_samples=n_samples_per_depth,
            is_train=False,
            save_path=f"{output_dir}/boundary_d{d}_nY{n_Y}.json",
            shuffle_chains=False,
            shuffle_internal=False,
        )
        all_results[f"d{d}"] = {
            "depth": d,
            "n_samples": len(data),
            "n_Y": n_Y,
            "c_max": c_max,
            "shuffle_internal": False,
            "path": f"{output_dir}/boundary_d{d}_nY{n_Y}.json",
        }

    config_path = f"{output_dir}/boundary_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n边界测试集生成完成，配置保存至：{config_path}")
    return all_results


if __name__ == "__main__":
    random.seed(42)

    # # 生成数据集（启用链内随机化）
    # datasets_info = generate_all_datasets(
    #     output_dir="./data/chain_reasoning",
    #     n_train=10000,
    #     n_test=2000,
    #     n_Y=12,
    #     depths=[2, 4, 6, 8],
    #     c_max=2,
    #     shuffle_internal=True  # 【关键】启用链内随机化
    # )

    # 生成推理深度边界测试集(不启用链内随机化)
    generate_depth_boundary_testset(
        output_dir="./data/depth_boundary",
        n_Y=5,
        n_samples_per_depth=10,
        depths=[5000, 2500, 1250, 625, 312, 156, 78, 39, 20, 10, 5, 3, 2],
        c_max=2,
    )