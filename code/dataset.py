import torch
from torch.utils.data import Dataset, DataLoader
import json
import random
from typing import List, Dict, Tuple
from torch.nn.utils.rnn import pad_sequence

class ChainReasoningDataset(Dataset):
    """链式推理数据集"""
    
    def __init__(
        self,
        data_path: str,
        tokenizer: dict = None,
        max_seq_len: int = 2000,
        coverage: float = 1.0,
        shuffle: bool = True
    ):
        """
        Args:
            data_path: JSON 数据文件路径
            tokenizer: 字符到 ID 的映射字典
            max_seq_len: 最大序列长度
            coverage: 数据覆盖率 (0.0-1.0)
            shuffle: 是否打乱数据
        """
        with open(data_path, 'r', encoding='utf-8') as f:
            self.full_data = json.load(f)
        
        # 应用覆盖率
        n_samples = len(self.full_data)
        n_use = int(n_samples * coverage)
        self.data = self.full_data[:n_use]
        
        if shuffle:
            random.shuffle(self.data)
        
        # 构建 tokenizer（如果未提供）
        if tokenizer is None:
            self.tokenizer = self._build_tokenizer()
        else:
            self.tokenizer = tokenizer
        
        self.max_seq_len = max_seq_len
    
    def _build_tokenizer(self) -> Dict[str, int]:
        """构建字符级 tokenizer"""
        special_tokens = ['<pad>', '<sos>', '<eos>']
        chars = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789>|?:,=")
        
        token2id = {token: idx for idx, token in enumerate(special_tokens + chars)}
        return token2id
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        input_text = sample['input']
        target_text = sample['target']

        prompt_ids = self.encode_text(input_text, add_sos=True, add_eos=False)
        prompt_ids.append(self.tokenizer['='])
        target_ids = self.encode_text(target_text, add_sos=False, add_eos=True)

        full_sequence = prompt_ids + target_ids
        if len(full_sequence) > self.max_seq_len:
            raise ValueError(
                f"样本 {sample.get('id', idx)} 序列长度 {len(full_sequence)} 超过 max_seq_len={self.max_seq_len}"
            )

        input_ids = torch.tensor(full_sequence[:-1], dtype=torch.long)
        labels = torch.tensor(full_sequence[1:], dtype=torch.long)
        prompt_prefix_len = len(prompt_ids)
        labels[:prompt_prefix_len - 1] = -100
        
        return {
            'input_ids': input_ids,
            'labels': labels,
            'prompt_ids': torch.tensor(prompt_ids, dtype=torch.long),
            'prompt_length': len(prompt_ids),
            'target_length': len(target_ids),
            'input_text': input_text,
            'target_text': target_text,
            'constants': sample['constants'],
            'n_chains': sample['n_chains'],
            'sample_id': sample.get('id', idx)
        }
    
    def encode_text(self, text: str, add_sos: bool = False, add_eos: bool = False) -> List[int]:
        """将文本编码为 ID 序列"""
        ids = []
        if add_sos:
            ids.append(self.tokenizer['<sos>'])
        for char in text:
            ids.append(self.tokenizer.get(char, 0))  # 未知字符用<pad>
        if add_eos:
            ids.append(self.tokenizer['<eos>'])
        
        return ids
    
    def get_vocab_size(self):
        return len(self.tokenizer)
    
    def reshuffle(self):
        """每个 epoch 重新打乱数据（用于训练集）"""
        random.shuffle(self.data)


def create_dataloaders(
    train_path: str,
    test_path: str,
    batch_size: int = 32,
    coverage: float = 1.0,
    max_seq_len: int = 2000,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, dict]:
    """创建训练和测试数据加载器"""
    
    # 创建训练集（用于构建 tokenizer）
    train_dataset = ChainReasoningDataset(
        train_path,
        coverage=coverage,
        shuffle=True,
        max_seq_len=max_seq_len
    )
    
    # 使用训练集的 tokenizer 创建测试集
    test_dataset = ChainReasoningDataset(
        test_path,
        tokenizer=train_dataset.tokenizer,
        coverage=1.0,
        shuffle=False,
        max_seq_len=max_seq_len
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    return train_loader, test_loader, train_dataset.tokenizer


def collate_fn(batch):
    """批量数据整理"""
    input_ids = pad_sequence(
        [item['input_ids'] for item in batch],
        batch_first=True,
        padding_value=0
    )
    labels = pad_sequence(
        [item['labels'] for item in batch],
        batch_first=True,
        padding_value=-100
    )
    prompt_ids = pad_sequence(
        [item['prompt_ids'] for item in batch],
        batch_first=True,
        padding_value=0
    )
    
    return {
        'input_ids': input_ids,
        'labels': labels,
        'prompt_ids': prompt_ids,
        'prompt_length': [item['prompt_length'] for item in batch],
        'target_length': [item['target_length'] for item in batch],
        'input_text': [item['input_text'] for item in batch],
        'target_text': [item['target_text'] for item in batch],
        'constants': [item['constants'] for item in batch],
        'n_chains': [item['n_chains'] for item in batch],
        'sample_id': [item['sample_id'] for item in batch]
    }