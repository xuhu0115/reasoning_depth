import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, embedding_dim]
        """
        return x + self.pe[:, :x.size(1)]

class BottleneckTransformer(nn.Module):
    """
    GPT-style Decoder-only Transformer
    支持可配置的层数和隐藏维度
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = None,
        dropout: float = 0.1,
        max_seq_len: int = 2000,
        pad_token_id: int = 0
    ):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.pad_token_id = pad_token_id
        
        if dim_feedforward is None:
            dim_feedforward = 4 * d_model
        
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_encoder = PositionalEncoding(d_model, max_seq_len)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True  # 使用 batch_first 格式
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        self.decoder = nn.Linear(d_model, vocab_size)
        self._init_weights()
    
    def _init_weights(self):
        initrange = 0.1
        self.embedding.weight.data.uniform_(-initrange, initrange)
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-initrange, initrange)
    
    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=device),
            diagonal=1
        )

    def forward(self, src, use_causal_mask: bool = True):
        """
        Args:
            src: Tensor, shape [batch_size, seq_len]
        """
        token_ids = src
        src = self.embedding(token_ids) * math.sqrt(self.d_model)
        src = self.pos_encoder(src)

        mask = None
        if use_causal_mask:
            mask = self._generate_causal_mask(src.size(1), src.device)

        padding_mask = token_ids.eq(self.pad_token_id)

        output = self.transformer_encoder(
            src,
            mask=mask,
            src_key_padding_mask=padding_mask
        )
        output = self.decoder(output)
        
        return output
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(
    vocab_size: int,
    num_layers: int = 4,
    d_model: int = 128,
    dropout: float = 0.1,
    pad_token_id: int = 0
) -> BottleneckTransformer:
    """创建模型工厂函数"""
    model = BottleneckTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        nhead=max(1, d_model // 32),  # 自动调整 head 数
        num_layers=num_layers,
        dropout=dropout,
        pad_token_id=pad_token_id
    )
    print(f"模型参数：{model.count_parameters():,}")
    print(f"  - 层数：{num_layers}")
    print(f"  - 隐藏维度：{d_model}")
    return model