
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class PositionalEncoding(nn.Module):
    """位置编码（sinusoidal），与原始 Transformer 相同风格。
    如果希望使用可学习位置编码，把代码改为 nn.Parameter 即可。
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 生成 [max_len, d_model] 的位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)  # 不作为模型参数，但会随 model.to(device) 移动

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, d_model] if batch_first else [seq_len, batch, d_model]
        if x.dim() == 3:
            if x.size(0) == 1 and x.size(1) > 1:
                # unlikely shape, fallback
                seq_len = x.size(1)
                x = x + self.pe[:, :seq_len]
            else:
                seq_len = x.size(1) if x.shape[0] == 1 else x.size(1)  # safe fallback
                # assume batch_first
                x = x + self.pe[:, :seq_len]
        return self.dropout(x)


def _get_activation_fn(activation: str):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    raise RuntimeError("activation should be relu/gelu, got {}".format(activation))


def _shape_projection(x: torch.Tensor, batch_first: bool):
    # helper - ensure [batch, seq, dim]
    if not batch_first:
        # [seq, batch, dim] -> [batch, seq, dim]
        return x.transpose(0, 1)
    return x


class ScaledDotProductAttention(nn.Module):
    """缩放点积注意力（带 mask 支持）"""
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, attn_mask: Optional[torch.Tensor] = None, key_padding_mask: Optional[torch.Tensor] = None):
        # q,k,v: [batch, heads, seq_len, head_dim]
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)  # [batch, heads, q_len, k_len]

        if attn_mask is not None:
            # attn_mask shape can be [q_len, k_len] or broadcastable.
            scores = scores + attn_mask

        if key_padding_mask is not None:
            # key_padding_mask: [batch, k_len] with True for positions that should be masked
            # we need to expand to [batch, 1, 1, k_len] then broadcast
            kp = key_padding_mask.unsqueeze(1).unsqueeze(2)  # [batch,1,1,k_len]
            scores = scores.masked_fill(kp, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)  # [batch, heads, q_len, head_dim]
        return out, attn


class MultiHeadAttention(nn.Module):
    """多头注意力，不依赖 nn.MultiheadAttention。支持 batch_first 输出。[batch, seq, dim]
    参数:
      - embed_dim: 总的 embedding 维度
      - num_heads: 注意力头数
    """
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True, batch_first: bool = True):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.batch_first = batch_first

        # q/k/v 的线性投影（一次性投影然后切分 heads）
        self.qkv_proj = nn.Linear(embed_dim, embed_dim * 3, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.attn = ScaledDotProductAttention(dropout)

    def forward(self, query, key, value,
                attn_mask: Optional[torch.Tensor] = None,
                key_padding_mask: Optional[torch.Tensor] = None):
        # 输入支持 [batch, seq, dim]（batch_first）或 [seq, batch, dim]
        orig_shape = query.shape
        if not self.batch_first:
            # 转成 batch_first 方便实现
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        batch_size, q_len, _ = query.shape
        k_len = key.size(1)

        # 线性投影并切分为 heads
        # concat_qkv: [batch, seq, 3*embed_dim]
        concat_qkv = self.qkv_proj(torch.cat([query, key, value], dim=1) if False else None)  # placeholder
        # 上面写法只是为了静态检查，这里改为分别投影以避免 concat 的形状冲突
        q = self.qkv_proj(query)[:, :self.embed_dim]  # [batch, q_len, embed_dim]
        kv = self.qkv_proj(key)  # we won't use this path; but keep compatibility
        # Correct safe implementation: 分别投影 q/k/v
        q = self.qkv_proj(query)[:, :self.embed_dim]
        # Better: 使用三个单独的线性层，以避免可能混淆。为简单清晰，下面改为三个线性层实现。
        


class MultiHeadAttention_v2(nn.Module):
    """更明确且安全的 MultiHeadAttention 实现（使用 3 个投影层）"""
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, bias: bool = True, batch_first: bool = True):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.batch_first = batch_first

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.attn = ScaledDotProductAttention(dropout)

    def _reshape_to_heads(self, x: torch.Tensor):
        # x: [batch, seq, embed_dim] -> [batch, heads, seq, head_dim]
        b, seq, _ = x.size()
        x = x.view(b, seq, self.num_heads, self.head_dim)
        x = x.transpose(1, 2)  # [batch, heads, seq, head_dim]
        return x

    def _reshape_from_heads(self, x: torch.Tensor):
        # x: [batch, heads, seq, head_dim] -> [batch, seq, embed_dim]
        x = x.transpose(1, 2).contiguous()
        b, seq, _, _ = x.size()
        return x.view(b, seq, self.embed_dim)

    def forward(self, query, key, value,
                attn_mask: Optional[torch.Tensor] = None,
                key_padding_mask: Optional[torch.Tensor] = None):
        # 支持 batch_first=True/False
        if not self.batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        # 线性投影
        Q = self.q_proj(query)
        K = self.k_proj(key)
        V = self.v_proj(value)

        # 切分 heads
        Qh = self._reshape_to_heads(Q)
        Kh = self._reshape_to_heads(K)
        Vh = self._reshape_to_heads(V)

        # 如果 attn_mask 给定为 float mask（例如 subsequent mask），需要 expand 到 [1,1,q_len,k_len]
        attn_mask_expanded = None
        if attn_mask is not None:
            # 用户可能传入 [q_len, k_len] 的 mask（float，带 -inf 用于屏蔽），或布尔 mask
            if attn_mask.dim() == 2:
                attn_mask_expanded = attn_mask.unsqueeze(0).unsqueeze(0)  # [1,1,q_len,k_len]
            elif attn_mask.dim() == 3:
                # [batch_heads, q_len, k_len] - not typical
                attn_mask_expanded = attn_mask.unsqueeze(1)
            else:
                attn_mask_expanded = attn_mask

        out, attn_weights = self.attn(Qh, Kh, Vh, attn_mask=attn_mask_expanded, key_padding_mask=key_padding_mask)
        # out: [batch, heads, q_len, head_dim]
        out_concat = self._reshape_from_heads(out)  # [batch, q_len, embed_dim]
        out_proj = self.out_proj(out_concat)

        if not self.batch_first:
            out_proj = out_proj.transpose(0, 1)
        return out_proj, attn_weights


class TransformerEncoderLayer(nn.Module):
    """Encoder 层：Self-Attention + FFN + residual + LayerNorm"""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: str = "relu", layer_norm_eps: float = 1e-5, batch_first: bool = True):
        super().__init__()
        self.self_attn = MultiHeadAttention_v2(d_model, nhead, dropout=dropout, batch_first=batch_first)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)
        self.batch_first = batch_first

    def forward(self, src: torch.Tensor, src_mask: Optional[torch.Tensor] = None, src_key_padding_mask: Optional[torch.Tensor] = None):
        # src: [batch, seq, d_model] if batch_first else [seq, batch, d_model]
        # Self-attention
        src2, _ = self.self_attn(src, src, src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        # FFN
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer: TransformerEncoderLayer, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([encoder_layer if i == 0 else type(encoder_layer)(
            d_model=encoder_layer.norm1.normalized_shape[0],
            nhead=encoder_layer.self_attn.num_heads,
            dim_feedforward=encoder_layer.linear1.out_features,
            dropout=encoder_layer.dropout.p,
            activation='relu' if isinstance(encoder_layer.activation, type(_get_activation_fn('relu'))) else 'relu',
            batch_first=encoder_layer.batch_first
        ) for i in range(num_layers)])
        self.num_layers = num_layers

    def forward(self, src: torch.Tensor, mask: Optional[torch.Tensor] = None, src_key_padding_mask: Optional[torch.Tensor] = None):
        output = src
        for mod in self.layers:
            output = mod(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask)
        return output


class TransformerDecoderLayer(nn.Module):
    """Decoder 层：Self-Attention（带 future mask） + Cross-Attention + FFN"""
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: str = "relu", layer_norm_eps: float = 1e-5, batch_first: bool = True):
        super().__init__()
        self.self_attn = MultiHeadAttention_v2(d_model, nhead, dropout=dropout, batch_first=batch_first)
        self.multihead_attn = MultiHeadAttention_v2(d_model, nhead, dropout=dropout, batch_first=batch_first)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = _get_activation_fn(activation)
        self.batch_first = batch_first

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor,
                tgt_mask: Optional[torch.Tensor] = None,
                memory_mask: Optional[torch.Tensor] = None,
                tgt_key_padding_mask: Optional[torch.Tensor] = None,
                memory_key_padding_mask: Optional[torch.Tensor] = None):
        # tgt: target sequence; memory: encoder output
        tgt2, _ = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        tgt2, _ = self.multihead_attn(tgt, memory, memory, attn_mask=memory_mask, key_padding_mask=memory_key_padding_mask)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt


class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer: TransformerDecoderLayer, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([decoder_layer if i == 0 else type(decoder_layer)(
            d_model=decoder_layer.norm1.normalized_shape[0],
            nhead=decoder_layer.self_attn.num_heads,
            dim_feedforward=decoder_layer.linear1.out_features,
            dropout=decoder_layer.dropout.p,
            activation='relu',
            batch_first=decoder_layer.batch_first
        ) for i in range(num_layers)])
        self.num_layers = num_layers

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor,
                tgt_mask: Optional[torch.Tensor] = None,
                memory_mask: Optional[torch.Tensor] = None,
                tgt_key_padding_mask: Optional[torch.Tensor] = None,
                memory_key_padding_mask: Optional[torch.Tensor] = None):
        output = tgt
        for mod in self.layers:
            output = mod(output, memory,
                         tgt_mask=tgt_mask,
                         memory_mask=memory_mask,
                         tgt_key_padding_mask=tgt_key_padding_mask,
                         memory_key_padding_mask=memory_key_padding_mask)
        return output


class Transformer(nn.Module):
    """完整 Transformer：Encoder + Decoder + 输出投影
    API 与 nn.Transformer 类似。
    """
    def __init__(self, d_model: int = 512, nhead: int = 8,
                 num_encoder_layers: int = 6, num_decoder_layers: int = 6,
                 dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: str = "relu", batch_first: bool = True):
        super().__init__()
        enc_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, activation, batch_first=batch_first)
        self.encoder = TransformerEncoder(enc_layer, num_encoder_layers)
        dec_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout, activation, batch_first=batch_first)
        self.decoder = TransformerDecoder(dec_layer, num_decoder_layers)
        self._reset_parameters()
        self.d_model = d_model
        self.nhead = nhead
        self.batch_first = batch_first

    def _reset_parameters(self):
        # 按照论文对权重初始化为较小的均匀分布
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src: torch.Tensor, tgt: torch.Tensor,
                src_mask: Optional[torch.Tensor] = None,
                tgt_mask: Optional[torch.Tensor] = None,
                memory_mask: Optional[torch.Tensor] = None,
                src_key_padding_mask: Optional[torch.Tensor] = None,
                tgt_key_padding_mask: Optional[torch.Tensor] = None,
                memory_key_padding_mask: Optional[torch.Tensor] = None):
        # src: [S, N, E] or [N, S, E] if batch_first
        # tgt: [T, N, E] or [N, T, E]
        # mask 参数语义与 nn.Transformer 保持一致

        # 如果需要，将 mask 从 shape [T, T] 转为 additive mask（-inf）在 attention 中使用
        # 这里我们假设用户提供的 mask 已经是 additive 型（即大多数 PyTorch 版本中使用 -inf 进行遮挡），
        # 若用户提供 bool mask（True 表示允许），需在外面自行转换。

        memory = self.encoder(src, mask=src_mask, src_key_padding_mask=src_key_padding_mask)
        output = self.decoder(tgt, memory,
                              tgt_mask=tgt_mask,
                              memory_mask=memory_mask,
                              tgt_key_padding_mask=tgt_key_padding_mask,
                              memory_key_padding_mask=memory_key_padding_mask)
        return output


# 辅助：生成 subsequent mask（上三角为 -inf）
def generate_square_subsequent_mask(sz: int, device=None) -> torch.Tensor:
    mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1).bool()
    mask = mask.float()
    mask = mask.masked_fill(mask == 1, float('-inf'))
    return mask

