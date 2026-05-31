import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from ..core.layers import Linear


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, dropout=0.0, causal=True):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.causal = causal
        self.scale = self.head_dim ** -0.5

        self.q_proj = Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = Linear(hidden_size, hidden_size, bias=False)
        self.attn_dropout = nn.Dropout(dropout)

        self.k_cache = None
        self.v_cache = None

    def forward(self, hidden_states, attention_mask=None, use_kv_cache=False):
        batch_size, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if use_kv_cache and self.k_cache is not None:
            k = torch.cat([self.k_cache, k], dim=2)
            v = torch.cat([self.v_cache, v], dim=2)

        if use_kv_cache:
            self.k_cache = k
            self.v_cache = v

        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=self.causal and attention_mask is None
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)
        return self.o_proj(attn_output)

    def reset_kv_cache(self):
        self.k_cache = None
        self.v_cache = None


class MusicalAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, max_seq_len=2048, dropout=0.0):
        super().__init__()
        self.base_attention = MultiHeadAttention(hidden_size, num_heads, dropout, causal=True)
        self.bar_bias = nn.Parameter(torch.zeros(num_heads, max_seq_len, max_seq_len))
        self.pitch_bias = nn.Parameter(torch.zeros(num_heads, max_seq_len, max_seq_len))

    def forward(self, hidden_states, bar_ids, pitch_ids, attention_mask=None):
        seq_len = hidden_states.size(1)
        bar_bias_slice = self.bar_bias[:, :seq_len, :seq_len]
        pitch_bias_slice = self.pitch_bias[:, :seq_len, :seq_len]
        musical_bias = bar_bias_slice + pitch_bias_slice

        if attention_mask is not None:
            combined_mask = attention_mask + musical_bias.unsqueeze(0)
        else:
            combined_mask = musical_bias.unsqueeze(0)

        return self.base_attention(hidden_states, combined_mask)
