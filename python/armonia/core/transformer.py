import torch
import torch.nn as nn
from .layers import LayerNorm, FeedForward
from .attention import MultiHeadAttention, MusicalAttention


class DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.input_norm = LayerNorm(config.hidden_size, config.layer_norm_eps)
        self.post_attn_norm = LayerNorm(config.hidden_size, config.layer_norm_eps)

        if config.use_musical_attention:
            self.attention = MusicalAttention(
                config.hidden_size, config.num_heads,
                config.max_seq_len, config.attention_dropout
            )
        else:
            self.attention = MultiHeadAttention(
                config.hidden_size, config.num_heads,
                config.attention_dropout, causal=True
            )

        self.feed_forward = FeedForward(
            config.hidden_size, config.intermediate_size, config.dropout
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, attention_mask=None, bar_ids=None, pitch_ids=None):
        if self.config.pre_norm:
            norm_x = self.input_norm(x)
            if self.config.use_musical_attention and bar_ids is not None:
                attn_out = self.attention(norm_x, bar_ids, pitch_ids, attention_mask)
            else:
                attn_out = self.attention(norm_x, attention_mask)
            h = x + self.dropout(attn_out)
            norm_h = self.post_attn_norm(h)
            ffn_out = self.feed_forward(norm_h)
            return h + self.dropout(ffn_out)
        else:
            attn_out = self.attention(x, attention_mask, bar_ids, pitch_ids)
            h = x + self.dropout(attn_out)
            norm_h = self.input_norm(h)
            ffn_out = self.feed_forward(norm_h)
            out = h + self.dropout(ffn_out)
            return self.post_attn_norm(out)


class TransformerDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([
            DecoderLayer(config, i) for i in range(config.num_layers)
        ])
        self.final_norm = LayerNorm(config.hidden_size, config.layer_norm_eps)

    def forward(self, x, attention_mask=None, bar_ids=None, pitch_ids=None):
        for layer in self.layers:
            x = layer(x, attention_mask, bar_ids, pitch_ids)
        return self.final_norm(x)
