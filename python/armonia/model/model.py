import torch
import torch.nn as nn
from ..core.transformer import TransformerDecoder
from ..core.layers import Embedding, PositionalEmbedding, Linear
from .patch_encoder import BarStreamPatching


class ModelConfig:
    def __init__(self, model_size="large"):
        if model_size == "small":
            self.vocab_size = 2000
            self.hidden_size = 768
            self.intermediate_size = 3072
            self.num_layers = 12
            self.patch_level_layers = 12
            self.character_level_layers = 3
            self.num_heads = 12
            self.num_kv_heads = 12
            self.patch_size = 16
            self.max_seq_len = 2048
            self.dropout = 0.1
            self.attention_dropout = 0.0
            self.layer_norm_eps = 1e-5
            self.use_musical_attention = False
            self.pre_norm = True
        elif model_size == "medium":
            self.vocab_size = 2000
            self.hidden_size = 1024
            self.intermediate_size = 4096
            self.num_layers = 16
            self.patch_level_layers = 16
            self.character_level_layers = 3
            self.num_heads = 16
            self.num_kv_heads = 16
            self.patch_size = 16
            self.max_seq_len = 2048
            self.dropout = 0.1
            self.attention_dropout = 0.0
            self.layer_norm_eps = 1e-5
            self.use_musical_attention = True
            self.pre_norm = True
        else:  # large
            self.vocab_size = 2000
            self.hidden_size = 1280
            self.intermediate_size = 5120
            self.num_layers = 20
            self.patch_level_layers = 20
            self.character_level_layers = 6
            self.num_heads = 20
            self.num_kv_heads = 20
            self.patch_size = 16
            self.max_seq_len = 1024
            self.dropout = 0.1
            self.attention_dropout = 0.0
            self.layer_norm_eps = 1e-5
            self.use_musical_attention = True
            self.pre_norm = True
        if model_size == "xl":
            self.vocab_size = 2000
            self.hidden_size = 2048
            self.intermediate_size = 8192
            self.num_layers = 32
            self.patch_level_layers = 32
            self.character_level_layers = 8
            self.num_heads = 32
            self.num_kv_heads = 32
            self.patch_size = 16
            self.max_seq_len = 2048
            self.dropout = 0.1
            self.attention_dropout = 0.0
            self.layer_norm_eps = 1e-5
            self.use_musical_attention = True
            self.pre_norm = True

    @property
    def total_parameters(self):
        return ((self.vocab_size * self.hidden_size) +
                (self.num_layers * (4 * self.hidden_size * self.hidden_size * 3 +
                                    3 * self.hidden_size * self.intermediate_size)) +
                (self.hidden_size * self.vocab_size))


class ArmoniaModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = Embedding(config.vocab_size, config.hidden_size)
        self.positional_embedding = PositionalEmbedding(config.max_seq_len, config.hidden_size)
        self.bar_patching = BarStreamPatching(config)
        self.embedding_dropout = nn.Dropout(config.dropout)

        self.patch_level_decoder = TransformerDecoder(config)
        char_config = ModelConfig.__new__(ModelConfig)
        for k, v in config.__dict__.items():
            setattr(char_config, k, v)
        char_config.num_layers = config.character_level_layers
        self.character_level_decoder = TransformerDecoder(char_config)

        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None, bar_ids=None, pitch_ids=None):
        token_embeds = self.token_embedding(input_ids)
        pos_embeds = self.positional_embedding(input_ids.size(1))
        token_embeds = self.embedding_dropout(token_embeds + pos_embeds)

        patched = self.bar_patching(token_embeds, bar_ids)
        decoded_patches = self.patch_level_decoder(patched, attention_mask, bar_ids, pitch_ids)
        output_embeds = self.bar_patching.reconstruct_from_patches(
            decoded_patches, bar_ids, input_ids.size(1))
        final_embeds = self.character_level_decoder(output_embeds, attention_mask, bar_ids, pitch_ids)
        return self.lm_head(final_embeds)

    def generate_next_token(self, input_ids, attention_mask=None, bar_ids=None, pitch_ids=None):
        logits = self.forward(input_ids, attention_mask, bar_ids, pitch_ids)
        return logits[:, -1, :]

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=256, temperature=0.8, top_k=40, top_p=0.9, eos_token_id=2):
        self.eval()
        device = input_ids.device
        for _ in range(max_new_tokens):
            if input_ids.size(1) > self.config.max_seq_len:
                input_ids = input_ids[:, -self.config.max_seq_len:]
            logits = self.generate_next_token(input_ids)
            logits = logits / temperature
            if top_k > 0:
                values, _ = torch.topk(logits, top_k)
                logits[logits < values[:, -1:]] = -float("Inf")
            if top_p > 0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float("Inf")
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            if next_token.item() == eos_token_id:
                break
            input_ids = torch.cat([input_ids, next_token], dim=1)
        return input_ids

    @property
    def device(self):
        return next(self.parameters()).device

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def reset_cache(self):
        for module in self.modules():
            if hasattr(module, 'reset_kv_cache'):
                module.reset_kv_cache()
