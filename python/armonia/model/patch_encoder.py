import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEncoder(nn.Module):
    def __init__(self, hidden_size, patch_size=16, max_seq_len=2048, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.patch_size = patch_size

        self.patch_linear = nn.Linear(hidden_size * patch_size, hidden_size, bias=False)
        self.patch_norm = nn.LayerNorm(hidden_size)
        self.bar_position_emb = nn.Embedding(max_seq_len, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def patchify(self, token_embeddings):
        batch_size, seq_len, h_dim = token_embeddings.shape
        ps = self.patch_size
        num_patches = (seq_len + ps - 1) // ps
        padded_len = num_patches * ps

        if padded_len > seq_len:
            padded = torch.zeros(batch_size, padded_len, h_dim, device=token_embeddings.device)
            padded[:, :seq_len] = token_embeddings
        else:
            padded = token_embeddings

        patches = padded.view(batch_size, num_patches, ps * h_dim)
        patch_emb = self.dropout(self.patch_norm(self.patch_linear(patches)))
        return patch_emb

    def unpatchify(self, patch_embeddings, seq_len):
        batch_size, num_patches, h_dim = patch_embeddings.shape
        ps = self.patch_size
        flat = patch_embeddings.view(batch_size, num_patches * ps, -1)
        return flat[:, :seq_len]

    def forward(self, token_ids, attention_mask=None):
        emb = self.bar_position_emb(token_ids)
        patches = self.patchify(emb)
        return patches


class BarStreamPatching(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_encoder = PatchEncoder(
            config.hidden_size, config.patch_size,
            config.max_seq_len, config.dropout
        )

    def forward(self, note_embeddings, bar_indices, segment_ids=None):
        patch_embeds = self.patch_encoder.patchify(note_embeddings)
        bar_pos = bar_indices.long()
        bar_embeds = self.patch_encoder.bar_position_emb(bar_pos)
        return patch_embeds + bar_embeds

    def reconstruct_from_patches(self, patch_outputs, bar_indices, original_seq_len):
        return self.patch_encoder.unpatchify(patch_outputs, original_seq_len)
