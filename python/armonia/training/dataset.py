import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import json
import random


class ABCDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_seq_len=1024, min_seq_len=32):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.min_seq_len = min_seq_len
        self.samples = []
        self._load(data_path)

    def _load(self, path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ids = self.tokenizer.encode(line, add_special_tokens=True)
                if len(ids) >= self.min_seq_len:
                    self.samples.append(ids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ids = self.samples[idx].copy()
        if len(ids) > self.max_seq_len:
            ids = ids[:self.max_seq_len]
        input_ids = torch.tensor(ids[:-1], dtype=torch.long)
        labels = torch.tensor(ids[1:], dtype=torch.long)
        return input_ids, labels


def collate_batch(batch, pad_token_id=0):
    input_ids_list, labels_list = zip(*batch)
    max_len = max(seq.size(0) for seq in input_ids_list)
    batch_size = len(input_ids_list)
    padded_inputs = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    padded_labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)

    for i, (inp, lbl) in enumerate(batch):
        seq_len = inp.size(0)
        padded_inputs[i, :seq_len] = inp
        padded_labels[i, :seq_len] = lbl
        attention_mask[i, :seq_len] = 1

    return padded_inputs, padded_labels, attention_mask


def create_dataloader(data_path, tokenizer, batch_size=4, max_seq_len=1024, shuffle=True):
    dataset = ABCDataset(data_path, tokenizer, max_seq_len)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        collate_fn=lambda b: collate_batch(b, tokenizer.token_to_id["<pad>"])
    ), dataset
