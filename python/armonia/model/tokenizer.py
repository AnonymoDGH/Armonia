import json
import torch
from collections import defaultdict


class ABCTokenizer:
    SPECIAL_TOKENS = {
        "<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3,
        "<bar>": 4, "<newline>": 5, "<space>": 6,
    }

    def __init__(self, vocab_size=2000, max_seq_len=2048):
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.token_to_id = dict(self.SPECIAL_TOKENS)
        self.id_to_token = {v: k for k, v in self.SPECIAL_TOKENS.items()}
        self.bpe_ranks = []

    def pre_tokenize_abc(self, text):
        tokens = []
        current = ""
        special_chars = set('|:[]{}() \n\t')
        for c in text:
            if c in special_chars:
                if current:
                    tokens.append(current)
                    current = ""
                if c == '\n':
                    tokens.append("<newline>")
                elif c == '|':
                    tokens.append("<bar>")
                elif c == ' ':
                    tokens.append("<space>")
                elif c in ':[]{}()':
                    tokens.append(c)
            else:
                current += c
        if current:
            tokens.append(current)
        return tokens

    def build_vocab(self, corpus, vocab_size=2000):
        from collections import Counter
        word_freq = Counter()
        for text in corpus:
            tokens = self.pre_tokenize_abc(text)
            word_freq.update(tokens)

        next_id = len(self.token_to_id)
        for word, _ in word_freq.most_common(vocab_size - next_id):
            if word not in self.token_to_id:
                self.token_to_id[word] = next_id
                self.id_to_token[next_id] = word
                next_id += 1

        self.vocab_size = len(self.token_to_id)

    def encode(self, text, add_special_tokens=True):
        ids = []
        if add_special_tokens:
            ids.append(self.token_to_id["<s>"])
        tokens = self.pre_tokenize_abc(text)
        for token in tokens:
            if token in self.token_to_id:
                ids.append(self.token_to_id[token])
            else:
                ids.append(self.token_to_id["<unk>"])
        if add_special_tokens:
            ids.append(self.token_to_id["</s>"])
        if len(ids) > self.max_seq_len:
            ids = ids[:self.max_seq_len]
        return ids

    def decode(self, ids):
        result = []
        for id_ in ids:
            if id_ in (0, 1, 2):
                continue
            token = self.id_to_token.get(id_, "<unk>")
            if token == "<bar>":
                result.append("|")
            elif token == "<newline>":
                result.append("\n")
            elif token == "<space>":
                result.append(" ")
            elif token == "<unk>":
                continue
            else:
                result.append(token)
        return "".join(result)

    def encode_to_tensor(self, text):
        ids = self.encode(text)
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

    def save(self, path):
        data = {
            "token_to_id": self.token_to_id,
            "id_to_token": {int(k): v for k, v in self.id_to_token.items()},
            "vocab_size": self.vocab_size,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, path):
        with open(path) as f:
            data = json.load(f)
        self.token_to_id = data["token_to_id"]
        self.id_to_token = {int(k): v for k, v in data["id_to_token"].items()}
        self.vocab_size = data["vocab_size"]
