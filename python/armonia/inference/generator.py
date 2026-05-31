import torch
import torch.nn.functional as F
import time


class Generator:
    def __init__(self, model, tokenizer, config=None):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or {}

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=1024, temperature=0.8,
                 top_k=40, top_p=0.9, eos_token_id=2):
        self.model.eval()
        start = time.time()

        input_ids = self.tokenizer.encode_to_tensor(prompt).to(self.model.device)
        for _ in range(max_new_tokens):
            if input_ids.size(1) > self.model.config.max_seq_len:
                input_ids = input_ids[:, -self.model.config.max_seq_len:]
            logits = self.model.generate_next_token(input_ids)
            logits = logits / temperature

            if top_k > 0:
                values, _ = torch.topk(logits, top_k)
                logits[logits < values[:, -1:]] = -float("Inf")
            if top_p > 0 and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False
                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float("Inf")

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)
            if next_token.item() == eos_token_id:
                break
            input_ids = torch.cat([input_ids, next_token], dim=1)

        generated_ids = input_ids[0].tolist()
        output = self.tokenizer.decode(generated_ids)

        elapsed = (time.time() - start) * 1000
        return output, {"tokens": len(generated_ids), "time_ms": elapsed}

    def generate_to_abc(self, prompt, **kwargs):
        abc, _ = self.generate(prompt, **kwargs)
        if "X:" not in abc:
            abc = "X:1\n" + abc
        if "K:" not in abc:
            abc += "\nK:C\n"
        if "M:" not in abc:
            abc += "\nM:4/4\n"
        if "L:" not in abc:
            abc += "\nL:1/8\n"
        return abc

    def generate_batch(self, prompts, **kwargs):
        return [self.generate(p, **kwargs) for p in prompts]
