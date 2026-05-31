import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os
import json
from .dataset import create_dataloader
from .optimizer import AdamW


class Trainer:
    def __init__(self, model, tokenizer, config):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.get("learning_rate", 1e-4),
            warmup_steps=config.get("warmup_steps", 1000),
            total_steps=config.get("total_steps", 100000),
            weight_decay=config.get("weight_decay", 0.1),
        )
        self.global_step = 0
        self.best_loss = float("inf")
        self.output_dir = config.get("output_dir", "output")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(f"{self.output_dir}/checkpoints", exist_ok=True)

    def train(self, train_path, eval_path=None):
        print(f"[Armonia] Loading training data from: {train_path}")
        train_loader, train_dataset = create_dataloader(
            train_path, self.tokenizer,
            batch_size=self.config.get("batch_size", 4),
            max_seq_len=self.config.get("max_seq_len", 1024),
            shuffle=True
        )

        eval_loader = None
        if eval_path:
            eval_loader, eval_dataset = create_dataloader(
                eval_path, self.tokenizer,
                batch_size=self.config.get("batch_size", 4),
                max_seq_len=self.config.get("max_seq_len", 1024),
                shuffle=False
            )
            print(f"[Armonia] Eval samples: {len(eval_dataset)}")

        print(f"[Armonia] Training samples: {len(train_dataset)}")
        print(f"[Armonia] Model parameters: {self.model.count_parameters() / 1e6:.2f}M")
        print(f"[Armonia] Device: {self.model.device}")

        num_epochs = self.config.get("num_epochs", 10)
        log_interval = self.config.get("log_interval", 10)
        save_interval = self.config.get("save_interval", 500)
        eval_interval = self.config.get("eval_interval", 500)
        max_grad_norm = self.config.get("max_grad_norm", 1.0)
        gradient_accumulation_steps = self.config.get("gradient_accumulation_steps", 1)

        for epoch in range(num_epochs):
            print(f"\n=== Epoch {epoch + 1}/{num_epochs} ===")
            self.model.train()
            epoch_loss = 0.0
            num_batches = 0
            start_time = time.time()
            step_start = start_time

            for batch_idx, (input_ids, labels, attention_mask) in enumerate(train_loader):
                input_ids = input_ids.to(self.model.device)
                labels = labels.to(self.model.device)
                attention_mask = attention_mask.to(self.model.device)

                logits = self.model(input_ids, attention_mask)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                    ignore_index=-100
                )
                loss = loss / gradient_accumulation_steps
                loss.backward()

                if (batch_idx + 1) % gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    self.global_step += 1

                epoch_loss += loss.item() * gradient_accumulation_steps
                num_batches += 1

                if self.global_step % log_interval == 0 and self.global_step > 0:
                    step_time = time.time() - step_start
                    lr = self.optimizer.get_lr()
                    print(f"[Step {self.global_step}] Loss: {loss.item() * gradient_accumulation_steps:.4f} | "
                          f"LR: {lr:.2e} | {1.0/step_time:.1f} steps/s")
                    step_start = time.time()

                if self.global_step % eval_interval == 0 and self.global_step > 0 and eval_loader:
                    eval_loss = self._evaluate(eval_loader)
                    print(f"[Eval] Step {self.global_step} | Val Loss: {eval_loss:.4f}")
                    if eval_loss < self.best_loss:
                        self.best_loss = eval_loss
                        self._save_checkpoint(f"{self.output_dir}/checkpoints/best.pt")
                    self.model.train()

                if self.global_step % save_interval == 0 and self.global_step > 0:
                    self._save_checkpoint(
                        f"{self.output_dir}/checkpoints/step_{self.global_step}.pt")

            epoch_time = time.time() - start_time
            avg_loss = epoch_loss / max(num_batches, 1)
            print(f"[Epoch {epoch + 1}] Avg Loss: {avg_loss:.4f} | Time: {epoch_time:.1f}s")

            if eval_loader:
                eval_loss = self._evaluate(eval_loader)
                print(f"[Epoch {epoch + 1}] Eval Loss: {eval_loss:.4f}")
                if eval_loss < self.best_loss:
                    self.best_loss = eval_loss
                    self._save_checkpoint(f"{self.output_dir}/checkpoints/best.pt")

        self._save_checkpoint(f"{self.output_dir}/checkpoints/final.pt")
        print(f"\n[Armonia] Training complete!")
        print(f"[Armonia] Best loss: {self.best_loss:.4f}")

    def _evaluate(self, eval_loader):
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        with torch.no_grad():
            for input_ids, labels, attention_mask in eval_loader:
                input_ids = input_ids.to(self.model.device)
                labels = labels.to(self.model.device)
                attention_mask = attention_mask.to(self.model.device)
                logits = self.model(input_ids, attention_mask)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    labels.view(-1),
                    ignore_index=-100
                )
                total_loss += loss.item()
                num_batches += 1
        return total_loss / max(num_batches, 1)

    def _save_checkpoint(self, path):
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "best_loss": self.best_loss,
            "config": self.config,
        }, path)
        print(f"[Checkpoint] Saved to {path}")

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.model.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.global_step = checkpoint.get("global_step", 0)
        self.best_loss = checkpoint.get("best_loss", float("inf"))
        print(f"[Checkpoint] Loaded from {path} (step {self.global_step})")
