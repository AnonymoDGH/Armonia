#!/usr/bin/env python3
"""Armonia - Training script for AI sheet music generation."""
import sys
import os
import json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "armonia"))

import torch
from armonia.model.model import ArmoniaModel, ModelConfig
from armonia.model.tokenizer import ABCTokenizer
from armonia.training.trainer import Trainer
from armonia.inference.generator import Generator


def create_synthetic_data(path, num_samples=100, max_len=128):
    """Create synthetic ABC-like data for testing."""
    samples = []
    templates = [
        "X:1\nT:Melody\nC:Composer\nM:4/4\nL:1/8\nK:C\n|: CDEF GABc | defg abcd | efga bcde | fgab cdef |]",
        "X:1\nT:Waltz\nC:Composer\nM:3/4\nL:1/8\nK:G\n|: GAB cde | def g2f | efg abc | Bcd e2d |]",
        "X:1\nT:Study\nC:Composer\nM:6/8\nL:1/8\nK:D\n|: DEF FGA | Bcd efg | agf edc | BAG FED |]",
        "X:1\nT:Etude\nC:Composer\nM:2/4\nL:1/16\nK:Am\n|: A2B2 c2d2 | e2f2 g2a2 | bagf edcb | A2G2 F2E2 |]",
        "X:1\nT:Sonata\nC:Composer\nM:4/4\nL:1/8\nK:F\n|: FGAB cdef | gagf edcB | A2F2 G2E2 | F4 z4 |]",
    ]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for i in range(num_samples):
            idx = i % len(templates)
            line = templates[idx].replace("Composer", f"AI-{i % 5}")
            f.write(line + "\n")
    print(f"[Data] Created {num_samples} samples at {path}")


def main():
    config = {
        "model_size": "small",
        "batch_size": 2,
        "num_epochs": 5,
        "learning_rate": 3e-4,
        "warmup_steps": 10,
        "total_steps": 500,
        "max_seq_len": 256,
        "output_dir": "output",
        "log_interval": 5,
        "save_interval": 50,
        "eval_interval": 25,
        "gradient_accumulation_steps": 1,
        "max_grad_norm": 1.0,
        "weight_decay": 0.01,
    }

    print(r"""
    ╔═══════════════════════════════════════════╗
    ║         Armonia - Training Pipeline        ║
    ║     AI Sheet Music Generation Engine       ║
    ╚═══════════════════════════════════════════╝
    """)

    print(f"[Armonia] Using device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"[Armonia] PyTorch version: {torch.__version__}")

    print("[Armonia] Initializing tokenizer...")
    tokenizer = ABCTokenizer(vocab_size=2000, max_seq_len=256)
    tokenizer.build_vocab(templates := [
        "X:1\nT:Melody\nM:4/4\nL:1/8\nK:C\n|: CDEF GABc |]",
        "X:1\nT:Waltz\nM:3/4\nL:1/8\nK:G\n|: GAB cde |]",
        "X:1\nT:Etude\nM:6/8\nL:1/8\nK:D\n|: DEF FGA |]",
    ], vocab_size=2000)
    tokenizer.save("output/tokenizer.json")
    print(f"[Armonia] Vocab size: {tokenizer.vocab_size}")

    train_path = "data/train.jsonl"
    eval_path = "data/eval.jsonl"
    print(f"[Armonia] Creating synthetic training data...")
    create_synthetic_data(train_path, num_samples=100)
    create_synthetic_data(eval_path, num_samples=20)

    print(f"\n[Armonia] Creating model (small: 12 layers, 768d, 12 heads)...")
    model_config = ModelConfig("small")
    model_config.vocab_size = tokenizer.vocab_size
    model = ArmoniaModel(model_config)
    print(f"[Armonia] Model parameters: {model.count_parameters():,} ({model.count_parameters()/1e6:.2f}M)")

    print(f"\n[Armonia] Starting training...")
    trainer = Trainer(model, tokenizer, config)
    trainer.train(train_path, eval_path)

    print(f"\n[Armonia] Testing generation...")
    generator = Generator(model, tokenizer)
    test_prompts = [
        "X:1\nT:AI Generated\nM:4/4\nL:1/8\nK:C\n|: ",
        "X:1\nT:Waltz in C\nM:3/4\nL:1/8\nK:C\n|: ",
    ]
    for prompt in test_prompts:
        abc, info = generator.generate(prompt, max_new_tokens=64, temperature=0.9)
        print(f"\nPrompt: {prompt[:40]}...")
        print(f"Generated ({info['time_ms']:.0f}ms, {info['tokens']} tokens):")
        print(abc[:200])

    print(f"\n[Armonia] Training complete! Checkpoints saved to: output/checkpoints/")
    print(f"[Armonia] Tokenizer saved to: output/tokenizer.json")


if __name__ == "__main__":
    main()
