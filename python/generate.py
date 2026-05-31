#!/usr/bin/env python3
"""Armonia - Generate sheet music from text prompts."""
import sys
import os
import argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "armonia"))

import torch
from armonia.model.model import ArmoniaModel, ModelConfig
from armonia.model.tokenizer import ABCTokenizer
from armonia.inference.generator import Generator


def main():
    parser = argparse.ArgumentParser(description="Armonia - AI Sheet Music Generator")
    parser.add_argument("-m", "--model", default="output/checkpoints/best.pt",
                        help="Path to model checkpoint")
    parser.add_argument("-t", "--tokenizer", default="output/tokenizer.json",
                        help="Path to tokenizer file")
    parser.add_argument("-p", "--prompt", default="",
                        help="Text prompt for generation")
    parser.add_argument("--model-size", default="small",
                        choices=["small", "medium", "large"],
                        help="Model size (must match checkpoint)")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Sampling temperature (0.0-2.0)")
    parser.add_argument("--top-k", type=int, default=40,
                        help="Top-k filtering")
    parser.add_argument("--top-p", type=float, default=0.9,
                        help="Top-p (nucleus) filtering")
    parser.add_argument("--max-tokens", type=int, default=512,
                        help="Maximum tokens to generate")
    parser.add_argument("-o", "--output", default="",
                        help="Output file path")

    args = parser.parse_args()

    print(r"""
    ╔═══════════════════════════════════════════╗
    ║     Armonia - Sheet Music Generator        ║
    ╚═══════════════════════════════════════════╝
    """)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Armonia] Device: {device}")

    print("[Armonia] Loading tokenizer...")
    tokenizer = ABCTokenizer()
    tokenizer.load(args.tokenizer)
    print(f"[Armonia] Vocab size: {tokenizer.vocab_size}")

    print(f"[Armonia] Creating model ({args.model_size})...")
    config = ModelConfig(args.model_size)
    config.vocab_size = tokenizer.vocab_size
    model = ArmoniaModel(config)

    if os.path.exists(args.model):
        print(f"[Armonia] Loading checkpoint: {args.model}")
        checkpoint = torch.load(args.model, map_location=device)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        print(f"[Armonia] Model parameters: {model.count_parameters() / 1e6:.2f}M")
    else:
        print(f"[Armonia] Warning: Checkpoint not found, using random weights")

    model = model.to(device)
    generator = Generator(model, tokenizer)

    prompt = args.prompt
    if not prompt:
        prompt = input("Enter your musical prompt: ")

    if not prompt:
        prompt = "X:1\nT:AI Composition\nM:4/4\nL:1/8\nK:C\n|: "

    print(f"\n[Armonia] Generating from: {prompt[:60]}...")

    abc_text, info = generator.generate(
        prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )

    print(f"\n{'='*60}")
    print(f"Generated ({info['time_ms']:.0f}ms, {info['tokens']} tokens):")
    print(f"{'='*60}")
    print(abc_text)
    print(f"{'='*60}")

    if args.output:
        with open(args.output, "w") as f:
            f.write(abc_text)
        print(f"[Armonia] Saved to: {args.output}")


if __name__ == "__main__":
    main()
