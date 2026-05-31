"""Show vocabulary mapping from the tokenizer."""
import pickle
import numpy as np
import os

path = os.path.join(os.path.dirname(__file__), "..", "data", "tokenizer.pkl")
with open(path, "rb") as f:
    data = pickle.load(f)

stoi = data["stoi"]
itos = data["itos"]

print("Vocabulary mapping (stoi):")
for char, idx in sorted(stoi.items(), key=lambda x: x[1]):
    print(f"  {idx}: '{char}'")

print(f"\nItos sample (first 20):")
for i in range(min(100, len(itos))):
    print(f"  {i}: '{itos[i]}'")
