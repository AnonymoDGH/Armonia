"""Save vocab as binary for C++."""
import pickle, struct, os

path = os.path.join(os.path.dirname(__file__), "..", "data", "tokenizer.pkl")
with open(path, "rb") as f:
    d = pickle.load(f)
itos = d["itos"]

out_path = os.path.join(os.path.dirname(__file__), "..", "data", "vocab.bin")
with open(out_path, "wb") as f:
    # format: [num_entries:u32] [len:u32 data:bytes]*
    f.write(struct.pack("I", len(itos)))
    for i in range(len(itos)):
        s = itos[i].encode("utf-8")
        f.write(struct.pack("I", len(s)))
        f.write(s)
print(f"Saved {len(itos)} entries to vocab.bin")
for i in range(min(10, len(itos))):
    print(f"  {i}: {repr(itos[i])}")
