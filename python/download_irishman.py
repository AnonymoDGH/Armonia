"""Download ABC dataset from HuggingFace parquet files."""
import requests
import pyarrow.parquet as pq
import io
import numpy as np
import os
import pickle
from collections import Counter

def download_parquet(url):
    resp = requests.get(url, timeout=300)
    resp.raise_for_status()
    return pq.read_table(io.BytesIO(resp.content))

def build_vocab(texts, vocab_size=256):
    counter = Counter()
    for t in texts:
        counter.update(str(t))
    specials = {'<PAD>': 0, '<BOS>': 1, '<EOS>': 2, '<UNK>': 3}
    common = [c for c, _ in counter.most_common(vocab_size - len(specials))]
    stoi = {t: i for i, t in enumerate(specials.keys())}
    for c in common:
        stoi[c] = len(stoi)
    return stoi, {v: k for k, v in stoi.items()}

def encode(text, stoi, max_len=512):
    tokens = [stoi['<BOS>']]
    for c in str(text)[:max_len-2]:
        tokens.append(stoi.get(c, stoi['<UNK>']))
    tokens.append(stoi['<EOS>'])
    return tokens

def main():
    parquet_url = "https://huggingface.co/api/datasets/sander-wood/irishman/parquet/default/train/0.parquet"
    print(f"Downloading parquet from {parquet_url} ...")
    table = download_parquet(parquet_url)
    print(f"Loaded {table.num_rows} rows")
    print(f"Columns: {table.column_names}")

    # Find the text column
    text_col = None
    for col in table.column_names:
        sample = table.column(col)[0].as_py()
        print(f"  Column '{col}': sample = {str(sample)[:100]}")
        if isinstance(sample, str) and len(str(sample)) > 20:
            if text_col is None:
                text_col = col

    if text_col is None:
        print("ERROR: no text column found!")
        return

    texts = table.column(text_col).to_pylist()
    print(f"\nUsing column '{text_col}' with {len(texts)} texts")
    print(f"Sample text:\n{str(texts[0])[:300]}")

    # Use subset for fast iteration
    subset = texts  # use all
    print(f"Building vocabulary from {len(subset)} texts...")
    stoi, itos = build_vocab(subset, vocab_size=256)
    print(f"  Vocab size: {len(stoi)}")

    print("Encoding sequences...")
    max_len = 256
    sequences = [encode(t, stoi, max_len) for t in subset]

    # Save
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "tokenizer.pkl"), "wb") as f:
        pickle.dump({"stoi": stoi, "itos": itos}, f)
    print(f"  Tokenizer saved")

    all_ids = []
    seq_lens = []
    for seq in sequences:
        seq_lens.append(len(seq))
        all_ids.extend(seq)

    np_seq_lens = np.array(seq_lens, dtype=np.int32)
    np_all_ids = np.array(all_ids, dtype=np.int32)

    with open(os.path.join(out_dir, "sequences.bin"), "wb") as f:
        header = np.array([len(sequences)], dtype=np.int32)
        header.tofile(f)
        np_seq_lens.tofile(f)
        np_all_ids.tofile(f)

    print(f"Saved {len(sequences)} sequences:")
    print(f"  Total tokens: {len(all_ids)}")
    print(f"  Avg length: {np.mean(seq_lens):.1f}")
    print(f"  Max length: {max(seq_lens)}")
    
    # Show first 3 encodes
    print("\nFirst 3 sequences:")
    for i in range(min(3, len(sequences))):
        print(f"  Seq {i}: len={seq_lens[i]}, ids={sequences[i][:15]}...")
    print(f"\nDone! Ready for C++ training.")

if __name__ == "__main__":
    main()
