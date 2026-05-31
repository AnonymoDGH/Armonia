"""Inspect IrishMAN dataset structure."""
import datasets

ds = datasets.load_dataset("sander-wood/irishman", split="train", streaming=True)

# Check first sample structure
for i, sample in enumerate(ds):
    print(f"Sample {i}:")
    print(f"  Type: {type(sample)}")
    print(f"  Keys: {list(sample.keys())}")
    print(f"  Sample keys and types:")
    for k, v in sample.items():
        print(f"    {k}: {type(v).__name__} = {str(v)[:100]}")
    if i >= 0:
        break

# Check what the text fields look like
ds2 = datasets.load_dataset("sander-wood/irishman", split="train", streaming=True)
for i, sample in enumerate(ds2):
    print(f"\nFull sample {i}:")
    print(sample)
    if i >= 0:
        break
