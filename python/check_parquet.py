"""Download ABC dataset using parquet files from HuggingFace."""
import requests
import json
import os

# Try to get parquet URLs for IrishMAN
url = "https://huggingface.co/api/datasets/sander-wood/irishman/parquet"
resp = requests.get(url, timeout=30)
if resp.status_code == 200:
    print("Parquet files found for IrishMAN:")
    data = resp.json()
    print(json.dumps(data, indent=2)[:2000])
else:
    print(f"No parquet: {resp.status_code}")
    print(resp.text[:500])

# Also try music_abc_notation
url2 = "https://huggingface.co/api/datasets/Seeker38/music_abc_notation/parquet"
resp2 = requests.get(url2, timeout=30)
if resp2.status_code == 200:
    print("\nParquet files for music_abc_notation:")
    data2 = resp2.json()
    print(json.dumps(data2, indent=2)[:2000])
else:
    print(f"\nNo parquet for music_abc: {resp2.status_code}")
