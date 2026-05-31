# Armonia - AI Music Generation System

An AI-powered music generation system that creates melodies from natural language descriptions. Trained on 214,000+ real sheet music pieces from the IrishMAN dataset.

## What it does

Describe music in plain text, and Armonia generates it:

```
python text_to_music.py "golden hour piano arpegios en Mi bemol mayor, dreamy y romántica"
python text_to_music.py "un jig irlandés alegre en Sol mayor"
python text_to_music.py "una balada triste en La menor lenta"
python text_to_music.py "música épica para una batalla, rápido y dramático en Do menor"
```

Output: WAV audio + MIDI file + ABC notation

## Features

- **Text-to-Music**: Generate music from natural language prompts (Spanish/English)
- **Multiple genres**: Jig, reel, waltz, ballad, cinematic, golden hour, jazz, rock, pop, classical, folk, tango
- **Key/Scale detection**: Supports all major/minor keys, plus Dorian, Mixolydian, Pentatonic, Blues
- **Mood control**: Happy, sad, epic, calm, dark, energetic, romantic, scary, dreamy, funny
- **Tempo control**: From Largo (50 BPM) to Presto (170 BPM), or specify exact BPM
- **Output formats**: WAV audio, MIDI, ABC notation

## Architecture

### C++ Transformer Model (Armonia)
- **550K parameters** (128 hidden, 2 layers, 2 heads)
- Trained on **214,122 real sheet music pieces** from IrishMAN dataset
- Loss: 4.66 → 1.28 (2000 training steps, 61 seconds on CPU)
- Custom autograd engine built on Eigen
- AdamW optimizer with cosine LR schedule + gradient clipping

### Python Text-to-Music Engine
- Natural language parser (Spanish + English)
- Melody generator with mood/genre-specific phrase fragments
- ADSR envelope synthesis with harmonic richness
- ABC notation export

## Project Structure

```
armonia/
├── src-cpp/                    # C++ transformer model
│   ├── core/
│   │   ├── tensor.h           # Autograd tensor operations
│   │   ├── layers.h           # Linear, LayerNorm, Embedding
│   │   └── attention.h        # MultiHeadAttention, Transformer, ArmoniaModel
│   ├── training/
│   │   └── trainer.h          # AdamW optimizer, Dataset loader, Training loop
│   ├── train.cpp              # Main entry point
│   └── Makefile
├── python/
│   ├── text_to_music.py       # Text-to-music system
│   ├── download_irishman.py   # Dataset downloader
│   ├── gen_wav.py             # WAV audio generator
│   └── render_abc.py          # ABC to sheet music renderer
├── data/
│   ├── sequences.bin          # Tokenized training data
│   ├── tokenizer.pkl          # Vocabulary mapping
│   └── vocab.bin              # Binary vocabulary for C++
├── eigen/                     # Eigen 3.4 (header-only linear algebra)
└── README.md
```

## Quick Start

### 1. Download training data

```bash
pip install datasets pyarrow
python python/download_irishman.py
```

### 2. Train the model (optional - pre-trained not included)

```bash
cd src-cpp
make
./armonia_train.exe
```

### 3. Generate music

```bash
python python/text_to_music.py "tu descripción aquí"
```

Output files:
- `output.wav` - Audio file
- `output.mid` - MIDI file
- `output.abc` - ABC notation

## Supported Prompts

### Keys (Spanish / English)
- Do / C, Re / D, Mi / E, Fa / F, Sol / G, La / A, Si / B
- With accidentals: Mi bemol / Eb, La bemol / Ab, Si bemol / Bb, etc.

### Moods
- `alegre` / `happy` - Bright, uplifting melodies
- `triste` / `sad` - Melancholic, emotional
- `épico` / `epic` - Dramatic, powerful
- `calma` / `calm` - Peaceful, serene
- `oscuro` / `dark` - Mysterious, somber
- `romántico` / `romantic` - Lyrical, flowing
- `tr梦幻` / `dreamy` - Ethereal, floating

### Genres
- `jig` / `reel` - Irish traditional (6/8, 4/4)
- `vals` / `waltz` - Waltz time (3/4)
- `balada` / `ballad` - Slow, emotional
- `golden hour` - Cinematic piano arpeggios
- `cinematic` - Film score style
- `jazz`, `rock`, `pop`, `classical`, `folk`, `tango`

### Tempo
- `lento` / `slow` - ~60-70 BPM
- `andante` - ~80 BPM
- `moderado` / `medium` - ~100-110 BPM
- `rápido` / `fast` - ~140+ BPM
- Or specify: `120 bpm`

## Example Prompts

```bash
# Irish jig
python python/text_to_music.py "un jig irlandés alegre en Sol mayor"

# Sad ballad
python python/text_to_music.py "una balada triste en La menor lenta"

# Epic battle music
python python/text_to_music.py "música épica para una batalla, rápido y dramático en Do menor"

# Golden Hour style
python python/text_to_music.py "golden hour piano arpegios en Mi bemol mayor, dreamy y romántica"

# Dark mysterious
python python/text_to_music.py "música oscura y misteriosa en Re menor, lento"

# Energetic pop
python python/text_to_music.py "pop energético en Fa mayor, rápido y alegre"
```

## Training Details

- **Dataset**: IrishMAN (214,122 Irish traditional tunes in ABC notation)
- **Tokenizer**: Character-level with 99 tokens
- **Model**: Transformer decoder, 2 layers, 128 hidden, 2 heads
- **Optimizer**: AdamW (lr=3e-4, wd=0.01, cosine schedule with warmup)
- **Training**: 2000 steps, batch_size=1, ctx=64, ~60 seconds on CPU
- **Hardware**: Intel i5-6200U (no GPU required)

## Technical Highlights

- **Zero external ML dependencies** for the C++ model (custom autograd on Eigen)
- **Real dataset**: Trained on actual sheet music, not synthetic data
- **Fast training**: 60 seconds to learn basic music structure
- **Multi-format output**: WAV, MIDI, ABC from a single prompt
- **Bilingual**: Spanish and English natural language parsing

## License

MIT

## Acknowledgments

- [IrishMAN Dataset](https://huggingface.co/datasets/sander-wood/irishman) - 216K Irish tunes
- [ABC Notation](https://abcnotation.com/) - Text-based music notation
- [Eigen](https://eigen.tuxfamily.org/) - C++ linear algebra library
