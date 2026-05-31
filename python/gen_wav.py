"""Generate WAV audio directly from notes - no MIDI dependency needed."""
import struct
import math
import os

SAMPLE_RATE = 44100
BPM = 120
BEAT = 60.0 / BPM  # seconds per beat

# Note frequencies (Hz)
NOTES = {
    'C3': 130.81, 'D3': 146.83, 'E3': 164.81, 'F3': 174.61, 'G3': 196.00, 'A3': 220.00, 'B3': 246.94,
    'C4': 261.63, 'D4': 293.66, 'E4': 329.63, 'F4': 349.23, 'G4': 392.00, 'A4': 440.00, 'B4': 493.88,
    'C5': 523.25, 'D5': 587.33, 'E5': 659.25, 'F5': 698.46, 'G5': 783.99, 'A5': 880.00,
}

def note_to_freq(name):
    """Convert note name to frequency. Supports sharps (#) and flats (b)."""
    if name == 'R' or name == 'z':
        return 0
    return NOTES.get(name, 440)

def generate_tone(freq, duration, volume=0.3):
    """Generate a sine wave tone with envelope."""
    n_samples = int(SAMPLE_RATE * duration)
    samples = []
    for i in range(n_samples):
        t = i / SAMPLE_RATE
        # Envelope: attack, sustain, release
        env = 1.0
        attack = 0.05
        release = 0.1
        if t < attack:
            env = t / attack
        elif t > duration - release:
            env = (duration - t) / release
        # Main tone + slight harmonic
        if freq > 0:
            val = math.sin(2 * math.pi * freq * t) * 0.7
            val += math.sin(2 * math.pi * freq * 2 * t) * 0.15  # harmonic
            val += math.sin(2 * math.pi * freq * 3 * t) * 0.05  # harmonic
            val *= env * volume
        else:
            val = 0
        samples.append(int(max(-32767, min(32767, val * 32767))))
    return samples

# Melody from the generated Armonia model (cleaned up)
# Format: (note, duration_in_beats)
melody = [
    # Intro - Celtic jig pattern in A Dorian
    ('A4', 1.5), ('E5', 0.5), ('B4', 1.0), ('A4', 1.0),
    ('C5', 1.0), ('A4', 0.5), ('E4', 1.5), ('R', 1.0),
    
    ('A4', 0.5), ('B4', 0.5), ('A4', 0.5), ('D5', 1.0), 
    ('E4', 1.5), ('R', 1.0),
    
    ('F5', 1.0), ('A4', 0.5), ('B4', 1.5), ('R', 1.0),
    
    # Main theme
    ('E5', 0.5), ('B4', 0.5), ('C5', 0.5), ('B4', 1.0), 
    ('C5', 0.5), ('E5', 0.5),
    
    ('D5', 1.0), ('A4', 0.5), ('E4', 0.5), ('C4', 1.0), ('G4', 1.0),
    
    ('F4', 1.0), ('E4', 1.0), ('E4', 0.5), ('F4', 0.5), 
    ('E4', 2.0),
    
    # Bridge
    ('B4', 2.0), ('D5', 0.5), ('G4', 0.5), ('C5', 0.5), ('B4', 0.5),
    
    ('C5', 1.0), ('B4', 0.5), ('B4', 0.5), ('D5', 1.0), ('B4', 0.5),
    
    # Resolution
    ('C5', 0.5), ('C5', 0.5), ('C5', 0.5), ('F5', 0.5), ('A4', 0.5),
    
    ('C5', 0.5), ('G4', 0.5), ('F4', 0.5), ('E4', 0.5), ('B4', 0.5),
    
    ('E4', 0.5), ('B4', 0.5), ('C5', 0.5), ('A4', 1.5), ('G4', 0.5),
    
    # Ending
    ('A4', 0.5), ('B4', 0.5), ('F4', 1.5), ('A4', 0.5), ('B4', 0.5),
    ('B4', 1.0), ('G4', 0.5), ('A4', 0.5), ('B4', 0.5), ('D5', 0.5),
    ('A4', 2.0), ('B4', 1.0), ('F4', 2.0),
    
    # Final note
    ('A4', 4.0),
]

print("Generating audio samples...")
all_samples = []

# Add a short silence at start
all_samples.extend([0] * int(SAMPLE_RATE * 0.3))

for pitch, dur_beats in melody:
    duration = dur_beats * BEAT
    freq = note_to_freq(pitch)
    tone = generate_tone(freq, duration, volume=0.4)
    all_samples.extend(tone)

# Add silence at end
all_samples.extend([0] * int(SAMPLE_RATE * 0.5))

total_samples = len(all_samples)
duration_sec = total_samples / SAMPLE_RATE
print(f"  Total: {total_samples} samples, {duration_sec:.1f} seconds")

# Write WAV file
wav_path = os.path.join(os.path.dirname(__file__), "..", "generated.wav")
with open(wav_path, 'wb') as f:
    # WAV header
    data_size = total_samples * 2  # 16-bit = 2 bytes per sample
    f.write(b'RIFF')
    f.write(struct.pack('<I', 36 + data_size))
    f.write(b'WAVE')
    f.write(b'fmt ')
    f.write(struct.pack('<IHHIIHH', 16, 1, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16))
    f.write(b'data')
    f.write(struct.pack('<I', data_size))
    # Audio data
    for s in all_samples:
        f.write(struct.pack('<h', s))

print(f"Saved WAV: {wav_path}")
print(f"Duration: {duration_sec:.1f} seconds")
print("Playing...")

# Play with Windows default player
os.startfile(wav_path)
