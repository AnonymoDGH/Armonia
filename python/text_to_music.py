"""
Armonia Text-to-Music System
Generates music from natural language descriptions.
"""
import math
import random
import struct
import os
import re

SAMPLE_RATE = 44100

# ─── NOTE FREQUENCIES ───
def note_freq(name):
    """Convert note name to Hz. E.g. 'A4' = 440Hz, 'C#5' = 554.37Hz"""
    if name in ('R', 'z', ''): return 0
    notes = {'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}
    m = re.match(r'([A-G])(#|b)?(\d)', name)
    if not m: return 0
    note, acc, octave = m.group(1), m.group(2), int(m.group(3))
    semitone = notes[note]
    if acc == '#': semitone += 1
    elif acc == 'b': semitone -= 1
    return 440.0 * (2 ** ((semitone - 9 + (octave - 4) * 12) / 12.0))

# ─── SCALES ───
SCALES = {
    'major':        [0, 2, 4, 5, 7, 9, 11],
    'minor':        [0, 2, 3, 5, 7, 8, 10],
    'dorian':       [0, 2, 3, 5, 7, 9, 10],
    'mixolydian':   [0, 2, 4, 5, 7, 9, 10],
    'pentatonic':   [0, 2, 4, 7, 9],
    'blues':        [0, 3, 5, 6, 7, 10],
    'harmonic_minor':[0, 2, 3, 5, 7, 8, 11],
}

ROOT_SEMITONES = {'C':0,'C#':1,'Db':1,'D':2,'D#':3,'Eb':3,'E':4,'F':5,'F#':6,
                  'Gb':6,'G':7,'G#':8,'Ab':8,'A':9,'A#':10,'Bb':10,'B':11}

def scale_notes(root, scale_name, octave=4):
    """Get note names for a scale."""
    root_semi = ROOT_SEMITONES.get(root, 0)
    scale = SCALES.get(scale_name, SCALES['major'])
    notes = []
    for s in scale:
        semi = (root_semi + s) % 12
        oct = octave + (root_semi + s) // 12
        for name, val in ROOT_SEMITONES.items():
            if val == semi and len(name) == 1:
                notes.append(f"{name}{oct}")
                break
    return notes

# ─── TEXT PARSER ───
def parse_prompt(text):
    """Parse natural language music prompt into parameters."""
    t = text.lower().strip()
    params = {
        'root': 'C', 'scale': 'major', 'tempo': 120,
        'mood': 'neutral', 'genre': 'melody', 'time_sig': '4/4',
        'octave': 4, 'density': 'medium', 'dynamics': 'mf'
    }

    # Key detection
    key_map = {
        'c major': ('C','major'), 'a minor': ('A','minor'),
        'g major': ('G','major'), 'e minor': ('E','minor'),
        'd major': ('D','major'), 'b minor': ('B','minor'),
        'f major': ('F','major'), 'd minor': ('D','minor'),
        'bb major': ('Bb','major'), 'g minor': ('G','minor'),
        'eb major': ('Eb','major'), 'c minor': ('C','minor'),
        'a major': ('A','major'), 'f# minor': ('F#','minor'),
        'e major': ('E','major'), 'c# minor': ('C#','minor'),
        'b major': ('B','major'), 'g# minor': ('G#','minor'),
        'dorian': (None, 'dorian'), 'mixolydian': (None, 'mixolydian'),
        'pentatonic': (None, 'pentatonic'), 'blues': (None, 'blues'),
    }
    for name, (root, scale) in key_map.items():
        if name in t:
            if root: params['root'] = root
            params['scale'] = scale
            break

    # Spanish note names with accidentals (check these first)
    spanish_accidentals = {
        'mi bemol':'Eb','la bemol':'Ab','si bemol':'Bb','re bemol':'Db','sol bemol':'Gb',
        'do sostenido':'C#','re sostenido':'D#','fa sostenido':'F#','sol sostenido':'G#','la sostenido':'A#',
    }
    for es, en in spanish_accidentals.items():
        if es in t:
            params['root'] = en
            break
    else:
        # Simple Spanish note names (use word boundaries)
        spanish_notes = {'sol':'G','si':'B','ti':'B','do':'C','re':'D','mi':'E','fa':'F','la':'A'}
        for es, en in spanish_notes.items():
            if re.search(r'\b' + es + r'\b', t):
                params['root'] = en
                break
    # Spanish scale names
    if 'mayor' in t: params['scale'] = 'major'
    if 'menor' in t: params['scale'] = 'minor'
    for scale_name in SCALES:
        if scale_name in t and params['scale'] == 'major':
            params['scale'] = scale_name

    # Tempo
    tempo_words = {
        'largo': 50, 'adagio': 65, 'andante': 80, 'moderato': 100,
        'allegretto': 115, 'allegro': 130, 'vivace': 150, 'presto': 170,
        'rapido': 160, 'rápido': 160, 'lento': 60, 'rápida': 160,
    }
    for word, bpm in tempo_words.items():
        if word in t:
            params['tempo'] = bpm
            break
    # Numeric tempo
    m = re.search(r'(\d+)\s*(?:bpm|temps|pasos)', t)
    if m: params['tempo'] = int(m.group(1))
    if 'lent' in t or 'slow' in t: params['tempo'] = 70
    if 'fast' in t or 'rápid' in t or 'rapido' in t: params['tempo'] = 140
    if 'medium' in t or 'normal' in t or 'moderad' in t: params['tempo'] = 110

    # Mood
    mood_words = {
        'happy': 'happy', 'alegre': 'happy', 'joyful': 'happy', 'feliz': 'happy',
        'sad': 'sad', 'triste': 'sad', 'melancol': 'sad', 'mournful': 'sad',
        'epic': 'epic', 'épico': 'epic', 'heroic': 'epic', 'grand': 'epic',
        'calm': 'calm', 'calma': 'calm', 'tranquil': 'calm', 'peaceful': 'calm',
        'dark': 'dark', 'oscuro': 'dark', 'mysterious': 'dark', 'somber': 'dark',
        'energetic': 'energetic', 'energétic': 'energetic', 'intense': 'energetic',
        'dramatic': 'epic', 'dramático': 'epic', 'battle': 'epic', 'batalla': 'epic',
        'romantic': 'romantic', 'romántic': 'romantic', 'love': 'romantic',
        'scary': 'scary', 'terror': 'scary', 'horror': 'scary', 'miedo': 'scary',
        'dreamy': 'dreamy', 'soñador': 'dreamy', 'ethereal': 'dreamy',
        'funny': 'funny', 'gracioso': 'funny', 'playful': 'funny',
        'golden hour': 'golden_hour', 'cinematic': 'cinematic', 'cinematográfica': 'cinematic',
        'arpegio': 'golden_hour', 'arpegios': 'golden_hour', 'piano': 'cinematic',
    }
    for word, mood in mood_words.items():
        if word in t:
            params['mood'] = mood
            break

    # Genre
    genre_words = {
        'jig': 'jig', 'jiga': 'jig',
        'reel': 'reel', 'rápido': 'reel',
        'waltz': 'waltz', 'vals': 'waltz',
        'ballad': 'ballad', 'balada': 'ballad',
        'march': 'march', 'marcha': 'march',
        'lullaby': 'lullaby', 'canción de cuna': 'lullaby',
        'rock': 'rock', 'pop': 'pop', 'jazz': 'jazz',
        'classical': 'classical', 'clásica': 'classical',
        'folk': 'folk', 'tradicional': 'folk',
        'irish': 'jig', 'irlandés': 'jig', 'celtic': 'jig', 'celta': 'jig',
        'tango': 'tango', 'samba': 'samba', 'bossa': 'bossa',
        'golden hour': 'golden_hour', 'cinematic': 'cinematic', 'cinematográfica': 'cinematic',
        'piano': 'cinematic', 'arpegio': 'golden_hour', 'arpegios': 'golden_hour',
    }
    for word, genre in genre_words.items():
        if word in t:
            params['genre'] = genre
            break

    # Time signature and tempo adjustments for genre
    if params['genre'] == 'waltz': params['time_sig'] = '3/4'
    elif params['genre'] == 'jig': params['time_sig'] = '6/8'
    elif params['genre'] == 'reel': params['time_sig'] = '4/4'
    elif params['genre'] == 'march': params['time_sig'] = '2/4'
    elif params['genre'] == 'golden_hour': 
        params['time_sig'] = '4/4'
        if params['tempo'] >= 120: params['tempo'] = 85  # slower for dreamy arpeggios
    elif params['genre'] == 'cinematic':
        params['time_sig'] = '4/4'
        if params['tempo'] >= 120: params['tempo'] = 100
    elif '3/4' in t or 'tres' in t or 'waltz' in t: params['time_sig'] = '3/4'
    elif '6/8' in t or 'jig' in t: params['time_sig'] = '6/8'
    elif '4/4' in t or 'common' in t: params['time_sig'] = '4/4'

    # Density
    if 'simple' in t or 'simpl' in t: params['density'] = 'sparse'
    if 'complex' in t or 'complicad' in t: params['density'] = 'dense'
    if 'thick' in t or 'denso' in t: params['density'] = 'dense'

    return params

# ─── MELODY GENERATOR ───
def generate_melody(params, num_bars=8):
    """Generate a melody based on parsed parameters."""
    random.seed()  # truly random each time

    root = params['root']
    scale_name = params['scale']
    tempo = params['tempo']
    mood = params['mood']
    genre = params['genre']
    time_sig = params['time_sig']
    octave = params['octave']
    density = params['density']

    # Determine beats per bar
    if time_sig == '3/4': beats_per_bar = 3
    elif time_sig == '6/8': beats_per_bar = 6  # counted as 2 dotted quarters
    elif time_sig == '2/4': beats_per_bar = 2
    else: beats_per_bar = 4

    # ─── MELODY GENERATION ENGINE ───
    scale = SCALES.get(scale_name, SCALES['major'])
    root_semi = ROOT_SEMITONES.get(root, 0)

    def scale_to_note(degree, oct_offset=0):
        """Convert scale degree to note name."""
        idx = degree % len(scale)
        oct = octave + oct_offset + (degree // len(scale))
        semi = (root_semi + scale[idx]) % 12
        for name, val in ROOT_SEMITONES.items():
            if val == semi and len(name) == 1:
                return f"{name}{oct}"
        return f"C{oct}"

    # Pre-compute available notes across 2 octaves
    all_notes = [scale_to_note(d) for d in range(len(scale) * 2)]

    # Musical phrase fragments - each is a list of (degree_offset, rhythm_beats)
    # degree_offset is relative to current position in scale
    fragments = {
        'happy': [
            [(2,0.5),(2,0.5),(4,1),(2,0.5),(0,0.5)],  # step up, leap, step back
            [(0,1),(2,0.5),(4,0.5),(5,1),(4,1)],       # rise to 4th
            [(7,1),(5,0.5),(4,0.5),(2,1),(0,1)],       # descend from octave
            [(0,0.5),(2,0.5),(4,0.5),(7,1.5),(4,1)],   # arpeggio up
            [(5,1),(4,0.5),(2,0.5),(4,1),(2,1)],       # neighbor tone
            [(7,0.5),(5,0.5),(4,0.5),(2,0.5),(0,1.5)], # cascade down
            [(0,1),(4,1),(7,1),(5,0.5),(4,0.5)],       # arpeggio + step
            [(2,0.5),(4,0.5),(5,0.5),(4,0.5),(2,1)],   # turn figure
        ],
        'sad': [
            [(0,1.5),(-1,0.5),(0,1),(2,1)],            # slow neighbor
            [(-3,1),(-1,0.5),(0,0.5),(2,1.5),(0,0.5)], # chromatic approach
            [(0,2),(2,1),(0,1),(-1,1)],                 # descending sigh
            [(4,1),(2,1),(0,1.5),(-1,0.5)],             # fall from 3rd
            [(0,1),(-1,1),(-3,1),(-5,1)],               # scale descent
            [(2,1.5),(0,0.5),(-1,2)],                   # resolution
            [(-3,1),(0,1),(2,1),(0,2)],                  # arch
            [(0,1),(2,0.5),(0,0.5),(-1,1),(0,2)],       # appoggiatura
        ],
        'epic': [
            [(0,0.5),(4,0.5),(7,1),(4,0.5),(0,0.5)],   # rapid arpeggio
            [(7,1),(4,1),(0,1),(4,1)],                   # power arpeggio
            [(0,0.5),(2,0.5),(4,0.5),(7,0.5),(12,2)],   # ascending run
            [(12,1),(7,0.5),(4,0.5),(7,1),(4,1)],        # high descent
            [(0,0.5),(4,0.5),(7,0.5),(12,0.5),(7,1)],   # fanfare
            [(7,1),(12,1),(7,1),(4,1)],                   # horn call
            [(0,0.5),(2,0.5),(4,0.5),(7,0.5),(12,0.5),(7,0.5)], # rapid scale
            [(12,2),(7,1),(4,1)],                          # dramatic fall
        ],
        'calm': [
            [(0,2),(2,1),(0,1)],                          # gentle sway
            [(0,1.5),(2,0.5),(4,1),(2,1)],                # lazy rise
            [(4,2),(2,1),(0,1)],                           # fall back
            [(0,1),(4,1),(2,1),(0,1)],                     # rocking
            [(0,2),(4,1),(2,1)],                           # simple
            [(2,1.5),(0,0.5),(2,1),(0,1)],                # neighbor
            [(0,1),(2,1),(4,1),(2,1)],                     # wave
            [(4,2),(0,2)],                                 # pendulum
        ],
        'dark': [
            [(-1,1),(-3,0.5),(-1,0.5),(0,1.5)],         # chromatic sigh
            [(0,1),(-1,1),(-3,1),(0,1)],                  # diminished feel
            [(-3,0.5),(-1,0.5),(0,0.5),(-1,0.5),(-3,1)], # winding
            [(0,1.5),(-1,0.5),(-3,1),(-5,1)],            # descent
            [(-5,1),(-3,1),(-1,1),(0,1)],                 # climb from below
            [(0,0.5),(-1,0.5),(-3,0.5),(-5,0.5),(-3,1)], # chromatic run
            [(-1,1),(0,1),(-1,1),(-3,1)],                 # oscillation
            [(0,2),(-3,1),(-1,1)],                         # leap down
        ],
        'energetic': [
            [(0,0.5),(2,0.5),(4,0.5),(7,0.5)],           # quick arpeggio
            [(7,0.5),(4,0.5),(2,0.5),(0,0.5)],           # reverse
            [(0,0.5),(4,0.5),(7,0.5),(12,0.5)],          # octave run
            [(0,0.25),(2,0.25),(4,0.25),(7,0.25)],       # 16th notes
            [(12,0.5),(7,0.5),(4,0.5),(0,0.5)],          # descend fast
            [(0,0.5),(7,0.5),(4,0.5),(2,0.5)],           # skip pattern
            [(4,0.5),(7,0.5),(12,0.5),(7,0.5)],          # peak pattern
            [(0,0.5),(2,0.5),(0,0.5),(4,0.5)],           # alternating
        ],
        'romantic': [
            [(0,1.5),(2,0.5),(4,1),(7,1)],               # lyrical rise
            [(7,1.5),(5,0.5),(4,1),(2,1)],               # graceful fall
            [(0,1),(4,1),(5,1),(4,1)],                    # singing phrase
            [(2,1.5),(4,0.5),(5,1),(4,1.5)],             # appoggiatura
            [(0,1),(2,1),(4,1.5),(2,0.5)],               # arch
            [(4,1),(5,1),(4,1),(2,1)],                    # turn
            [(7,1),(5,1),(4,1.5),(2,0.5)],               # descend
            [(0,2),(4,1.5),(2,0.5)],                      # simple rise
        ],
        'scary': [
            [(-1,0.5),(0,0.5),(-1,0.5),(-3,0.5)],       # chromatic
            [(0,0.5),(-1,0.5),(-3,0.5),(-5,0.5)],       # descent
            [(-3,1),(0,1),(-3,1),(-1,1)],                 # tritone feel
            [(0,0.5),(-1,0.5),(0,1),(-3,1)],             # sudden drop
            [(-5,0.5),(-3,0.5),(-1,0.5),(0,0.5)],       # rise from below
            [(0,1),(-1,1),(-3,0.5),(-5,0.5)],            # fall
            [(-1,0.5),(-3,0.5),(-1,0.5),(0,0.5)],       # oscillate
            [(0,0.5),(-5,0.5),(0,0.5),(-3,0.5)],        # disjunct
        ],
        'dreamy': [
            [(0,2),(4,1),(7,1)],                          # open 5th
            [(7,1.5),(4,0.5),(0,2)],                      # float down
            [(0,1),(4,1),(7,1),(12,1)],                   # rising
            [(12,2),(7,1),(4,1)],                          # falling
            [(0,1.5),(7,0.5),(4,1.5),(0,0.5)],           # wave
            [(4,2),(0,2)],                                 # pendulum
            [(0,1),(4,1.5),(7,0.5),(4,1)],                # lilting
            [(7,1),(12,1.5),(7,0.5),(4,1)],               # high phrase
        ],
        'funny': [
            [(0,0.5),(0,0.5),(4,0.5),(4,0.5)],           # repeated pairs
            [(7,0.5),(7,0.5),(4,0.5),(4,0.5)],           # high pairs
            [(0,0.5),(4,0.5),(0,0.5),(4,0.5)],           # jumping
            [(0,0.25),(0,0.25),(0,0.25),(0,0.25)],       # staccato
            [(7,0.5),(4,0.5),(2,0.5),(0,0.5)],           # tumble
            [(0,1),(7,0.5),(0,0.5)],                      # surprise leap
            [(4,0.5),(4,0.5),(7,0.5),(4,0.5)],           # repeated
            [(0,0.5),(2,0.5),(4,0.5),(0,0.5)],           # circle
        ],
        'golden_hour': [
            # Arpeggiated patterns - broken chords flowing upward
            [(0,0.5),(4,0.5),(7,0.5),(12,0.5)],          # upward arp
            [(0,0.5),(2,0.5),(4,0.5),(7,0.5)],           # stepwise arp
            [(7,0.5),(4,0.5),(0,0.5),(4,0.5)],           # down-up
            [(0,1),(4,0.5),(7,0.5),(12,1)],              # slow rise
            [(12,0.5),(7,0.5),(4,0.5),(0,0.5)],          # cascade down
            [(0,0.5),(4,0.5),(7,1),(4,0.5)],             # arch arp
            [(4,0.5),(7,0.5),(12,0.5),(7,0.5)],          # peak
            [(0,1),(7,0.5),(4,0.5),(0,1)],               # return
            # Lyrical melody phrases
            [(0,1.5),(2,0.5),(4,1),(7,1)],               # singing rise
            [(7,1.5),(5,0.5),(4,1),(2,1)],               # graceful fall
            [(0,1),(4,1),(5,1),(4,1.5)],                 # gentle arch
            [(2,1.5),(4,0.5),(5,1),(4,1)],               # appoggiatura
            [(0,1),(2,1),(4,1.5),(2,0.5)],               # simple arch
            [(4,1),(5,1),(4,1),(2,1.5)],                 # turn
            [(7,1),(5,1),(4,1.5),(2,0.5)],               # descend
            [(0,2),(4,1.5),(2,0.5)],                      # opening
        ],
        'cinematic': [
            # Dramatic builds
            [(0,0.5),(2,0.5),(4,0.5),(7,0.5)],           # quick rise
            [(7,1),(4,1),(0,1),(4,1)],                    # power chords
            [(0,0.5),(4,0.5),(7,0.5),(12,0.5)],          # fanfare
            [(12,1),(7,0.5),(4,0.5),(7,1)],              # dramatic
            [(0,0.5),(2,0.5),(4,0.5),(7,0.5),(12,0.5)], # run up
            [(12,1),(7,1),(4,1),(0,1)],                   # epic descent
            [(0,0.5),(7,0.5),(4,0.5),(0,0.5)],           # skip
            [(4,0.5),(7,0.5),(12,0.5),(7,0.5)],          # peak
            # Emotional phrases
            [(0,1.5),(4,0.5),(7,1),(12,1)],              # lyrical rise
            [(12,1.5),(7,0.5),(4,1),(0,1)],              # emotional fall
            [(0,1),(4,1),(7,1),(12,1)],                   # ascending
            [(12,2),(7,1),(4,1)],                          # dramatic fall
            [(0,1),(7,1),(12,1),(7,1)],                   # wide intervals
            [(4,1.5),(7,0.5),(12,1),(7,1)],              # tension
            [(0,2),(12,2)],                               # octave leap
            [(7,1),(12,1.5),(7,0.5)],                     # resolution
        ],
        'neutral': [
            [(0,1),(2,1),(4,1),(2,1)],                    # simple rise-fall
            [(0,0.5),(2,0.5),(4,1),(2,1)],                # quicker start
            [(4,1),(2,1),(0,1),(2,1)],                     # fall-rise
            [(0,1),(4,1),(2,1),(0,1)],                     # arch
            [(2,1),(4,1),(2,1),(0,1)],                     # neighbor
            [(0,1.5),(2,0.5),(4,1),(0,1)],                # dotted
            [(0,0.5),(2,0.5),(4,0.5),(2,0.5)],            # 8th notes
            [(4,2),(0,2)],                                 # simple
        ],
    }

    # Select fragment set based on genre first, then mood
    if genre in ('golden_hour', 'cinematic') and genre in fragments:
        fr = fragments[genre]
    else:
        fr = fragments.get(mood, fragments['neutral'])

    # Rhythm palettes per genre (in beats)
    rhythm_palettes = {
        'jig':      [0.5, 0.5, 0.5, 0.5, 1, 1, 1.5, 0.5],
        'reel':     [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1, 1],
        'waltz':    [1, 1, 1, 1.5, 0.5, 2, 1, 1],
        'ballad':   [1.5, 0.5, 1, 1, 2, 1, 1, 2],
        'march':    [1, 1, 1, 1, 2, 1, 0.5, 0.5],
        'lullaby':  [2, 1, 1, 2, 1.5, 0.5, 2, 2],
        'rock':     [0.5, 0.5, 1, 0.5, 0.5, 1, 0.5, 0.5],
        'pop':      [1, 0.5, 0.5, 1, 1, 0.5, 0.5, 1],
        'jazz':     [1.5, 0.5, 1, 0.5, 0.5, 1, 0.5, 1],
        'classical':[1, 1, 1, 1, 0.5, 0.5, 1, 1],
        'folk':     [1, 1, 0.5, 0.5, 1, 1, 1, 1],
        'tango':    [1.5, 0.5, 1, 1, 1, 0.5, 0.5, 1],
        'golden_hour':[0.5, 0.5, 0.5, 0.5, 1, 0.5, 0.5, 1],  # flowing arpeggios
        'cinematic':[0.5, 0.5, 1, 0.5, 0.5, 1, 1, 1],        # dramatic rhythms
    }

    rhy_palette = rhythm_palettes.get(genre, rhythm_palettes['folk'])

    # Build melody phrase by phrase
    melody = []
    degree = random.randint(0, 3)  # start on tonic or nearby

    # Musical phrases: 4-bar phrases, with tension and resolution
    phrase_lengths = [4, 4, 4, 4]  # 16 bars total (4 phrases)
    phrase_tension = [0.3, 0.5, 0.8, 0.2]  # tension arc

    for phrase_idx, phrase_len in enumerate(phrase_lengths):
        tension = phrase_tension[phrase_idx]

        for bar in range(phrase_len):
            # Choose a fragment
            frag = random.choice(fr)

            # In resolution phrases, bias toward lower notes
            if phrase_idx == 3:  # last phrase = resolution
                frag = random.choice([f for f in fr if sum(o for o,_ in f) <= 2] or fr)

            for offset, rhythm in frag:
                # Add controlled randomness to intervals
                if random.random() < 0.3:
                    offset += random.choice([-1, 0, 0, 1])

                # Keep within reasonable range
                degree = max(-2, min(degree + offset, len(scale) * 2 + 2))

                # Vary rhythm slightly
                if random.random() < 0.2:
                    rhythm = random.choice(rhy_palette)

                # Density adjustment
                if density == 'sparse':
                    rhythm = max(rhythm, 1.0)
                elif density == 'dense':
                    rhythm = max(rhythm * 0.7, 0.25)

                note_name = scale_to_note(degree)
                melody.append((note_name, rhythm))

            # End of bar: occasional passing tone or rest
            if random.random() < 0.15:
                melody.append(('R', 0.5))

    return melody

# ─── AUDIO SYNTHESIS ───
def synth_note(freq, duration, sr=SAMPLE_RATE, volume=0.3):
    """Synthesize a single note with envelope and harmonics."""
    n = int(sr * duration)
    samples = []
    for i in range(n):
        t = i / sr
        # ADSR envelope
        env = 1.0
        att, dec, sus, rel = 0.03, 0.1, 0.7, 0.15
        if t < att:
            env = t / att
        elif t < att + dec:
            env = 1.0 - (1.0 - sus) * (t - att) / dec
        elif t > duration - rel:
            env = sus * (duration - t) / rel

        if freq > 0:
            # Rich tone with harmonics
            val = math.sin(2*math.pi*freq*t) * 0.5
            val += math.sin(2*math.pi*freq*2*t) * 0.2
            val += math.sin(2*math.pi*freq*3*t) * 0.1
            val += math.sin(2*math.pi*freq*5*t) * 0.05
            val *= env * volume
        else:
            val = 0
        samples.append(max(-1.0, min(1.0, val)))
    return samples

def melody_to_wav(melody, tempo, output_path, time_sig='4/4'):
    """Convert melody to WAV file."""
    if time_sig == '6/8':
        beat_dur = 60.0 / tempo  # dotted quarter
    else:
        beat_dur = 60.0 / tempo

    all_samples = [0] * int(SAMPLE_RATE * 0.3)  # intro silence

    for note_name, dur_beats in melody:
        duration = dur_beats * beat_dur
        freq = note_freq(note_name)
        tone = synth_note(freq, duration, volume=0.35)
        all_samples.extend(tone)

    all_samples.extend([0] * int(SAMPLE_RATE * 0.5))  # outro silence

    # Write WAV
    with open(output_path, 'wb') as f:
        data_size = len(all_samples) * 2
        f.write(b'RIFF')
        f.write(struct.pack('<I', 36 + data_size))
        f.write(b'WAVE')
        f.write(b'fmt ')
        f.write(struct.pack('<IHHIIHH', 16, 1, 1, SAMPLE_RATE, SAMPLE_RATE*2, 2, 16))
        f.write(b'data')
        f.write(struct.pack('<I', data_size))
        for s in all_samples:
            val = int(max(-32767, min(32767, s * 32767)))
            f.write(struct.pack('<h', val))

    return len(all_samples) / SAMPLE_RATE

# ─── ABC NOTATION EXPORT ───
def melody_to_abc(melody, params, title="Generated by Armonia"):
    """Convert melody to ABC notation."""
    # Map note names to ABC
    abc_notes = {'C':'C','D':'D','E':'E','F':'F','G':'G','A':'A','B':'B',
                 'c':'c','d':'d','e':'e','f':'f','g':'g','a':'a','b':'b'}

    def note_to_abc(name, dur):
        if name == 'R': return 'z'
        m = re.match(r'([A-G])(#|b)?(\d)', name)
        if not m: return 'z'
        note, acc, oct = m.group(1), m.group(2), int(m.group(3))
        # ABC: C D E F G A B = C4 D4... ; c d e f g a b = C5...
        if oct >= 5:
            abc = note.lower() + "'" * (oct - 5)
        elif oct <= 3:
            abc = note.upper() + ',' * (3 - oct)
        else:
            abc = note.lower() if oct == 4 else note.upper()
        if acc == '#': abc = '^' + abc
        elif acc == 'b': abc = '_' + abc
        # Duration mapping
        if dur == 0.5: abc += '/'
        elif dur == 1.5: abc += '3'
        elif dur == 2: abc += '2'
        elif dur == 3: abc += '3'
        elif dur == 4: abc += '4'
        elif dur != 1: abc += str(int(dur)) if dur == int(dur) else ''
        return abc

    header = f"X:1\nT:{title}\nL:1/8\nM:{params['time_sig']}\nK:{params['root']}{params['scale']}\n"
    body = '| '
    for note_name, dur in melody:
        body += note_to_abc(note_name, dur) + ' '
    body += '|'
    return header + body

# ─── MAIN API ───
def generate(prompt, output_dir=None, num_bars=8):
    """Main entry point: generate music from text prompt."""
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), "..")

    print(f"Parsing: '{prompt}'")
    params = parse_prompt(prompt)
    print(f"Parameters: key={params['root']} {params['scale']}, "
          f"tempo={params['tempo']} BPM, mood={params['mood']}, "
          f"genre={params['genre']}, time={params['time_sig']}")

    print("Generating melody...")
    melody = generate_melody(params, num_bars=num_bars)

    # Save WAV
    wav_path = os.path.join(output_dir, "output.wav")
    dur = melody_to_wav(melody, params['tempo'], wav_path, params['time_sig'])
    print(f"WAV: {wav_path} ({dur:.1f}s)")

    # Save ABC
    abc = melody_to_abc(melody, params)
    abc_path = os.path.join(output_dir, "output.abc")
    with open(abc_path, 'w', encoding='utf-8') as f:
        f.write(abc)
    print(f"ABC: {abc_path}")

    # Save MIDI
    try:
        from music21 import converter, stream, note as m21note, tempo as m21tempo
        score = converter.parse(abc_path, format='abc')
        midi_path = os.path.join(output_dir, "output.mid")
        score.write('midi', fp=midi_path)
        print(f"MIDI: {midi_path}")
    except Exception as e:
        print(f"MIDI export failed: {e}")

    # Play
    os.startfile(wav_path)

    return {'wav': wav_path, 'abc': abc, 'params': params, 'melody': melody}

if __name__ == "__main__":
    import sys
    prompt = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "un jig irlandés alegre en Sol mayor"
    generate(prompt)
