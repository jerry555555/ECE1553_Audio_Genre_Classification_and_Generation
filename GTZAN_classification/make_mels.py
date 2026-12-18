"""Regenerate 30 s log-Mel spectrograms with different mel-bin counts and hop lengths.

Run convert_mel_spectrograms.py first. Only the tracks present in
data/melspectrogram_30s are converted, so every configuration has the same
recordings in the same order and the seed-42 split selects the same tracks.
Settings other than n_mels and hop_length match convert_mel_spectrograms.py:
22,050 Hz mono, n_fft 2048, power 2, power_to_db with ref=np.max and top_db 80,
first 30 s of audio.

Each configuration is saved to data/melspectrogram_30s_m{n_mels}_h{hop}.
The existing 128-bin, hop-512 folder is not rewritten; --check recomputes a sample
of it with this code and reports the largest difference.

Usage:
    python make_mels.py
    python make_mels.py --check
"""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np

HERE = Path(__file__).resolve().parent
AUDIO_DIR = HERE / "data" / "genre"
DATA_DIR = HERE / "data"
REFERENCE_DIR = DATA_DIR / "melspectrogram_30s"
SAMPLE_RATE = 22050
N_FFT = 2048
DURATION = 30


def mel_dir(n_mels, hop):
    """Folder holding one configuration; 128 bins at hop 512 is the original data."""
    if (n_mels, hop) == (128, 512):
        return REFERENCE_DIR
    return DATA_DIR / f"melspectrogram_30s_m{n_mels}_h{hop}"


def log_mel(y, n_mels, hop):
    mel = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=hop, n_mels=n_mels, power=2.0)
    return librosa.power_to_db(mel, ref=np.max, top_db=80).astype(np.float32)


def track_list():
    """Genre/stem of every track in the reference folder, sorted like the notebooks."""
    return sorted(p.relative_to(REFERENCE_DIR).parent / p.stem for p in REFERENCE_DIR.glob("*/*.npy"))


def convert_track(track, configs):
    y, _ = librosa.load(AUDIO_DIR / track.parent / f"{track.name}.wav", sr=SAMPLE_RATE, mono=True, duration=DURATION)
    for n_mels, hop in configs:
        out = mel_dir(n_mels, hop) / track.parent / f"{track.name}.npy"
        if not out.exists():
            np.save(out, log_mel(y, n_mels, hop))
    return str(track)


def check_reference(tracks, count):
    """Recompute a spread of reference tracks and compare with the saved arrays."""
    worst = 0.0
    for track in tracks[:: max(1, len(tracks) // count)]:
        y, _ = librosa.load(AUDIO_DIR / track.parent / f"{track.name}.wav", sr=SAMPLE_RATE, mono=True, duration=DURATION)
        new = log_mel(y, 128, 512)
        old = np.load(REFERENCE_DIR / track.parent / f"{track.name}.npy")
        if new.shape != old.shape:
            print(f"{track}: shape {new.shape} vs saved {old.shape}")
            return False
        worst = max(worst, float(np.abs(new - old).max()))
    print(f"Checked {len(tracks[:: max(1, len(tracks) // count)])} tracks, largest absolute difference {worst:.6f} dB")
    return worst < 1e-3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-mels", type=int, nargs="+", default=[64, 96, 128])
    parser.add_argument("--hops", type=int, nargs="+", default=[512, 1024])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--check", action="store_true", help="only verify the reference folder can be reproduced")
    parser.add_argument("--check-count", type=int, default=50)
    args = parser.parse_args()

    tracks = track_list()
    if args.check:
        raise SystemExit(0 if check_reference(tracks, args.check_count) else 1)

    configs = [c for c in itertools.product(args.n_mels, args.hops) if c != (128, 512)]
    for n_mels, hop in configs:
        for genre in {t.parent for t in tracks}:
            (mel_dir(n_mels, hop) / genre).mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, _ in enumerate(pool.map(convert_track, tracks, itertools.repeat(configs), chunksize=8), 1):
            if done % 100 == 0 or done == len(tracks):
                print(f"{done}/{len(tracks)} tracks", flush=True)

    for n_mels, hop in configs:
        files = sorted(mel_dir(n_mels, hop).glob("*/*.npy"))
        shapes = {np.load(f, mmap_mode="r").shape for f in files}
        print(f"{mel_dir(n_mels, hop).name}: {len(files)} files, shapes {shapes}", flush=True)


if __name__ == "__main__":
    main()
