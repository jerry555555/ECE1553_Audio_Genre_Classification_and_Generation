"""Convert audio to raw log-Mel spectrogram arrays."""

from pathlib import Path

import librosa
import numpy as np


def convert_mel_spectrogram(audio_path, duration=None):
    """Return a float32 array with shape (128, time_frames), in decibels."""
    y, sr = librosa.load(audio_path, sr=22050, mono=True, duration=duration)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=2048,
        hop_length=512,
        n_mels=128,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max, top_db=80)

    return log_mel.astype(np.float32)


def convert_dataset(source_dir, output_dir, duration=5):
    """Save one NPY per audio file, preserving genre folders and file stems."""
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    failures = []
    total = 0
    for genre_dir in sorted(source_dir.iterdir()):
        if not genre_dir.is_dir():
            continue
        audio_files = [
            path for path in sorted(genre_dir.glob("*.wav"))
            if not path.name.startswith("._")
        ]
        if not audio_files:
            continue
        destination = output_dir / genre_dir.name
        destination.mkdir(parents=True, exist_ok=True)
        converted = 0
        for audio_path in audio_files:
            try:
                log_mel = convert_mel_spectrogram(audio_path, duration=duration)
            except (OSError, ValueError, RuntimeError) as error:
                failures.append((str(audio_path), str(error)))
                print(f"Failed: {audio_path}: {error}", flush=True)
                continue
            np.save(destination / f"{audio_path.stem}.npy", log_mel)
            converted += 1
        total += converted
        print(f"{genre_dir.name}: {converted}/{len(audio_files)} converted", flush=True)
    print(f"Total: {total} converted, {len(failures)} failed", flush=True)
    return failures


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent / "data"
    failures = convert_dataset(data_dir / "genre", data_dir / "melspectrogram_raw", duration=30)
    raise SystemExit(1 if failures else 0)
