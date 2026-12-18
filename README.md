# ECE1553 – Audio Genre Classification and Generation

## Project Overview

This project explores deep learning approaches for music genre classification and audio generation, focusing on the trade-off between model complexity, classification performance, and generated audio quality.

## Audio Genre Classification

We compare three neural network architectures using the GTZAN and FMA datasets:

- **CNN:** Extracts local audio features for music genre classification.
- **LSTM:** Captures temporal dependencies in sequential audio features.
- **CNN + LSTM:** Combines local feature extraction with temporal sequence modeling.

We also investigate the impact of mono and stereo audio inputs on classification performance.

## Audio Generation

We explore Transformer-based audio generation using the GTZAN dataset and evaluate the quality of the generated audio.

## Repository Structure

| Directory | Description |
|---|---|
| `GTZAN_classification/` | Model comparison using GTZAN dataset |
| `FMA_classification/` | Model comparison using FMA dataset |
| `GTZAN_generation/` | Audio generation and quality evaluation on GTZAN dataset |

## Datasets

- GTZAN Music Genre Dataset
- FMA (Free Music Archive) Dataset

## Setup and Usage
Install the required dependencies from the repository root:

```bash
pip install -r requirements.txt
```

### 1. Mono Classification (`GTZAN_classification/`)

| Notebook/Script | Description |
|---|---|
| `convert_mel_spectrograms.py` | Converts the GTZAN audio into 30-second log-Mel spectrograms (128 Mel bins, hop length 512) saved in `data/melspectrogram_30s/`. |
| `make_mels.py` | Creates five extra spectrogram sets with other Mel-bin and hop-length settings (64/96/128 bins, hop 512/1024), used by `mono_classification_architecture_test.ipynb`. |
| `cnn_baseline.ipynb` | CNN baseline trained on mono GTZAN mel spectrograms.|
| `cnn_lstm.ipynb` | CNN-LSTM baseline trained on mono GTZAN mel spectrograms.|
| `mono_classification_architecture_test.ipynb` | Step-by-step architecture search over 21 CNN and CNN-LSTM configurations.|

**Execution Instructions**
1. Open the `GTZAN_classification/` folder in VS Code or Jupyter Notebook.
2. Create `GTZAN_classification/data/`.
3. Download the [GTZAN dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification).
4. Extract the dataset, rename `Data/genres_original/` to `genre/`, and place `genre` inside the `GTZAN_classification/data/` folder.
5. Run `convert_mel_spectrograms.py`. This creates `data/melspectrogram_30s/<genre>/*.npy`. `jazz.00054` will print "Failed" because the file is corrupt; that's expected. You end up with 999 tracks.
6. Run `make_mels.py`. This creates mel spectrograms with different mel bins and hop lengths, used only by `mono_classification_architecture_test.ipynb`.
7. Open `cnn_baseline.ipynb`, `cnn_lstm.ipynb`, or `mono_classification_architecture_test.ipynb` and run all cells.

### 2. Stereo Classification (`FMA_classification/`)

The experiments progress from initial model development to a systematic comparison of model architectures and audio input formats.

| Notebook | Description |
|---|---|
| `CNN_for_stereo_local.ipynb` | Establishes a CNN baseline and prepares the FMA-small dataset. |
| `LSTM_for_stereo_local.ipynb` | Explores LSTM, CNN+LSTM, and pretrained model configurations. |
| `FMA_stereo_model_comparison.ipynb` | Compares 15 model configurations and evaluates L/R, mono, and Mid/Side inputs. |

**Execution Instructions**

1. Open the `FMA_classification/` folder in VS Code or Jupyter Notebook.
2. Keep the provided `data/fma_stereo_split.csv` if want to reproduce the original data split.
3. Run the notebooks in the order listed above. The first notebook automatically downloads and extracts the FMA-small dataset if needed.

The first two notebooks document the initial model exploration, and the final notebook produces the experimental results presented in the report. The final notebook can also run independently. Download [fma_small.zip](https://os.unil.cloud.switch.ch/fma/fma_small.zip) and place it in the `data/` folder alongside the provided `fma_stereo_split.csv`.

### 3. Audio Generation (`GTZAN_generation/`)

The experiments explore Encoder–Decoder and Decoder-only Transformer architectures, along with different data augmentation and generation strategies.

| Notebook | Description |
|---|---|
| `song-completion-transformer.ipynb` | Establishes an Encoder–Decoder Transformer baseline for audio continuation. |
| `song-completion-decoder-only.ipynb` | Explores the Decoder-only Transformer, data augmentation, Gaussian loss, copy connection, and generation strategies. |
| `song-completion-decoder-only-genre-test.ipynb` | Evaluates the Decoder-only Transformer across different genres and hyperparameter configurations. |
| `song-completion-decoder-only-fft.ipynb` | Post-presentation experiment exploring direct prediction of continuous FFT values. |
| `song-completion-decoder-only-fft-tokens.ipynb` | Post-presentation experiment exploring tokenized FFT representations using discrete quantization. |

**Execution Instructions**

1. Open the `GTZAN_generation/` folder in VS Code or Jupyter Notebook.
2. Download the [GTZAN dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification).
3. Extract the dataset, rename `Data/genres_original/` to `gtzan_audio/`, and place it inside the `GTZAN_generation/` folder.
4. Make sure the `gtzan_audio/<genre>` exists and matches the selected genre in the selected notebook.
5. Run the desired notebook. Audio preprocessing and model training are handled within each notebook.

All three notebooks can be run independently.
