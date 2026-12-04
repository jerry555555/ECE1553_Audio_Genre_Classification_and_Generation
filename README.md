# ECE1553 – Audio Genre Classification and Generation

## Project Overview

This project explores deep learning approaches for music genre classification and audio generation, focusing on the trade-off between model complexity, classification performance, and generated audio quality.

## Audio Genre Classification

We compare three neural network architectures using the GTZAN and FMA datasets:

- **CNN:** Extracts local audio features for music genre classification.
- **LSTM:** Captures temporal dependencies in sequential audio features.
- **CNN + LSTM:** Combines local feature extraction with temporal sequence modeling.

We also investigate the impact of mono and stereo audio inputs on classification performance.

The models are compared based on classification accuracy, training time, and the number of trainable parameters.

## Audio Generation

We explore Transformer-based audio generation using the GTZAN dataset and evaluate the quality of the generated audio.

## Repository Structure

| Directory | Description |
|---|---|
| `cnn_mono/` | Model comparison using mono audio |
| `cnn_stero/` | Model comparison using stereo audio |
| `transformer/` | Audio generation and quality evaluation |

## Datasets

- GTZAN Music Genre Dataset
- FMA (Free Music Archive) Dataset

## Setup and Usage

Environment setup, required dependencies, and model execution instructions will be provided as the implementations are finalized.
