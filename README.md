# Encoder-decoder Neural Network for Grapheme-to-Phoneme Conversion

### Overviews
This repository contains a PyTorch implementation of an encoder–decoder neural network with attention for the task of grapheme-to-phoneme (G2P) conversion.
The goal is to predict the phonemic transcription (in IPA) of an input word’s orthographic form, e.g.:
```
computer  →  kəmpjutɚ
language  →  læŋɡwɪd͡ʒ
```

### Getting Started
1. Clone the repo
2. Run training and inference
```
python encoder-decoder.py
```
