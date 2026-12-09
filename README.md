# ReMOTION-Temporal

Compact PyTorch reference accompanying [Emotion Recognition from rPPG via Physiologically Inspired Temporal Encoding and Attention-Based Curriculum Learning](https://doi.org/10.3390/s25133995) (Sensors, 2025).

![ReMOTION-Temporal architecture](architecture.png)

- `model.py` — MTDE, sparse attention, gated pooling, and session classifier.
- `train.py` — Three-phase curriculum using pre-extracted rPPG sessions and binary labels.
- `infer.py` — Session probabilities and chunk attention using your trained model.

Inputs are pre-extracted rPPG chunks of 128 samples at 30 Hz. Pass `fit(model, batches)` batches of `(sessions, labels)`, with one `(N, 128)` tensor and one label (0 for low, 1 for high) per session.

With PyTorch and `entmax` available, save `model.state_dict()` to `weights.pt` and run `python infer.py chunks.pt weights.pt`. `chunks.pt` contains the rPPG tensor for one session.
