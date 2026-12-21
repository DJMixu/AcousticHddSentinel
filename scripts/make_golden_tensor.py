#!/usr/bin/env python3
"""Generate the golden-tensor fixture for the Android feature-extraction test.

Synthesizes a deterministic 3 s signal at 22050 Hz (tones + clicks + seeded noise),
encodes it with ml.hdd_audio_encoder.encode_audio_chunk (peak norm + per-channel
z-score, the same steps AudioPreprocessor.processAudioChunkToFlatTensor performs)
and writes to android/app/src/test/resources/golden/:
  golden_input.bin   int32 LE n_samples, then n_samples float32 LE
  golden_tensor.bin  int32 LE C, H, W (3, 128, 259), then C*H*W float32 LE (NCHW)

Usage: python scripts/make_golden_tensor.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ml.hdd_audio_encoder import encode_audio_chunk, normalize_tensor_zscore, normalize_waveform_peak  # noqa: E402

SR = 22050
N = 66150
OUT_DIR = os.path.join(ROOT, "android", "app", "src", "test", "resources", "golden")


def make_signal() -> np.ndarray:
    t = np.arange(N, dtype=np.float64) / SR
    y = 0.30 * np.sin(2 * np.pi * 120.0 * t)            # 7200 RPM fundamental
    y += 0.15 * np.sin(2 * np.pi * 1000.0 * t)
    y += 0.08 * np.sin(2 * np.pi * 9000.0 * t)          # between 8 kHz and FMAX=10 kHz
    y += 0.05 * np.sin(2 * np.pi * 3000.0 * t) * (t > 1.5)  # onset: non-zero deltas
    y *= 1.0 + 0.5 * np.sin(2 * np.pi * 0.7 * t)        # slow AM: signed delta trend
    rng = np.random.default_rng(1234)
    y += 0.02 * rng.standard_normal(N)
    for c in (0.31, 0.95, 1.62, 2.40):                  # head clicks
        i = int(c * SR)
        k = np.arange(200)
        y[i:i + 200] += 0.6 * np.exp(-k / 25.0) * np.sin(2 * np.pi * 4000.0 * k / SR)
    y += 0.01                                           # DC offset (removed by peak norm)
    return y.astype(np.float32)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    y = make_signal()
    tensor = encode_audio_chunk(y, sr=SR, waveform_norm_fn=normalize_waveform_peak,
                                tensor_norm_fn=normalize_tensor_zscore, tensor_format="pytorch")
    tensor = np.ascontiguousarray(tensor, dtype="<f4")
    assert tensor.shape == (3, 128, 259), tensor.shape
    with open(os.path.join(OUT_DIR, "golden_input.bin"), "wb") as f:
        f.write(np.array([N], dtype="<i4").tobytes())
        f.write(y.astype("<f4").tobytes())
    with open(os.path.join(OUT_DIR, "golden_tensor.bin"), "wb") as f:
        f.write(np.array(tensor.shape, dtype="<i4").tobytes())
        f.write(tensor.tobytes())
    print("wrote", OUT_DIR, "per-channel std:", [float(tensor[c].std()) for c in range(3)])


if __name__ == "__main__":
    main()
