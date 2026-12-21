"""
Playback-channel augmentation: laptop speaker -> room -> phone microphone.

The demo plays a recorded HDD (e.g. a YouTube clip) from a laptop speaker into the phone. This module
simulates that channel on a clean waveform so the training set contains the same coloration.
Logic copied from scripts/demo_session_eval.py::speaker_chain, with the sample rate as a parameter.

The output is a waveform only. Windowing, the RMS gate and normalisation stay in ml/hdd_audio_encoder.py
(encode_audio_chunk / normalize_waveform_peak / normalize_tensor_zscore); this module does not normalise
tensors.
"""
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve


def speaker_chain(y: np.ndarray, sr: int, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """
    Laptop speaker + room + phone mic. Deterministic given rng.
    - highpass 120-250 Hz (small speaker has no bass), lowpass 6.5-10 kHz
    - speaker resonance band boost (600-3000 Hz centre)
    - soft clipping of a cheap speaker
    - short room reverb, RT60 0.15-0.5 s
    - random level (RMS 0.01-0.08) and microphone noise at SNR 20-40 dB
    """
    y = np.nan_to_num(np.asarray(y, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if y.size == 0:
        return y.astype(np.float32)
    nyq = 0.5 * sr
    hp = rng.uniform(120, 250) * strength + 20 * (1 - strength)
    y = sosfilt(butter(4, hp, btype="highpass", fs=sr, output="sos"), y)
    lp = min(rng.uniform(6500, 10000), 0.95 * nyq)
    y = sosfilt(butter(4, lp, btype="lowpass", fs=sr, output="sos"), y)
    # speaker resonance bump 600-3000 Hz
    f0 = rng.uniform(600, 3000)
    sos = butter(2, [f0 / 1.4, min(f0 * 1.4, 0.95 * nyq)], btype="bandpass", fs=sr, output="sos")
    y = y + rng.uniform(0.2, 0.8) * strength * sosfilt(sos, y)
    # soft clipping of a cheap speaker
    drive = rng.uniform(1.0, 3.0)
    y = np.tanh(drive * y / (np.max(np.abs(y)) + 1e-9)) / np.tanh(drive)
    # room
    rt60 = rng.uniform(0.15, 0.5)
    n = max(1, int(rt60 * sr))
    tail = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    tail[0] = 0.0
    # direct-to-reverberant ratio 0..+10 dB (laptop speaker at 0.3-1 m), audit H3 2026-12-20
    drr_db = rng.uniform(0.0, 10.0)
    ir = tail * (10 ** (-drr_db / 20) / (np.sqrt(np.sum(tail ** 2)) + 1e-12))
    ir[0] = 1.0
    y = fftconvolve(y, ir)[: len(y)]
    # level and mic noise
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-12) * rng.uniform(0.01, 0.08)
    snr_db = rng.uniform(20, 40)
    y = y + rng.standard_normal(len(y)) * np.sqrt(np.mean(y ** 2)) * 10 ** (-snr_db / 20)
    return y.astype(np.float32)
