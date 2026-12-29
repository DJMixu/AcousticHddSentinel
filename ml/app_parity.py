"""
Per-window decision of the Android app, mirrored in Python (audit H3).

`HybridAcousticSentinel` (ml/hybrid_acoustic_sentinel.py) is a research fusion (branches A-D, guard only
without rotation) that the app does NOT run. This module mirrors what the app actually does for one 3.0 s
window, so that Python tests check product behaviour.

Java references (android/app/src/main/java/com/acoustichddsentinel/...):
  1. audio/AudioRecorder.java:823-874  prepareAudioChunk: DC removal, rawRms before gain, sourcePreGain
                                        capped at 0.99/rawPeak, Auto-Gain boost to 0.025 RMS only when
                                        RMS in [0.0003, 0.005) (dsp/AudioPreprocessor.java:453-472, gain <= 40).
  2. ui/MainViewModel.java:263          RPM analysis on the processed (boosted) samples.
  3. ui/MainViewModel.java:269          Tensor: AudioPreprocessor.processAudioChunkToFlatTensor
                                        (peak norm, log-mel, deltas, z-score) == encode_audio_chunk here.
  4. ui/MainViewModel.java:275-284      Model inference on EVERY window (no RMS gate before the model).
  5. ui/MainViewModel.java:287-289      DspPhysicalGuard.sanitizeProbabilities ALWAYS applied, also when
                                        rotation is detected. Inside it (dsp/DspPhysicalGuard.java:301-322)
                                        the silence gate (rawRms < 0.002 OR rms < 0.002 -> [0, 0, 1, 0])
                                        runs AFTER the model; then vetoes; then renormalisation (:452-465).
  6. ui/MainViewModel.java:311-312      P(fault) = P(beeping) + P(clicking) + P(scratching) >= 0.70 (float32).
  7. ui/MainViewModel.java:314-329      Dominant class / confidence with the app's tie-break order.

Out of scope: session voting / early stopping (MainViewModel.java:351-372) and the final verdict
(computeFinalVerdict, :572-644, the only place where "ambient" appears). See `app_session_is_fault`
for the fault part of the verdict only.
"""

from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from ml.dsp_adversarial_guard import CHUNK_SAMPLES, CLASSES, DSPAdversarialGuard
from ml.hdd_audio_encoder import TARGET_SR, encode_audio_chunk
from ml.rpm_harmonics_analyzer import analyze_frequency_peaks

# dsp/DspConstants.java
RMS_SILENCE_THRESHOLD = np.float32(0.002)
RMS_MIN_BOOSTABLE_THRESHOLD = np.float32(0.0003)
RMS_QUIET_BOOST_THRESHOLD = np.float32(0.005)
TARGET_BOOST_RMS = np.float32(0.025)
MAX_BOOST_GAIN = np.float32(40.0)  # AudioPreprocessor.java:463
# ui/MainViewModel.java:312
FAULT_THRESHOLD = np.float32(0.70)

PredictFn = Callable[[np.ndarray], Sequence[float]]

_DEFAULT_GUARD: Optional[DSPAdversarialGuard] = None


def _rms(x: np.ndarray) -> np.float32:
    """AudioPreprocessor.computeRms (no mean removal; input is already zero-mean)."""
    if x.size == 0:
        return np.float32(0.0)
    return np.float32(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def prepare_app_chunk(raw_window: np.ndarray, source_pre_gain: float = 1.0) -> Dict[str, Any]:
    """Mirror of AudioRecorder.prepareAudioChunk (AudioRecorder.java:823-874).

    Returns samples (processed, fed to RPM/encoder/guard), raw_samples (DC-removed, pre-gain),
    raw_rms (pre-gain) and rms (processed). Input shorter/longer than 66 150 samples is zero-padded or
    truncated first, as AudioPreprocessor.prepareFixedChunk does (the app always passes exactly 66 150).
    """
    x = np.asarray(raw_window, dtype=np.float32).ravel()
    if x.size != CHUNK_SAMPLES:
        fixed = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
        n = min(x.size, CHUNK_SAMPLES)
        fixed[:n] = x[:n]
        x = fixed
    finite = np.isfinite(x)
    mean = np.float32(np.sum(np.where(finite, x, 0.0), dtype=np.float64) / x.size)
    raw_clean = np.where(finite, x - mean, 0.0).astype(np.float32)
    raw_rms = _rms(raw_clean)
    raw_peak = np.float32(np.max(np.abs(raw_clean))) if raw_clean.size else np.float32(0.0)

    gain = np.float32(source_pre_gain) if np.isfinite(source_pre_gain) else np.float32(1.0)
    if gain > 1.0 and raw_peak > 1e-6 and raw_peak * gain > 1.0:
        gain = np.float32(max(1.0, 0.99 / float(raw_peak)))
    samples = (raw_clean * gain).astype(np.float32)

    rms = _rms(samples)
    if RMS_MIN_BOOSTABLE_THRESHOLD <= rms < RMS_QUIET_BOOST_THRESHOLD:
        boost = np.float32(min(float(TARGET_BOOST_RMS) / max(float(rms), 1e-6), float(MAX_BOOST_GAIN)))
        samples = (samples * boost).astype(np.float32)
        rms = _rms(samples)
    return {"samples": samples, "raw_samples": raw_clean, "raw_rms": float(raw_rms), "rms": float(rms)}


def onnx_predictor(onnx_path: str, threads: int = 0) -> PredictFn:
    """Predictor over an exported ONNX model (the app loads the INT8 asset first, LegacyCnnDetector.java:92).
    threads: ORT intra-op threads (0 = ORT default, one per core); use 1 inside a process pool."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    def _predict(tensor_chw: np.ndarray) -> np.ndarray:
        out = sess.run(None, {input_name: tensor_chw[np.newaxis].astype(np.float32)})[0][0]
        return np.asarray(out, dtype=np.float32)

    return _predict


def torch_predictor(model: Any) -> PredictFn:
    """Predictor over an AcousticHddSentinelCNN (its forward returns probabilities, like the ONNX export)."""
    import torch

    def _predict(tensor_chw: np.ndarray) -> np.ndarray:
        first = next(model.parameters(), None)
        device = first.device if first is not None else torch.device("cpu")
        with torch.no_grad():
            out = model(torch.from_numpy(tensor_chw).unsqueeze(0).to(device))[0]
        return out.detach().cpu().numpy().astype(np.float32)

    return _predict


def _renormalize(p: np.ndarray) -> np.ndarray:
    """DspPhysicalGuard.java:452-465 (applied to every non-silent window, vetoed or not)."""
    p = np.where(np.isfinite(p), np.maximum(p, 0.0), 0.0).astype(np.float32)
    s = np.float32(np.sum(p))
    if s > 1e-12:
        p = (p * (np.float32(1.0) / s)).astype(np.float32)
    return p


def diagnose_chunk_app_parity(
    raw_window: np.ndarray,
    predict_fn: PredictFn,
    source_pre_gain: float = 1.0,
    guard: Optional[DSPAdversarialGuard] = None,
    sr: int = TARGET_SR,
) -> Dict[str, Any]:
    """Per-window decision exactly as in MainViewModel.onWindowReady (MainViewModel.java:257-349).

    raw_window: 3.0 s mono float audio at 22 050 Hz, before any gain (what AudioRecorder reads).
    predict_fn: tensor (3, 128, 259) -> 4 probabilities [beeping, clicking, normal, scratching].
    source_pre_gain: AudioRecorder sourcePreGain (1.0, RAW_MIC 4.0, UNPROCESSED 8.0).
    """
    if sr != TARGET_SR:
        raise ValueError(f"App pipeline runs at {TARGET_SR} Hz, got {sr}")
    global _DEFAULT_GUARD
    if guard is None:
        if _DEFAULT_GUARD is None:
            _DEFAULT_GUARD = DSPAdversarialGuard()
        guard = _DEFAULT_GUARD
    trace: List[str] = []

    # 1. AudioRecorder.prepareAudioChunk
    chunk = prepare_app_chunk(raw_window, source_pre_gain=source_pre_gain)
    samples = chunk["samples"]
    trace.append("prepare_chunk")

    # 2. MainViewModel.java:263 RPM on processed samples
    rpm = analyze_frequency_peaks(samples, sr=sr)
    trace.append("rpm")

    # 3. MainViewModel.java:269 tensor (no duplicated normalisation: encode_audio_chunk)
    tensor = encode_audio_chunk(samples, sr=sr, tensor_format="pytorch")
    trace.append("encode")

    # 4. MainViewModel.java:275-284 model on every window; NaN -> 0 (LegacyCnnDetector.java:143)
    raw_probs = np.asarray(predict_fn(tensor), dtype=np.float32).ravel()
    if raw_probs.size != len(CLASSES):
        raise ValueError(f"predict_fn must return {len(CLASSES)} probabilities, got {raw_probs.size}")
    raw_probs = np.where(np.isfinite(raw_probs), raw_probs, 0.0).astype(np.float32)
    trace.append("model")

    # 5. DspPhysicalGuard.sanitizeProbabilities, always applied (no has_rotation branch)
    silence_gate = (chunk["raw_rms"] < RMS_SILENCE_THRESHOLD) or (chunk["rms"] < RMS_SILENCE_THRESHOLD)
    if silence_gate:
        # DspPhysicalGuard.java:305-321
        san = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        guard_triggered, guard_reason = True, (
            f"Silence gate (rawRms={chunk['raw_rms']:.5f}, rms={chunk['rms']:.5f} < 0.002)"
        )
    else:
        san, guard_triggered, guard_reason = guard.protect_and_sanitize_predictions(
            raw_probs, tensor, waveform=samples, rpm_result=rpm, sr=sr,
            pre_boost_waveform=chunk["raw_samples"],
        )
        san = _renormalize(np.asarray(san, dtype=np.float32))
    trace.append("guard")

    # 6. MainViewModel.java:311-312
    b, c, n, s = (np.float32(v) for v in san)
    fault_p = np.float32(b + c + s)
    is_fault = bool(fault_p >= FAULT_THRESHOLD)

    # 7. MainViewModel.java:314-329
    dominant, confidence = "normal", n
    if is_fault:
        if b >= c and b >= s:
            dominant, confidence = "beeping", b
        elif c >= b and c >= s:
            dominant, confidence = "clicking", c
        else:
            dominant, confidence = "scratching", s

    return {
        "is_fault_window": is_fault,
        "fault_probability": float(fault_p),
        "dominant_class": dominant,
        "confidence": float(confidence),
        # MainViewModel: pewność dla reguł "sprawny" wczesnego zatrzymania (masa z weta się nie liczy)
        "stop_confidence": float(confidence if is_fault or silence_gate else min(n, raw_probs[2])),
        "raw_probabilities": {k: float(v) for k, v in zip(CLASSES, raw_probs)},
        "sanitized_probabilities": {k: float(v) for k, v in zip(CLASSES, san)},
        "silence_gate": bool(silence_gate),
        "guard_triggered": bool(guard_triggered),
        "guard_reason": guard_reason,
        "has_rotation": bool(rpm.get("has_rotation", False)),
        "rpm_detected": rpm.get("detected_rpm") if rpm.get("has_rotation") else None,
        "raw_rms": chunk["raw_rms"],
        "rms": chunk["rms"],
        "trace": trace,
    }


OOD_VETO_MASS_EPS = 1e-6


def ambient_ood_window(guard_ood_flag: bool, silence_gate: bool,
                       raw_probs: Sequence[float], sanitized_probs: Sequence[float],
                       eps: float = OOD_VETO_MASS_EPS) -> bool:
    """Whether a window counts as ambient/OOD (mirror of MainViewModel.isAmbientOodWindow).

    The silence gate always counts. A guard OOD flag (fan, city traffic, coil whine, metronome)
    counts only if the veto actually moved probability mass to ``normal``
    (P_san(normal) - P_raw(normal) > eps). Probabilities are in CLASSES order
    (beeping, clicking, normal, scratching).
    """
    if silence_gate:
        return True
    if not guard_ood_flag or raw_probs is None or sanitized_probs is None:
        return False
    if len(raw_probs) < 3 or len(sanitized_probs) < 3:
        return False
    moved = float(np.float32(sanitized_probs[2]) - np.float32(raw_probs[2]))
    return moved > eps


def app_session_is_fault(window_results: Sequence[Dict[str, Any]]) -> bool:
    """Fault part of MainViewModel.computeFinalVerdict (:583-598): >= 2 fault windows, or 1 if single window."""
    n_fault = sum(1 for r in window_results if r["is_fault_window"])
    return n_fault >= 2 or (len(window_results) == 1 and n_fault >= 1)


# ----------------------------------------------------------------------------- session rules
# Single shared implementation of the session rules (CV scripts, acceptance, simulation).
SESSION_MAX_WINDOWS = 5  # MainViewModel: windows 0..4 (9 s, 3 s windows, step 1.5 s)
FAULT_WINDOW_THRESHOLD = 0.70
HEALTHY_ROTATION_CONFIDENCE = 0.80
HEALTHY_CONSENSUS_CONFIDENCE = 0.70

EARLY_STOP_NONE = "none"
EARLY_STOP_FAULT_CONFIRMED = "fault_confirmed"
EARLY_STOP_HEALTHY_WITH_ROTATION = "healthy_with_rotation"
EARLY_STOP_HEALTHY_CONSENSUS = "healthy_consensus"


def early_stop_reason(fault_window_count: int, is_fault_window: bool, has_rotation: bool, confidence: float,
                      window_count: int, prev1_anomaly: bool, prev2_anomaly: bool,
                      silence_gate: bool = False) -> str:
    """1:1 port of MainViewModel.evaluateEarlyStop (called from onWindowReady after each window).

    1. fault_window_count >= 2 (current window included): fault confirmed.
    2. "Healthy" rules (healthy window + rotation + P(normal) >= 0.80; 3 consecutive healthy windows with
       P(normal) >= 0.70) apply ONLY when fault_window_count == 0, so a single fault window can still be
       confirmed by later windows. This is the corrected rule (older app versions and the old Python copies
       also stopped "healthy" after one fault window).

    ``confidence`` is the app's per-window confidence: for a non-fault window it is P(normal).
    """
    if fault_window_count >= 2:
        return EARLY_STOP_FAULT_CONFIRMED
    if fault_window_count != 0 or is_fault_window or silence_gate:
        return EARLY_STOP_NONE
    conf = np.float32(confidence)  # Java compares float with 0.80f / 0.70f
    if has_rotation and conf >= np.float32(HEALTHY_ROTATION_CONFIDENCE):
        return EARLY_STOP_HEALTHY_WITH_ROTATION
    if (window_count >= 3 and not prev1_anomaly and not prev2_anomaly
            and conf >= np.float32(HEALTHY_CONSENSUS_CONFIDENCE)):
        return EARLY_STOP_HEALTHY_CONSENSUS
    return EARLY_STOP_NONE


def _per_window(values: Optional[Sequence[Any]], n: int, default: Any, name: str) -> List[Any]:
    if values is None:
        return [default] * n
    values = list(values)
    if len(values) != n:
        raise ValueError(f"{name}: expected {n} values, got {len(values)}")
    return values


def early_stop_index(window_pfaults: Sequence[float], threshold: float = FAULT_WINDOW_THRESHOLD,
                     has_rotation: Optional[Sequence[bool]] = None,
                     normal_conf: Optional[Sequence[float]] = None,
                     min_fault_windows: int = 2,
                     silence: Optional[Sequence[bool]] = None) -> Optional[int]:
    """Index of the window after which the app stops the scan (inclusive), or None if it never stops early.

    Replays MainViewModel.onWindowReady over the windows in order (see ``early_stop_reason``).
    A window is a fault window when P(fault) >= threshold. ``has_rotation`` (per window, from the RPM analyzer)
    defaults to False: callers without RPM data (CV on logits) only get the fault and consensus rules, so they
    stop early no more often than the app. ``normal_conf`` (per window P(normal)) defaults to 1 - P(fault), which
    equals the app's sanitized P(normal) because P(fault) = P(beeping) + P(clicking) + P(scratching).
    Only the first SESSION_MAX_WINDOWS windows are considered. Comparisons are done in float32 like the Java
    code (``faultProbability >= 0.70f``). The "fault confirmed" stop fires at ``min_fault_windows`` (app: 2).
    """
    pf = [np.float32(p) for p in window_pfaults][:SESSION_MAX_WINDOWS]
    thr = np.float32(threshold)
    n = len(pf)
    rot = _per_window(None if has_rotation is None else list(has_rotation)[:SESSION_MAX_WINDOWS], n, False,
                      "has_rotation")
    conf = _per_window(None if normal_conf is None else list(normal_conf)[:SESSION_MAX_WINDOWS], n, None,
                       "normal_conf")
    sil = _per_window(None if silence is None else list(silence)[:SESSION_MAX_WINDOWS], n, False, "silence")
    flags: List[bool] = []  # fault or silence-gated: both break the healthy consensus
    n_fault = 0
    for i, p in enumerate(pf):
        is_fault = bool(p >= thr)
        flags.append(is_fault or bool(sil[i]))
        n_fault += int(is_fault)
        c = (np.float32(1.0) - p) if conf[i] is None else np.float32(conf[i])
        reason = early_stop_reason(n_fault, is_fault, bool(rot[i]), c, i + 1,
                                   i >= 1 and flags[i - 1], i >= 2 and flags[i - 2], bool(sil[i]))
        if reason == EARLY_STOP_FAULT_CONFIRMED and n_fault < min_fault_windows:
            continue
        if n_fault >= min_fault_windows and n_fault >= 1:
            return i
        if reason != EARLY_STOP_NONE:
            return i
    return None


def session_verdict(window_pfaults: Sequence[float], threshold: float = FAULT_WINDOW_THRESHOLD,
                    min_fault_windows: int = 2, has_rotation: Optional[Sequence[bool]] = None,
                    normal_conf: Optional[Sequence[float]] = None, early_stop: bool = True,
                    silence: Optional[Sequence[bool]] = None) -> bool:
    """Session verdict "fault": at least ``min_fault_windows`` windows with P(fault) >= threshold among the
    windows the app would have evaluated (after early stopping, see ``early_stop_index``; max 5 windows).

    Short sessions (< 5 windows, e.g. recording tails or recordings < 9 s): the missing windows are treated as
    silence (the app's silence gate makes them non-fault windows), i.e. the same >= 2 rule applies to the
    windows that exist. A 1-window session therefore can never be a fault; there is NO 1-of-1 rule (that rule
    exists in the app only for a manually aborted scan, see ``app_session_is_fault``). Padding with silence
    cannot trigger a different early stop before the real windows end, so it is not materialized.

    ``silence`` marks silence-gated windows: like in the app they never end the scan as healthy.
    ``early_stop=False`` counts all given windows (for callers that already replayed early stopping).
    """
    pf = [np.float32(p) for p in window_pfaults][:SESSION_MAX_WINDOWS]
    if early_stop:
        idx = early_stop_index(pf, threshold, has_rotation, normal_conf, min_fault_windows, silence)
        if idx is not None:
            pf = pf[:idx + 1]
    thr = np.float32(threshold)
    return int(sum(bool(p >= thr) for p in pf)) >= min_fault_windows
