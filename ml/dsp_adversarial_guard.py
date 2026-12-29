"""
Moduł DSP Guard: Zaawansowana obrona przed atakami adwersarialnymi i fałszywymi alarmami.
Single Source of Truth: ADR-001, AGENTS.md oraz specyfikacja Qwen 3.8.

Wykrywa i neutralizuje specyficzne wzorce Out-Of-Distribution:
1. GPU Coil Whine: wąskopasmowe harmoniczne PWM mylone z tarciem głowic (scratching).
Reguła "periodyczny metronom" usunięta (audyt 2026-12-21): odpalała na ~0% okien normal i 0.7-0.9%
okien awarii, czyli wetowała wyłącznie prawdziwe awarie (kliki retry głowic są regularne z natury).
"""

import numpy as np
import torch
import scipy.stats
from typing import Dict, Tuple, Union, Optional, Any, Sequence

CLASSES = ["beeping", "clicking", "normal", "scratching"]
TARGET_SR = 22050
N_FFT = 1024
HOP_LENGTH = 256
CHUNK_SAMPLES = 66150  # 3.0 s

# M8 (audyt 2026-12-16): crest factor odniesiony do oczekiwanego maksimum szumu Gaussa sqrt(2 ln N).
# Stały próg 4.2 leżał w rozkładzie zwykłego szumu (mediana 4.42 dla 66 150 próbek, P(>=4.2) = 0.83).
# 1.167 * sqrt(2 ln 66150) = 5.50; dla szumu Gaussa P(crest >= 5.5) ~ 0.3%.
IMPULSIVE_CREST_RATIO = 1.167
# Kurtoza szumu Gaussa = 3.0 (także po filtracji); kliki głowic podnoszą ją powyżej 3.5.
IMPULSIVE_KURTOSIS = 3.5


def gaussian_crest_reference(n_samples: int) -> float:
    """Oczekiwane maksimum |x|/sigma dla n próbek szumu Gaussa: sqrt(2 ln N) (parytet z DspPhysicalGuard.java)."""
    return float(np.sqrt(2.0 * np.log(max(int(n_samples), 2))))


def impulsive_crest_threshold(n_samples: int) -> float:
    """Próg crest factor, powyżej którego okno jest impulsowe, a nie gaussowskie (~5.5 dla 3 s)."""
    return IMPULSIVE_CREST_RATIO * gaussian_crest_reference(n_samples)


class DSPAdversarialGuard:
    """
    Strażnik DSP analizujący tensor czasowo-częstotliwościowy ADR-001
    w układzie (128, 259, 3) lub (B, 3, 128, 259) oraz opcjonalnie surowy waveform.
    Chroni system przed fałszywymi predykcjami (OOD):
    1. GPU Coil Whine (wąskopasmowy pisk PWM -> fałszywy scratching)
    2. Aerodynamiczny szum wentylatorów PC / turbin serwerowych / odkurzaczy (niska kurtoza, spadek 1/f -> fałszywy clicking/scratching)
    """

    # Reguły, które można wyłączyć do ablacji leave-one-out na logitach CV (scripts/cv_analyze.py --disable-rule).
    ABLATABLE_RULES = ("no_impulse", "fan", "city", "windage", "coil_whine", "rotation_beep")

    def __init__(self, eps: float = 1e-8, veto_clicking_without_impulse: bool = True,
                 disabled_rules: Sequence[str] = ()):
        self.eps = eps
        unknown = set(disabled_rules) - set(self.ABLATABLE_RULES)
        if unknown:
            raise ValueError(f"Nieznane reguły do wyłączenia: {sorted(unknown)}; dostępne: {self.ABLATABLE_RULES}")
        self.disabled_rules = frozenset(disabled_rules)
        # Weto clicking „brak impulsu” (domyślnie wł., parytet z Javą). Wyłączenie tylko do ablacji CV:
        # bez niego przechodzi stacjonarny szum (wentylator GPU, ton, szum Gaussa); ablacja 2026-12-21: brak zysku.
        self.veto_clicking_without_impulse = veto_clicking_without_impulse and "no_impulse" not in self.disabled_rules

    def _prepare_mel_matrix(self, tensor: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """
        Sprowadza tensor do 2D macierzy mel-spektrogramu (128, 259).
        Używa kanału 0 (Log-Mel Spektrogram).
        """
        if isinstance(tensor, torch.Tensor):
            arr = tensor.detach().cpu().numpy()
        else:
            arr = np.asarray(tensor)

        if arr.ndim == 4:  # (B, 3, 128, 259) lub (B, 128, 259, 3)
            arr = arr[0]

        if arr.ndim == 3:
            if arr.shape[0] == 3:  # (3, 128, 259)
                mel = arr[0]
            elif arr.shape[-1] == 3:  # (128, 259, 3)
                mel = arr[:, :, 0]
            else:
                mel = arr[0]
        elif arr.ndim == 2:
            mel = arr
        else:
            raise ValueError(f"Nieobsługiwany wymiar tensora: {arr.shape}")

        return mel.astype(np.float32)

    def compute_features(self, tensor: Union[np.ndarray, torch.Tensor]) -> Dict[str, float]:
        """
        Oblicza zestaw cech fizycznych i DSP z tensora wejściowego.
        """
        mel = self._prepare_mel_matrix(tensor)  # (128, 259)
        n_mels, n_frames = mel.shape

        # 1. Prawdopodobieństwo rozkładu energii w każdej klatce (Softmax po osi częstotliwości)
        # Shift invariance dla wartości ujemnych z-score
        mel_shifted = mel - np.max(mel, axis=0, keepdims=True)
        exp_mel = np.exp(mel_shifted)
        p = exp_mel / (np.sum(exp_mel, axis=0, keepdims=True) + self.eps)  # (128, 259)

        # 2. RMS w klatkach
        frame_rms = np.sqrt(np.mean(mel ** 2, axis=0) + self.eps)  # (259,)

        # 3. Koncentracja energii w wąskim paśmie (top 6 binów)
        top_k_indices = np.argsort(p, axis=0)[-6:, :]
        top_k_energy = np.take_along_axis(p, top_k_indices, axis=0)
        narrowband_ratio = float(np.mean(np.sum(top_k_energy, axis=0)))

        # 4. Stabilność czasowa widma (podobieństwo cosinusowe klatek ze średnim widmem)
        mean_spec = np.mean(p, axis=1, keepdims=True)  # (128, 1)
        p_norm = p / (np.linalg.norm(p, axis=0, keepdims=True) + self.eps)
        mean_norm = mean_spec / (np.linalg.norm(mean_spec) + self.eps)
        frame_similarities = np.sum(p_norm * mean_norm, axis=0)
        temporal_stability = float(np.mean(frame_similarities))

        # 5. Entropia spektralna Mel (Shannon)
        entropy_per_frame = -np.sum(p * np.log(p + self.eps), axis=0)
        mel_entropy = float(np.mean(entropy_per_frame))

        # 6. Detekcja impulsów i ich regularność (inter-event interval CV)
        thresh = np.median(frame_rms) + 1.8 * np.std(frame_rms)
        peaks = (frame_rms[1:-1] > frame_rms[:-2]) & (frame_rms[1:-1] > frame_rms[2:]) & (frame_rms[1:-1] > thresh)
        peak_indices = np.where(peaks)[0] + 1

        num_events = len(peak_indices)
        transient_density = float(num_events / n_frames)

        if num_events >= 3:
            intervals = np.diff(peak_indices)
            inter_event_cv = float(np.std(intervals) / (np.mean(intervals) + self.eps))
        else:
            inter_event_cv = 1.0

        # 7. Spójność widmowa impulsów (wektorowo, jeśli wykryto impulsy)
        if num_events >= 2:
            peak_spectra = p[:, peak_indices]  # (128, K)
            norm_pk = peak_spectra / (np.linalg.norm(peak_spectra, axis=0, keepdims=True) + self.eps)
            dot_products = np.sum(norm_pk[:, :-1] * norm_pk[:, 1:], axis=0)
            event_spectral_consistency = float(np.mean(dot_products))
        else:
            event_spectral_consistency = 0.0

        return {
            "narrowband_ratio": narrowband_ratio,
            "temporal_stability": temporal_stability,
            "mel_entropy": mel_entropy,
            "transient_density": transient_density,
            "inter_event_cv": inter_event_cv,
            "num_events": float(num_events),
            "event_spectral_consistency": event_spectral_consistency,
        }

    @staticmethod
    def _sanitize_zero_mean(waveform: np.ndarray) -> Tuple[np.ndarray, float]:
        chunk = np.nan_to_num(np.asarray(waveform, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if chunk.size == 0:
            return chunk, 0.0
        chunk = chunk - float(np.mean(chunk))
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        return chunk, rms

    @staticmethod
    def _count_transient_peaks(zero_mean_samples: np.ndarray, sr: int = TARGET_SR) -> int:
        """Detekcja impulsów na obwiedni RMS (ramka 256, hop 128, MAD, odstęp 80 ms — parytet z DspPhysicalGuard.java)."""
        frame_len = 256
        hop = 128
        if zero_mean_samples.size < frame_len:
            return 0
        n_frames = (zero_mean_samples.size - frame_len) // hop + 1
        if n_frames < 4:
            return 0

        # Okienkowanie bez alokacji przez stride_tricks
        frames = np.lib.stride_tricks.sliding_window_view(zero_mean_samples, frame_len)[::hop][:n_frames]
        frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)).astype(np.float32)  # remisy jak w Javie
        median = float(np.median(frame_rms))
        mad_sigma = 1.4826 * float(np.median(np.abs(frame_rms - median)))
        threshold = max(median * 1.6, median + 3.5 * mad_sigma)

        min_dist = int(0.080 * sr / hop)
        transient_count = 0
        last_peak_frame = -min_dist
        for f in range(1, n_frames - 1):
            if frame_rms[f] > threshold and frame_rms[f] > frame_rms[f - 1] and frame_rms[f] >= frame_rms[f + 1]:
                if f - last_peak_frame >= min_dist:
                    transient_count += 1
                    last_peak_frame = f
        return transient_count

    @staticmethod
    def _compute_spectral_bands(zero_mean_samples: np.ndarray, sr: int = TARGET_SR) -> Dict[str, Any]:
        """Pojedynczy przebieg Welcha 2048-FFT (50-10000 Hz) — parytet z DspPhysicalGuard.computeSpectralBands."""
        n_fft = 2048
        hop = n_fft // 2
        if zero_mean_samples.size < n_fft:
            return {
                "total_energy": 0.0,
                "high_freq_fraction": 0.0,
                "low_freq_ratio": 0.0,
                "low_mid_ratio": 0.0,
                "mid_high_ratio": 0.0,
                "flatness_high": 1.0,
                "spectral_slope": 0.0,
                "avg_power": np.zeros(n_fft // 2 + 1, dtype=np.float64),
            }

        n_steps = (zero_mean_samples.size - n_fft) // hop + 1
        hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft))
        frames = np.lib.stride_tricks.sliding_window_view(zero_mean_samples, n_fft)[::hop][:n_steps]
        specs = np.fft.rfft(frames.astype(np.float64) * hann, axis=1)
        powers = specs.real ** 2 + specs.imag ** 2
        avg_power = np.sum(powers, axis=0) / (max(1, n_steps) * float(n_fft))
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

        m_total = (freqs >= 50.0) & (freqs <= 10000.0)
        m_low = (freqs >= 50.0) & (freqs <= 300.0)
        m_low_mid = (freqs >= 100.0) & (freqs <= 1500.0)
        m_high = (freqs >= 4000.0) & (freqs <= 10000.0)
        m_mid_high = (freqs >= 1000.0) & (freqs <= 10000.0)

        acc_total = float(np.sum(avg_power[m_total]))
        denom = max(acc_total, 1e-12)
        high_frac = float(np.sum(avg_power[m_high]) / denom) if acc_total > 1e-12 else 0.0
        low_ratio = float(np.sum(avg_power[m_low]) / denom) if acc_total > 1e-12 else 0.0
        low_mid_ratio = float(np.sum(avg_power[m_low_mid]) / denom) if acc_total > 1e-12 else 0.0
        mid_high_ratio = float(np.sum(avg_power[m_mid_high]) / denom) if acc_total > 1e-12 else 0.0

        p_high = avg_power[m_high] + 1e-12
        if p_high.size > 0 and float(np.mean(p_high)) > 0.0:
            flatness_high = float(np.clip(np.exp(np.mean(np.log(p_high))) / np.mean(p_high), 0.0, 1.0))
        else:
            flatness_high = 1.0

        m_slope = (freqs >= 100.0) & (freqs <= 4000.0)
        if int(np.sum(m_slope)) > 8:
            log_f = np.log(freqs[m_slope])
            log_p = np.log(avg_power[m_slope] + 1e-12)
            slope, _, _, _, _ = scipy.stats.linregress(log_f, log_p)
            spectral_slope = float(slope)
        else:
            spectral_slope = 0.0

        return {
            "total_energy": acc_total,
            "high_freq_fraction": high_frac,
            "low_freq_ratio": low_ratio,
            "low_mid_ratio": low_mid_ratio,
            "mid_high_ratio": mid_high_ratio,
            "flatness_high": flatness_high,
            "spectral_slope": spectral_slope,
            "avg_power": avg_power,
        }

    def is_coil_whine(
        self,
        tensor: Union[np.ndarray, torch.Tensor],
        _feats: Optional[Dict[str, float]] = None
    ) -> Tuple[bool, str]:
        """
        Zwraca True, jeśli sygnał wykazuje cechy wąskopasmowego pisku przetwornicy PWM (GPU Coil Whine).
        """
        feats = _feats if _feats is not None else self.compute_features(tensor)
        is_narrowband = feats["narrowband_ratio"] > 0.22
        is_temporally_stable = feats["temporal_stability"] > 0.93
        low_transients = feats["transient_density"] < 0.012

        if is_narrowband and is_temporally_stable and low_transients:
            reason = f"Narrowband PWM tone (narrowband={feats['narrowband_ratio']:.2f}, stability={feats['temporal_stability']:.2f}, transients={feats['transient_density']:.3f})"
            return True, reason
        return False, ""

    def is_aerodynamic_fan(
        self,
        tensor: Union[np.ndarray, torch.Tensor],
        waveform: Optional[np.ndarray] = None,
        sr: int = TARGET_SR,
        _feats: Optional[Dict[str, float]] = None,
        _bands: Optional[Dict[str, Any]] = None,
        _transient_count: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """
        Zwraca True, jeśli sygnał reprezentuje ciągły szum aerodynamiczny (wentylatory PC, turbiny, odkurzacz)
        o opadającym widmie 1/f i gaussowskiej kurtozie, bez transjentów mechanicznych HDD.
        """
        if waveform is not None and len(waveform) >= 2048:
            chunk, rms = self._sanitize_zero_mean(waveform)
            if rms < 0.002:
                return False, ""

            peak = float(np.max(np.abs(chunk)))
            crest = peak / max(rms, 1e-12)
            kurt = float(scipy.stats.kurtosis(chunk, fisher=False))
            tr_count = _transient_count if _transient_count is not None else self._count_transient_peaks(chunk, sr=sr)

            # M8: crest względem sqrt(2 ln N) zamiast stałego 4.2 (mieszczącego się w rozkładzie szumu Gaussa)
            if crest >= impulsive_crest_threshold(chunk.size) or tr_count >= 1 or kurt >= 4.5:
                return False, ""

            bands = _bands if _bands is not None else self._compute_spectral_bands(chunk, sr=sr)
            if bands["total_energy"] < 1e-12:
                return False, ""

            high_ratio = bands["high_freq_fraction"]
            mid_high_ratio = bands["mid_high_ratio"]
            low_mid_ratio = bands["low_mid_ratio"]
            slope = bands["spectral_slope"]

            if high_ratio > 0.15 or mid_high_ratio > 0.50:
                return False, ""

            if slope <= -1.80 or (low_mid_ratio > 0.70 and high_ratio < 0.04 and crest < 4.0):
                reason = f"Aerodynamic fan/turbulence (slope={slope:.2f}, kurtosis={kurt:.2f}, crest={crest:.2f}, high_freq={high_ratio*100:.1f}%)"
                return True, reason
            # Brak fall-through do proxy Mel, gdy dostarczono surowy waveform
            return False, ""

        # Proxy fallback z tensora mel wyłącznie wtedy, gdy brak surowego waveformu
        feats = _feats if _feats is not None else self.compute_features(tensor)
        mel = self._prepare_mel_matrix(tensor)  # (128, 259)
        mel_mean = np.mean(mel, axis=1)
        mel_bins = np.arange(len(mel_mean))
        slope_proxy, _, _, _, _ = scipy.stats.linregress(mel_bins[10:90], mel_mean[10:90])

        if feats["transient_density"] < 0.02 and feats["temporal_stability"] > 0.80 and slope_proxy < -0.05:
            reason = f"Aerodynamic mel profile (transient_density={feats['transient_density']:.3f}, mel_slope={slope_proxy:.3f})"
            return True, reason

        return False, ""

    def is_microphone_clipped_or_distorted(
        self,
        tensor: Union[np.ndarray, torch.Tensor],
        waveform: Optional[np.ndarray] = None,
        sr: int = TARGET_SR,
        _bands: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """
        Zwraca True, jeśli sygnał wykazuje nienaturalne przesterowanie toru mikrofonowego (Hard Clipping / Flat-Tops).
        """
        if waveform is not None and len(waveform) >= 1024:
            chunk, rms = self._sanitize_zero_mean(waveform)
            if rms < 0.002:
                return False, ""

            peak = float(np.max(np.abs(chunk)))
            if peak < 0.35:
                return False, ""

            crest = peak / max(rms, 1e-12)
            is_rail = np.abs(chunk) >= (0.985 * peak)
            diff = np.diff(np.concatenate(([0], is_rail.astype(np.int8), [0])))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            run_lengths = ends - starts if len(starts) > 0 else [0]
            max_run = int(np.max(run_lengths))
            clip_ratio = float(np.mean(is_rail))

            bands = _bands if _bands is not None else self._compute_spectral_bands(chunk, sr=sr)
            flatness_high = bands["flatness_high"]
            high_e_frac = bands["high_freq_fraction"]

            if crest >= 4.5 and high_e_frac > 0.18:
                return False, ""

            if crest >= 3.2 and flatness_high > 0.18 and clip_ratio < 0.05:
                return False, ""

            if max_run >= 3 and (clip_ratio > 0.02 or crest < 2.5) and flatness_high < 0.08:
                reason = f"Microphone hard clipping (clip_ratio={clip_ratio*100:.1f}%, max_run={max_run}, crest={crest:.2f}, flatness_high={flatness_high:.4f})"
                return True, reason

        return False, ""

    def is_enterprise_spindle_windage(
        self,
        tensor: Union[np.ndarray, torch.Tensor],
        waveform: Optional[np.ndarray] = None,
        sr: int = TARGET_SR,
        _feats: Optional[Dict[str, float]] = None,
        _bands: Optional[Dict[str, Any]] = None,
        _transient_count: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """
        Zwraca True, jeśli sygnał reprezentuje ciągły szum obracających się talerzy dysku enterprise (10k / 15k RPM).
        """
        feats = _feats if _feats is not None else self.compute_features(tensor)
        if feats["temporal_stability"] < 0.80 or feats["transient_density"] > 0.12:
            return False, ""

        if waveform is not None and len(waveform) >= 4096:
            chunk, rms = self._sanitize_zero_mean(waveform)
            if rms < 0.002:
                return False, ""

            tr_count = _transient_count if _transient_count is not None else self._count_transient_peaks(chunk, sr=sr)
            if tr_count > 8:
                return False, ""

            bands = _bands if _bands is not None else self._compute_spectral_bands(chunk, sr=sr)
            if bands["high_freq_fraction"] > 0.12:
                return False, ""

            from ml.rpm_harmonics_analyzer import compute_high_res_spectrum, verify_temporal_pitch_stationarity

            freqs, spec = compute_high_res_spectrum(chunk, sr=sr, n_fft=4096)

            for f_cand in [166.7, 250.0]:
                m_f0 = (freqs >= f_cand - 6.0) & (freqs <= f_cand + 6.0)
                m_f0_bg = (freqs >= f_cand - 25.0) & (freqs <= f_cand + 25.0) & ~m_f0
                if np.sum(m_f0) == 0 or np.sum(m_f0_bg) == 0:
                    continue
                f0 = float(freqs[m_f0][np.argmax(spec[m_f0])])
                f0_peak = float(np.max(spec[m_f0]))
                f0_bg = float(np.median(spec[m_f0_bg]))
                if (f0_peak / max(f0_bg, 1e-12)) < 2.2:
                    continue

                harmonics_found = 0
                for h in [2, 3, 4, 5]:
                    target = f0 * h
                    m_h = (freqs >= target - 6.0) & (freqs <= target + 6.0)
                    m_bg = (freqs >= target - 30.0) & (freqs <= target + 30.0) & ~m_h
                    if np.sum(m_h) > 0 and np.sum(m_bg) > 0:
                        prom = float(np.max(spec[m_h]) / max(np.median(spec[m_bg]), 1e-12))
                        if prom > 1.65:
                            harmonics_found += 1
                if harmonics_found >= 2 and verify_temporal_pitch_stationarity(chunk, f0, sr=sr):
                    rpm_est = int(f0 * 60)
                    reason = f"Enterprise {rpm_est} RPM Spindle Windage (f0={f0:.1f}Hz, harmonics={harmonics_found}, stability={feats['temporal_stability']:.2f})"
                    return True, reason

        return False, ""

    def is_city_traffic_noise(
        self,
        tensor: Union[np.ndarray, torch.Tensor],
        waveform: Optional[np.ndarray] = None,
        sr: int = TARGET_SR,
        _bands: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """
        Zwraca True, jeśli sygnał reprezentuje głośny szum otoczenia miejskiego / ruchu ulicznego (50-300 Hz > 75%, >4kHz < 3.5%).
        """
        if waveform is not None and len(waveform) >= 2048:
            chunk, rms = self._sanitize_zero_mean(waveform)
            if rms < 0.002:
                return False, ""
            bands = _bands if _bands is not None else self._compute_spectral_bands(chunk, sr=sr)
            p_sub300 = bands["low_freq_ratio"]
            p_over4k = bands["high_freq_fraction"]

            if p_sub300 > 0.75 and p_over4k < 0.035:
                reason = f"City/Traffic ambient noise (sub300={p_sub300*100:.1f}%, over4k={p_over4k*100:.2f}%)"
                return True, reason
        return False, ""

    def compute_evidence(
        self,
        tensor: Union[np.ndarray, torch.Tensor],
        waveform: Optional[np.ndarray] = None,
        rpm_result: Optional[Dict[str, Any]] = None,
        sr: int = TARGET_SR,
        with_windage: bool = True,
    ) -> Dict[str, Any]:
        """
        Cechy okna potrzebne do decyzji o wetach, niezależne od prawdopodobieństw modelu i od disabled_rules.
        Kosztowna część strażnika: ablacja CV (scripts/cv_analyze.py) liczy ją raz na okno, a decyzję
        (sanitize_with_evidence) dla każdego biasu i każdej wyłączonej reguły.
        with_windage=False pomija test enterprise windage (potrzebny tylko, gdy dominuje scratching > 0.25).
        """
        has_waveform = waveform is not None and len(waveform) >= 1024
        chunk_zm: Optional[np.ndarray] = None
        rms = 0.0
        crest_factor = 0.0
        kurt = 3.0
        transient_count = 0
        bands: Optional[Dict[str, Any]] = None

        if has_waveform:
            chunk_zm, rms = self._sanitize_zero_mean(waveform)
            if rms < 0.002:
                return {"silent": True, "rms": rms}

            peak = float(np.max(np.abs(chunk_zm)))
            crest_factor = peak / max(rms, 1e-12)
            kurt = float(scipy.stats.kurtosis(chunk_zm, fisher=False))
            transient_count = self._count_transient_peaks(chunk_zm, sr=sr)
            bands = self._compute_spectral_bands(chunk_zm, sr=sr)

        # Opcjonalna automatyczna integracja z analizą RPM / pisków stojana (czysty import pakietowy)
        if rpm_result is None and has_waveform:
            from ml.rpm_harmonics_analyzer import analyze_frequency_peaks
            rpm_result = analyze_frequency_peaks(chunk_zm, sr=sr)

        feats = self.compute_features(tensor)
        windage = None
        if with_windage:
            windage = self.is_enterprise_spindle_windage(
                tensor, waveform=chunk_zm, sr=sr, _feats=feats, _bands=bands, _transient_count=transient_count
            )
        return {
            "silent": False,
            "rms": rms,
            "has_waveform": has_waveform,
            "n_samples": int(chunk_zm.size) if chunk_zm is not None else 0,
            "crest_factor": crest_factor,
            "kurtosis": kurt,
            "transient_count": transient_count,
            "high_freq_fraction": bands["high_freq_fraction"] if bands is not None else 0.0,
            "has_rotation": bool(rpm_result.get("has_rotation", False)) if rpm_result else False,
            "has_stall_tone": bool(
                rpm_result.get("has_stall_beep", False) and rpm_result.get("stall_beep_freq_hz", 0.0) >= 1050.0
            ) if rpm_result else False,
            "coil_whine": self.is_coil_whine(tensor, _feats=feats),
            "fan": self.is_aerodynamic_fan(
                tensor, waveform=chunk_zm, sr=sr, _feats=feats, _bands=bands, _transient_count=transient_count
            ),
            "city": self.is_city_traffic_noise(tensor, waveform=chunk_zm, sr=sr, _bands=bands),
            "windage": windage,
        }

    @staticmethod
    def _prepare_probs(probs, classes: Optional[Sequence[str]]) -> Tuple[np.ndarray, list]:
        """Prawdopodobieństwa jako float32 (niefinityczne = 0) i sprawdzona kolejność klas."""
        if isinstance(probs, torch.Tensor):
            p = probs.detach().cpu().numpy().flatten().astype(np.float32)
        else:
            p = np.array(probs, dtype=np.float32).flatten()
        p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        order = list(CLASSES) if classes is None else list(classes)
        if sorted(order) != sorted(CLASSES):
            raise ValueError(f"classes musi być permutacją {CLASSES}, otrzymano {order}")
        if p.size != len(order):
            raise ValueError(f"probs ma {p.size} elementów, a classes {len(order)}")
        return p, order

    @staticmethod
    def _windage_applies(p: np.ndarray, order: list) -> bool:
        """Reguła windage działa tylko, gdy scratching > 0.25 i dominuje nad clicking i beeping."""
        s = p[order.index("scratching")]
        return bool(s > 0.25 and s > max(p[order.index("clicking")], p[order.index("beeping")]))

    def protect_and_sanitize_predictions(
        self,
        probs: Union[np.ndarray, torch.Tensor],
        tensor: Union[np.ndarray, torch.Tensor],
        waveform: Optional[np.ndarray] = None,
        rpm_result: Optional[Dict[str, Any]] = None,
        sr: int = TARGET_SR,
        pre_boost_waveform: Optional[np.ndarray] = None,
        classes: Optional[Sequence[str]] = None,
    ) -> Tuple[np.ndarray, bool, str]:
        """
        Weryfikuje predykcję modelu (parytet z DspPhysicalGuard.java):
        stosuje bramkę ciszy oraz 3 kumulatywne weta per klasa (clicking, scratching, beeping); clipping nie weta.

        pre_boost_waveform: próbki sprzed sourcePreGain/Auto-Gain; obecnie nieużywane (clipping nie weta od 2026-12-21),
        zostawione dla zgodności wywołań.

        classes: kolejność klas w `probs` (domyślnie CLASSES). Musi zawierać dokładnie te same 4 klasy.
        Niefinityczne wartości `probs` (NaN, ±inf) są zerowane, jak w LegacyCnnDetector.java:143.
        """
        p, order = self._prepare_probs(probs, classes)
        evidence = self.compute_evidence(tensor, waveform=waveform, rpm_result=rpm_result, sr=sr,
                                         with_windage=self._windage_applies(p, order))
        return self.sanitize_with_evidence(p, evidence, classes=classes)

    def sanitize_with_evidence(
        self,
        probs: Union[np.ndarray, torch.Tensor],
        evidence: Dict[str, Any],
        classes: Optional[Sequence[str]] = None,
    ) -> Tuple[np.ndarray, bool, str]:
        """Decyzja o wetach dla gotowych cech okna (compute_evidence); jedyna implementacja reguł w Pythonie."""
        p, order = self._prepare_probs(probs, classes)
        normal_idx = order.index("normal")
        scratching_idx = order.index("scratching")
        clicking_idx = order.index("clicking")
        beeping_idx = order.index("beeping")

        if evidence["silent"]:
            silent_probs = np.zeros_like(p, dtype=np.float32)
            silent_probs[normal_idx] = 1.0
            return silent_probs, True, f"Cisza / brak sygnału (RMS={evidence['rms']:.5f} < 0.002)"

        has_waveform = evidence["has_waveform"]
        crest_factor = evidence["crest_factor"]
        kurt = evidence["kurtosis"]
        transient_count = evidence["transient_count"]
        high_freq_frac = evidence["high_freq_fraction"]
        has_normal_rotation = evidence["has_rotation"]
        has_stall_tone = evidence["has_stall_tone"]
        is_cw, reason_cw = evidence["coil_whine"]
        is_fan, reason_fan = evidence["fan"]
        is_city, reason_city = evidence["city"]
        is_ent, reason_ent = False, ""
        if self._windage_applies(p, order):
            if evidence["windage"] is None:
                raise ValueError("evidence bez testu windage (compute_evidence(with_windage=False)), a reguła go wymaga")
            is_ent, reason_ent = evidence["windage"]

        # Ablacja (domyślnie nic nie jest wyłączone; aplikacja nie ma tego przełącznika).
        if self.disabled_rules:
            is_fan = is_fan and "fan" not in self.disabled_rules
            is_city = is_city and "city" not in self.disabled_rules
            is_ent = is_ent and "windage" not in self.disabled_rules
            is_cw = is_cw and "coil_whine" not in self.disabled_rules
            has_normal_rotation = has_normal_rotation and "rotation_beep" not in self.disabled_rules

        # Clipping nie weta (TODO 2026-12-21: 0% okien na danych, 0/15 przesterowanych klików po filtrze
        # i decymacji; parytet z DspPhysicalGuard.java).

        new_p = np.copy(p)
        reasons = []
        triggered = False

        # WETO 1: CLICKING (parytet z DspPhysicalGuard.java + Fala 4c)
        if has_waveform:
            # M8: transjent musi być impulsowy (crest ponad oczekiwane maksimum Gaussa lub kurtoza > 3.5);
            # sam licznik transjentów fałszywie reaguje na kolorowy szum Gaussa (np. wentylator 1/f^2).
            has_clicking_transients = transient_count >= 1 and (
                crest_factor >= impulsive_crest_threshold(evidence["n_samples"]) or kurt >= IMPULSIVE_KURTOSIS
            )
            no_impulse_veto = self.veto_clicking_without_impulse and not has_clicking_transients
            city_click_false_alarm = is_city and (
                crest_factor < 4.0 or (crest_factor < 5.0 and kurt < 4.5 and high_freq_frac < 0.005)
            )
            veto_clicking_cond = no_impulse_veto or is_fan or city_click_false_alarm
        else:
            veto_clicking_cond = is_fan

        if veto_clicking_cond and new_p[clicking_idx] > 0.05:
            triggered = True
            stolen = new_p[clicking_idx] - 0.01
            new_p[clicking_idx] = 0.01
            new_p[normal_idx] += stolen
            detail = reason_fan if is_fan else (reason_city if city_click_false_alarm else f"CF={crest_factor:.2f}, transients={transient_count}")
            reasons.append(f"Odrzucono klikanie ({detail})")

        # WETO 2: SCRATCHING (parytet z DspPhysicalGuard.java)
        veto_scratching_cond = (
            is_cw
            or is_ent
            or (is_city and new_p[scratching_idx] < 0.40)
            or (is_fan and (not has_waveform or high_freq_frac < 0.15))
        )
        if veto_scratching_cond and new_p[scratching_idx] > 0.05:
            triggered = True
            stolen = new_p[scratching_idx] - 0.01
            new_p[scratching_idx] = 0.01
            new_p[normal_idx] += stolen
            detail = reason_cw if is_cw else (reason_ent if is_ent else (reason_fan if is_fan else reason_city))
            reasons.append(f"Odrzucono drapanie ({detail})")

        # WETO 3: BEEPING (parytet z DspPhysicalGuard.java:401-417)
        veto_beeping_cond = (
            has_normal_rotation
            or ((not has_stall_tone) and is_fan)
            or ((not has_stall_tone) and is_city)
        )
        if veto_beeping_cond and new_p[beeping_idx] > 0.05:
            triggered = True
            stolen = new_p[beeping_idx] - 0.01
            new_p[beeping_idx] = 0.01
            new_p[normal_idx] += stolen
            detail = "Potwierdzona rotacja RPM" if has_normal_rotation else (reason_fan if is_fan else reason_city)
            reasons.append(f"Odrzucono pisk stojana ({detail})")

        if not triggered:
            return p, False, ""

        new_p = np.where(np.isfinite(new_p), np.maximum(new_p, 0.0), 0.0)
        total_sum = float(np.sum(new_p))
        if total_sum > 1e-8:
            new_p = new_p / total_sum
        return new_p.astype(np.float32), True, "; ".join(reasons)
