"""
Moduł analizy pików częstotliwościowych i detekcji harmonicznych RPM dla dysków HDD.
Single Source of Truth: ADR-001, fizyka akustyczna HDD & AGENTS.md

Funkcjonalności:
1. Detekcja fundamentalnej częstotliwości obrotowej silnika wrzeciona:
   - 5400 RPM -> f0 = 90.0 Hz (+/- 1.5 Hz)
   - 7200 RPM -> f0 = 120.0 Hz (+/- 1.8 Hz)
   - 10000 RPM -> f0 = 166.7 Hz (+/- 2.5 Hz)
2. Analiza grzebienia harmonicznego (Harmonic Comb Analysis):
   - Weryfikacja obecności składowych k * f0 (2x, 3x, 4x, 6x, 12x)
3. Test stacjonarności częstotliwości (odrzucanie głosu ludzkiego z wibrato i intonacją)
4. Obliczenie współczynnika wyrazistości harmonicznej (Harmonic Prominence Ratio)
5. Dyskryminacja: Zdrowy HDD (5400/7200) vs Wentylator PC vs Głos vs Awaria (Brak rotacji / Zablokowanie)
"""

from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import scipy.signal as signal

TARGET_SR = 22050

# M7 (audyt 2026-12-16): minimalny udział mocy tonu stall beep (piku +/-2 biny po odjęciu tła lokalnego)
# w mocy pasma 50-10000 Hz. 1% = -20 dB: ton -27 dB względem szumu (0.2%) jest odrzucany z marginesem 7 dB.
# Metryka jest bezwymiarowa, więc nie zależy od skali Welcha (Python /n_fft vs Java, L4).
STALL_TONE_MIN_POWER_FRACTION = 0.01
STALL_BAND_MIN_HZ = 1050.0
STALL_BAND_MAX_HZ = 3500.0

# Podokno testu stacjonarności o odchyleniu < 0.1% RMS całego okna (cyfrowa cisza, wycięty fragment) nie ma f0:
# maksimum widma wyznacza tam błąd zaokrągleń, inny w Javie i Pythonie. Takie okno nie potwierdza obrotów (samo
# pominięcie podokna dawało fałszywe 5400/15000 RPM w nagraniu pisku z przerwami). Próg względny: aplikacja wzmacnia sygnał.
SILENT_SUBWINDOW_REL_STD = 1e-3

# Profile prędkości obrotowych HDD z dynamicznym oknem śledzenia częstotliwości podstawowej
RPM_PROFILES = {
    "5400_rpm": {
        "nominal_rpm": 5400,
        "f0": 90.0,
        "f_range": (85.5, 94.5),  # +/- 4.5 Hz (tolerancja degradacji łożysk)
        "multipliers": [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0, 10.0, 12.0],
    },
    "7200_rpm": {
        "nominal_rpm": 7200,
        "f0": 120.0,
        "f_range": (114.0, 126.0),  # +/- 6.0 Hz (tolerancja degradacji łożysk)
        "multipliers": [2.0, 3.0, 4.0, 5.0, 6.0, 9.0, 12.0],
    },
    "10000_rpm": {
        "nominal_rpm": 10000,
        "f0": 166.67,
        "f_range": (160.67, 172.67),
        "multipliers": [2.0, 3.0, 4.0, 5.0, 6.0, 12.0],
    },
    "15000_rpm": {
        "nominal_rpm": 15000,
        "f0": 250.0,
        "f_range": (243.5, 256.5),
        "multipliers": [2.0, 3.0, 4.0, 5.0, 6.0],
    },
}


def _sanitize_zero_mean(y: np.ndarray) -> Tuple[np.ndarray, float]:
    """Usuwa NaN/Inf oraz DC offset i zwraca (y_clean, zero_mean_rms)."""
    arr = np.asarray(y, dtype=np.float32)
    if arr.size == 0:
        return arr, 0.0
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = arr - float(np.mean(arr))
    rms = float(np.sqrt(np.mean(arr ** 2)))
    return arr, rms


def _interpolate_peak_freq_hz(spec: np.ndarray, peak_bin: int, bin_width: float) -> float:
    """Paraboliczna interpolacja szczytu widma z kontrolą lokalnego maksimum."""
    if peak_bin <= 0 or peak_bin >= len(spec) - 1:
        return float(peak_bin * bin_width)
    alpha = float(spec[peak_bin - 1])
    beta = float(spec[peak_bin])
    gamma = float(spec[peak_bin + 1])
    denom = 2.0 * (2.0 * beta - alpha - gamma)
    if beta >= alpha and beta >= gamma and denom > 1e-12:
        delta = max(-0.5, min(0.5, (gamma - alpha) / denom))
    else:
        delta = 0.0
    return float((peak_bin + delta) * bin_width)


def compute_welch_avg_and_max_spectra(
    y: np.ndarray,
    sr: int = TARGET_SR,
    n_fft: int = 8192
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Oblicza widmo średnie Welcha oraz widmo Max-Hold (parytet z RpmHarmonicsAnalyzer.java).
    """
    arr = np.nan_to_num(np.asarray(y, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0:
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        zeros = np.zeros_like(freqs, dtype=np.float32)
        return freqs, zeros, zeros

    arr = arr - float(np.mean(arr))
    hann = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft))).astype(np.float64)
    hop = n_fft // 2

    if len(arr) < n_fft:
        padded = np.zeros(n_fft, dtype=np.float64)
        padded[:len(arr)] = arr
        spec_c = np.fft.rfft(padded * hann)
        pwr = (spec_c.real ** 2 + spec_c.imag ** 2) / float(n_fft)
        amp = np.sqrt(pwr).astype(np.float32)
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        return freqs, amp, amp.copy()

    n_segs = (len(arr) - n_fft) // hop + 1
    avg_pwr = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    max_pwr = np.zeros(n_fft // 2 + 1, dtype=np.float64)

    for s in range(n_segs):
        off = s * hop
        seg = arr[off:off + n_fft].astype(np.float64) * hann
        spec_c = np.fft.rfft(seg)
        pwr = spec_c.real ** 2 + spec_c.imag ** 2
        avg_pwr += pwr
        max_pwr = np.maximum(max_pwr, pwr)

    avg_spec = np.sqrt(avg_pwr / (max(1, n_segs) * float(n_fft))).astype(np.float32)
    max_spec = np.sqrt(max_pwr / float(n_fft)).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    return freqs, avg_spec, max_spec


def compute_high_res_spectrum(y: np.ndarray, sr: int = TARGET_SR, n_fft: int = 8192) -> Tuple[np.ndarray, np.ndarray]:
    """Oblicza uśrednione widmo amplitudowe Welcha (domyślnie n_fft=8192, krok ~2.69 Hz przy 22050 Hz)."""
    freqs, avg_spec, _ = compute_welch_avg_and_max_spectra(y, sr=sr, n_fft=n_fft)
    return freqs, avg_spec


def _compute_local_median_background(
    spec: np.ndarray,
    freqs: np.ndarray,
    center_freq: float,
    radius_hz: float,
    exclude_hz: float
) -> float:
    mask = (freqs >= center_freq - radius_hz) & (freqs <= center_freq + radius_hz) & (np.abs(freqs - center_freq) > exclude_hz)
    vals = spec[mask]
    return float(np.median(vals)) if vals.size > 0 else 1e-6


def _is_mains_hum_confounder(
    spec: np.ndarray,
    freqs: np.ndarray,
    nominal_rpm: int,
    f0_peak_val: float
) -> bool:
    """Odrzuca przydźwięk sieciowy (60 Hz -> 120 Hz; 50/100 Hz -> 250 Hz)."""
    if nominal_rpm == 7200:
        bin_60 = int(np.argmin(np.abs(freqs - 60.0)))
        if 1 <= bin_60 < len(spec) - 1:
            bg_60 = _compute_local_median_background(spec, freqs, float(freqs[bin_60]), 20.0, 5.5)
            if (spec[bin_60] / max(bg_60, 1e-6)) >= 3.0 and spec[bin_60] >= 0.75 * f0_peak_val:
                return True
    elif nominal_rpm == 15000:
        bin_50 = int(np.argmin(np.abs(freqs - 50.0)))
        bin_100 = int(np.argmin(np.abs(freqs - 100.0)))
        if 1 <= bin_50 < len(spec) - 1 and 1 <= bin_100 < len(spec) - 1:
            p50 = spec[bin_50] / max(_compute_local_median_background(spec, freqs, float(freqs[bin_50]), 20.0, 5.5), 1e-6)
            p100 = spec[bin_100] / max(_compute_local_median_background(spec, freqs, float(freqs[bin_100]), 20.0, 5.5), 1e-6)
            if p50 >= 3.0 and p100 >= 2.5:
                return True
    return False


def evaluate_harmonic_comb(
    freqs: np.ndarray,
    spec: np.ndarray,
    f0_target: float,
    f_range: Tuple[float, float],
    multipliers: List[float],
    bandwidth_hz: float = 3.5,
    sr: int = TARGET_SR,
    nominal_rpm: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Dynamic Harmonic Tracking via Pitch Harmonizer (parytet z RpmHarmonicsAnalyzer.java):
    Wyszukuje optymalny f0 w przedziale f_range z interpolacją paraboliczną,
    a następnie dynamicznie śledzi wyższe harmoniczne h_freq = m * f0_exact_freq.
    """
    total_energy = float(np.sum(spec ** 2)) + 1e-12
    bin_width = float(freqs[1] - freqs[0]) if len(freqs) > 1 else (float(sr) / 4096.0)

    # 1. Sprawdzenie piku podstawowego f0 w dynamicznym oknie f_range
    f_min, f_max = f_range
    idx_f0 = np.where((freqs >= f_min) & (freqs <= f_max))[0]
    if len(idx_f0) == 0:
        return {"detected": False, "score": 0.0, "f0_found": 0.0, "prominence": 0.0}

    # Preferuj prawdziwe lokalne maksimum, fallback do maksimum w przedziale
    best_f0_bin = int(idx_f0[0])
    f0_peak_val = 0.0
    found_local_peak = False
    for b in idx_f0:
        bi = int(b)
        if 1 <= bi < len(spec) - 1 and spec[bi] >= spec[bi - 1] and spec[bi] >= spec[bi + 1]:
            if not found_local_peak or spec[bi] > f0_peak_val:
                found_local_peak = True
                f0_peak_val = float(spec[bi])
                best_f0_bin = bi
        elif not found_local_peak and spec[bi] > f0_peak_val:
            f0_peak_val = float(spec[bi])
            best_f0_bin = bi

    f0_exact_freq = _interpolate_peak_freq_hz(spec, best_f0_bin, bin_width)

    if nominal_rpm is None:
        nominal_rpm = int(round(f0_target * 60.0))
    if _is_mains_hum_confounder(spec, freqs, nominal_rpm, f0_peak_val):
        return {
            "detected": False,
            "score": 0.0,
            "f0_found": float(f0_exact_freq),
            "f0_prominence": 0.0,
            "f0_sharpness": 1.0,
            "harmonics_matched": 0,
            "harmonics_total": len(multipliers),
            "harmonic_energy_ratio": 0.0,
        }

    # Tło lokalne wokół f0 (poza pasmem piku)
    local_bg = _compute_local_median_background(spec, freqs, float(freqs[best_f0_bin]), 25.0, bandwidth_hz)
    f0_prominence = f0_peak_val / max(local_bg, 1e-6)

    # 2. Dynamiczne śledzenie wyższych harmonicznych proporcjonalnie do f0_exact_freq
    harmonic_hits = 0
    harmonic_energy = f0_peak_val ** 2
    has_2nd_harmonic_hit = False
    spec_mean = float(np.mean(spec))

    for m in multipliers:
        h_freq = f0_exact_freq * m
        if h_freq >= (float(sr) / 2.0) - 60.0:
            continue

        h_tol = max(bandwidth_hz * 1.5, h_freq * 0.025)
        idx_h = np.where((freqs >= h_freq - h_tol) & (freqs <= h_freq + h_tol))[0]
        if len(idx_h) > 0:
            h_peak = float(np.max(spec[idx_h]))
            h_bg_window = max(40.0, h_tol * 2.0)
            h_bg_idx = np.where((freqs >= h_freq - h_bg_window) & (freqs <= h_freq + h_bg_window))[0]
            h_bg_idx = h_bg_idx[np.abs(freqs[h_bg_idx] - h_freq) > h_tol]
            h_bg = float(np.median(spec[h_bg_idx])) if len(h_bg_idx) > 0 else 1e-6

            if (h_peak / max(h_bg, 1e-6) > 1.6) and (h_peak > spec_mean * 0.05):
                harmonic_hits += 1
                harmonic_energy += h_peak ** 2
                if abs(m - 2.0) < 0.01:
                    has_2nd_harmonic_hit = True

    # Wyznaczenie ostrości piku f0 względem bocznych ramion (+/- 2 biny widma)
    if best_f0_bin >= 2 and best_f0_bin + 2 < len(spec):
        skirt = (float(spec[best_f0_bin - 2]) + float(spec[best_f0_bin + 2])) / 2.0
        f0_sharpness = float(f0_peak_val / max(skirt, 1e-9))
    else:
        f0_sharpness = 1.0

    comb_score = (min(f0_prominence, 10.0) * 0.4) + (harmonic_hits / len(multipliers) * 6.0)
    energy_ratio = float(harmonic_energy / total_energy)

    multi_hit_comb = (
        harmonic_hits >= 2
        and comb_score >= 3.0
        and (
            f0_prominence >= 2.2
            or (f0_prominence >= 1.8 and harmonic_hits >= 3 and comb_score >= 3.8)
        )
    )
    single_2nd_harmonic_comb = (
        harmonic_hits >= 1
        and has_2nd_harmonic_hit
        and f0_prominence >= 3.0
        and comb_score >= 3.0
        and f0_sharpness >= 6.0
    )

    comb_detected = (
        (multi_hit_comb or single_2nd_harmonic_comb)
        and (energy_ratio >= 0.005 or harmonic_hits >= 4)
    )

    return {
        "detected": bool(comb_detected),
        "score": float(comb_score),
        "f0_found": float(f0_exact_freq),
        "f0_prominence": float(f0_prominence),
        "f0_sharpness": float(f0_sharpness),
        "harmonics_matched": int(harmonic_hits),
        "harmonics_total": len(multipliers),
        "harmonic_energy_ratio": float(harmonic_energy / total_energy)
    }


def verify_temporal_pitch_stationarity(
    y: np.ndarray,
    f0_found: float,
    sr: int = TARGET_SR,
    max_delta_hz: float = 1.5,
    n_fft: int = 4096
) -> bool:
    """
    Weryfikacja stacjonarności częstotliwości podstawowej f0 w czasie (podokno z cyfrową ciszą = brak potwierdzenia).
    """
    if len(y) < sr * 2.5:
        return True

    y_clean, rms = _sanitize_zero_mean(y)
    offsets = [0, int(0.37 * sr), int(0.83 * sr), int(1.41 * sr), int(2.11 * sr)]
    hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft))
    bin_width = sr / n_fft

    k_min = max(1, int(np.floor((f0_found - 5.0) / bin_width)))
    k_max = min(n_fft // 2 - 2, int(np.ceil((f0_found + 5.0) / bin_width)))
    if k_min > k_max:
        k_min = max(1, int(np.round((f0_found - 5.0) / bin_width)))
        k_max = min(n_fft // 2 - 2, int(np.round((f0_found + 5.0) / bin_width)))

    f_subs = []
    for off in offsets:
        if off + n_fft > len(y_clean):
            continue
        sub = y_clean[off:off + n_fft].astype(np.float64)
        # Odchylenie, nie RMS: po odjęciu globalnej średniej cyfrowa cisza jest stałą -mean, a nie zerem.
        if float(np.std(sub)) < SILENT_SUBWINDOW_REL_STD * rms:
            return False
        chunk = sub * hann
        spec = np.abs(np.fft.rfft(chunk, n=n_fft))

        k_peak = k_min + int(np.argmax(spec[k_min:k_max + 1]))
        f_sub = _interpolate_peak_freq_hz(spec, k_peak, bin_width)
        f_subs.append(f_sub)

    if len(f_subs) < 3:
        return True

    delta_f = max(f_subs) - min(f_subs)
    return bool(delta_f <= max_delta_hz)


def _detect_stall_beep_freq(
    spec: np.ndarray,
    freqs: np.ndarray,
    mean_energy: float,
    min_prominence: float
) -> float:
    """
    Pasmowa detekcja pisku stojana (1050-3500 Hz) zgodna z RpmHarmonicsAnalyzer.java.

    L3: przeszukiwane są biny floor(1050/bw)..ceil(3500/bw), a pik jest przyjmowany tylko wtedy,
    gdy jego częstotliwość po interpolacji parabolicznej leży w [1050, 3500] Hz (ton 1051 Hz ma
    maksimum w binie 390 = 1049.7 Hz, więc samo ceil(1050/bw) by go zgubiło).
    M7: pik musi nieść >= STALL_TONE_MIN_POWER_FRACTION mocy pasma 50-10000 Hz (po odjęciu tła).
    """
    bin_width = float(freqs[1] - freqs[0]) if len(freqs) > 1 else (TARGET_SR / 4096.0)
    m_band = (freqs >= STALL_BAND_MIN_HZ) & (freqs <= STALL_BAND_MAX_HZ)
    total_e = float(np.sum(spec ** 2)) + 1e-12
    if float(np.sum(spec[m_band] ** 2)) / total_e < 0.005:
        return 0.0

    power = spec.astype(np.float64) ** 2
    m_total = (freqs >= 50.0) & (freqs <= 10000.0)
    total_band_power = float(np.sum(power[m_total]))
    if total_band_power <= 0.0:
        return 0.0

    bin_min = max(3, int(np.floor(STALL_BAND_MIN_HZ / bin_width)))
    bin_max = min(len(spec) - 3, int(np.ceil(STALL_BAND_MAX_HZ / bin_width)))
    max_peak_val = 0.0
    max_peak_bin = -1
    max_peak_freq = 0.0

    for b in range(bin_min, bin_max + 1):
        val = float(spec[b])
        if val > max_peak_val and val > mean_energy * 2.0 and val > spec[b - 1] and val > spec[b + 1]:
            peak_freq = _interpolate_peak_freq_hz(spec, b, bin_width)
            if peak_freq < STALL_BAND_MIN_HZ or peak_freq > STALL_BAND_MAX_HZ:
                continue
            bg_low = max(0, b - 12)
            bg_high = min(len(spec) - 1, b + 12)
            bg_vals = [float(spec[k]) for k in range(bg_low, bg_high + 1) if abs(k - b) > 2]
            local_bg = float(np.median(bg_vals)) if bg_vals else mean_energy
            if (val / max(local_bg, 1e-12)) < min_prominence:
                continue
            tone_power = float(np.sum(power[b - 2:b + 3])) - 5.0 * local_bg * local_bg
            if tone_power < STALL_TONE_MIN_POWER_FRACTION * total_band_power:
                continue
            max_peak_val = val
            max_peak_bin = b
            max_peak_freq = peak_freq

    if max_peak_bin <= 0:
        return 0.0
    return float(max_peak_freq)


def analyze_frequency_peaks(y: np.ndarray, sr: int = TARGET_SR) -> Dict[str, Any]:
    """
    Główna funkcja analizy częstotliwościowej nagrania audio (parytet z RpmHarmonicsAnalyzer.java).
    """
    y_clean, rms = _sanitize_zero_mean(y)
    if not np.isfinite(rms) or rms < 0.002 or y_clean.size == 0:
        return {
            "status": "SILENCE",
            "detected_rpm": None,
            "rpm_confidence": 0.0,
            "has_rotation": False,
            "has_stall_beep": False,
            "stall_beep_freq_hz": 0.0,
            "rms": rms if np.isfinite(rms) else 0.0,
            "dominant_peaks": []
        }

    freqs, avg_spec, max_spec = compute_welch_avg_and_max_spectra(y_clean, sr=sr, n_fft=8192)

    # 1. Weryfikacja profili RPM z dynamicznym śledzeniem harmonicznych
    best_rpm = None
    best_rpm_data = None
    best_score = 0.0

    for rpm_key, profile in RPM_PROFILES.items():
        res = evaluate_harmonic_comb(
            freqs,
            avg_spec,
            profile["f0"],
            profile["f_range"],
            profile["multipliers"],
            sr=sr,
            nominal_rpm=profile["nominal_rpm"],
        )
        if res["detected"] and res["score"] > best_score:
            best_score = res["score"]
            best_rpm = rpm_key
            best_rpm_data = res

    # Weryfikacja stacjonarności rotacji wrzeciona (odrzucenie modulacji głosu i syren)
    if best_rpm is not None and best_rpm_data is not None:
        f0_detected = best_rpm_data["f0_found"]
        if not verify_temporal_pitch_stationarity(y_clean, f0_detected, sr=sr):
            best_rpm = None
            best_rpm_data = None
            best_score = 0.0

    # 2. Wykrywanie dominujących ostrych pików w całym paśmie (diagnostyka)
    peaks, properties = signal.find_peaks(avg_spec, prominence=np.mean(avg_spec) * 2.5, distance=8)
    top_peaks = []
    if len(peaks) > 0:
        sorted_indices = np.argsort(avg_spec[peaks])[::-1][:8]
        for idx in sorted_indices:
            p_idx = peaks[idx]
            top_peaks.append({
                "frequency_hz": round(float(freqs[p_idx]), 1),
                "amplitude": float(avg_spec[p_idx]),
                "prominence": round(float(properties["prominences"][idx]), 4)
            })

    # 3. Sprawdzenie charakteru sygnału
    has_hdd_rotation = (best_rpm is not None)

    # 4. Pasmowy test obecności pisku stojana (Stall Beep 1050-3500 Hz) na avg i max_spec
    has_high_stall_beep = False
    stall_beep_freq = 0.0
    if not has_hdd_rotation:
        mean_avg = float(np.mean(avg_spec))
        stall_beep_freq = _detect_stall_beep_freq(avg_spec, freqs, mean_avg, 2.0)
        if stall_beep_freq <= 0.0:
            mean_max = float(np.mean(max_spec))
            stall_beep_freq = _detect_stall_beep_freq(max_spec, freqs, mean_max, 2.5)
        has_high_stall_beep = (stall_beep_freq > 0.0)

    return {
        "status": "ANALYZED",
        "rms": round(rms, 5),
        "detected_rpm": best_rpm,
        "rpm_nominal": RPM_PROFILES[best_rpm]["nominal_rpm"] if best_rpm else None,
        "rpm_confidence": round(min(best_score / 10.0, 1.0), 3) if best_rpm else 0.0,
        "rpm_details": best_rpm_data,
        "has_rotation": has_hdd_rotation,
        "has_stall_beep": has_high_stall_beep,
        "stall_beep_freq_hz": round(stall_beep_freq, 1),
        "dominant_peaks": top_peaks
    }
