"""
Hybrydowy system diagnostyki akustycznej Acoustic HDD Sentinel.
Łączy:
1. Fizyczny analizator pików częstotliwościowych i grzebienia harmonicznego RPM (ml/rpm_harmonics_analyzer.py)
2. Filtr odrzucania dźwięków otoczenia komputera (wentylatory, mowa, tło PC ~45 dB SPL)
3. Głęboki model 2D CNN dla precyzyjnej klasyfikacji specyficznych uszkodzeń mechanicznych

Zgodność: ADR-001, fizyka akustyczna HDD, wymagania testowe w tests/.

UWAGA (H3): fuzja badawcza, NIE logika aplikacji. Aplikacja (MainViewModel.java) zawsze stosuje strażnika DSP
i alarmuje przy P(fault) >= 0.70, bez gałęzi A-D. Decyzję produktową odwzorowuje
ml/app_parity.py::diagnose_chunk_app_parity.
"""

from typing import Dict, Any, List, Optional, Union
import numpy as np
import torch

from ml.rpm_harmonics_analyzer import analyze_frequency_peaks, TARGET_SR
from ml.hdd_audio_encoder import encode_audio_chunk
from ml.model_cnn import AcousticHddSentinelCNN
from ml.dsp_adversarial_guard import DSPAdversarialGuard, impulsive_crest_threshold


class HybridAcousticSentinel:
    def __init__(
        self,
        model_weights_path: Optional[str] = None,
        num_classes: int = 4,
        device: Optional[Union[torch.device, str]] = None
    ):
        self.sr = TARGET_SR
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.classes = ["beeping", "clicking", "normal", "scratching"]

        if model_weights_path is not None:
            try:
                cp = torch.load(model_weights_path, map_location="cpu", weights_only=True)
                state = cp["state_dict"] if isinstance(cp, dict) and "state_dict" in cp else cp
                use_smpc = bool(cp.get("use_smpc", False)) if isinstance(cp, dict) else False
                if isinstance(state, dict) and "use_smpc_head" in state:
                    use_smpc = bool(state["use_smpc_head"].item())
                sub_t = state.get("smpc_prototypes") if isinstance(state, dict) else None
                smpc_subcenters = int(sub_t.shape[1]) if sub_t is not None and sub_t.ndim == 3 else 3
                if isinstance(cp, dict) and "classes" in cp:
                    self.classes = cp["classes"]
                    num_classes = len(self.classes)

                self.cnn_model = AcousticHddSentinelCNN(
                    num_classes=num_classes,
                    use_smpc_head=use_smpc,
                    smpc_subcenters=smpc_subcenters,
                )
                self.cnn_model.load_state_dict(state, strict=True)
                if isinstance(cp, dict) and "open_set_calibrated" in cp:
                    self.cnn_model.use_open_set.fill_(bool(cp["open_set_calibrated"]))
                elif not (isinstance(state, dict) and ("use_open_set" in state)):
                    self.cnn_model.use_open_set.fill_(False)
            except Exception as e:
                raise RuntimeError(f"Failed to load model weights: {e}")
        else:
            self.cnn_model = AcousticHddSentinelCNN(num_classes=num_classes)

        self.cnn_model.to(self.device)
        self.cnn_model.eval()
        self.dsp_guard = DSPAdversarialGuard()

    def diagnose_chunk(self, y_chunk: np.ndarray) -> Dict[str, Any]:
        """
        Diagnozuje pojedynczy 3-sekundowy wycinek audio:
        1. Etap DSP: Analiza pików częstotliwościowych (90 Hz / 120 Hz) i harmonicznych RPM
        2. Etap OOD / Fan Rejection: Weryfikacja, czy sygnał to nie jest po prostu szum wentylatora lub głos
        3. Etap CNN: Wnioskowanie siecią neuronową
        4. Fuzja decyzyjna (Hybrid Decision Fusion)
        """
        y_clean = np.nan_to_num(np.asarray(y_chunk, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if y_clean.size == 0:
            return {
                "decision": "SILENCE",
                "is_anomaly": False,
                "confidence": 1.0,
                "details": "Pusty bufor audio.",
                "rms": 0.0,
                "rpm_detected": None,
            }
        y_zm = y_clean - float(np.mean(y_clean))
        rms = float(np.sqrt(np.mean(y_zm ** 2)))
        if rms < 0.002:
            return {
                "decision": "SILENCE",
                "is_anomaly": False,
                "confidence": 1.0,
                "details": "Poziom dźwięku poniżej progu szumu (RMS < 0.002).",
                "rms": rms,
                "rpm_detected": None
            }

        # 1. Analiza częstotliwościowa
        peak_analysis = analyze_frequency_peaks(y_zm, sr=self.sr)

        # 2. Inferencja CNN
        tensor = encode_audio_chunk(y_zm, sr=self.sr, tensor_format="pytorch")
        first_param = next(self.cnn_model.parameters(), None)
        model_device = first_param.device if first_param is not None else self.device
        t_input = torch.from_numpy(tensor).unsqueeze(0).to(model_device)
        with torch.no_grad():
            cnn_probs = self.cnn_model(t_input)[0].detach().cpu().numpy()

        cnn_top_idx = int(np.argmax(cnn_probs))
        cnn_top_class = self.classes[cnn_top_idx]
        cnn_top_prob = float(cnn_probs[cnn_top_idx])

        # 3. Analiza transjentów (Crest Factor) i strażnik fizyczny DSP (spójnie dla każdego nie-cichego okna)
        clicking_idx = self.classes.index("clicking") if "clicking" in self.classes else 1
        normal_idx = self.classes.index("normal") if "normal" in self.classes else 2
        scratching_idx = self.classes.index("scratching") if "scratching" in self.classes else 3

        peak_val = float(np.max(np.abs(y_zm)))
        crest_factor = peak_val / (rms + 1e-9)

        if not peak_analysis["has_rotation"]:
            sanitized_probs, guard_triggered, guard_reason = self.dsp_guard.protect_and_sanitize_predictions(
                cnn_probs, tensor, waveform=y_zm, rpm_result=peak_analysis, sr=self.sr
            )
            if guard_triggered:
                cnn_probs = sanitized_probs
                cnn_top_idx = int(np.argmax(cnn_probs))
                cnn_top_class = self.classes[cnn_top_idx]
                cnn_top_prob = float(cnn_probs[cnn_top_idx])
                if not peak_analysis["has_stall_beep"] and cnn_probs[normal_idx] >= 0.50:
                    return {
                        "decision": "normal",
                        "is_anomaly": False,
                        "confidence": float(cnn_probs[normal_idx]),
                        "rpm_detected": None,
                        "mechanism": f"Odrzucono zakłócenie otoczenia/wentylatora ({guard_reason}).",
                        "cnn_probabilities": {self.classes[i]: float(cnn_probs[i]) for i in range(len(self.classes))},
                        "crest_factor": round(crest_factor, 2),
                        "rms": round(rms, 5),
                    }

        # Klikanie głowicy HDD ma crest factor powyżej maksimum szumu Gaussa (M8: ~5.5 zamiast 4.5 dla 3 s)
        # oraz wysokie prawdopodobieństwo clicking po sanityzacji DSP
        has_mechanical_clicks = (crest_factor >= impulsive_crest_threshold(y_zm.size) and cnn_probs[clicking_idx] > 0.40)

        # 4. Fuzja decyzyjna:
        # A. Jeśli wykryto stabilną rotację silnika 5400 RPM lub 7200 RPM,
        #    a brak jest silnych impulsów klikania, pewnego tarcia (scratching/clicking) ani zatarcia silnika:
        #    -> DYSK JEST ZDROWY (NORMAL)!
        has_confident_scratching = (cnn_top_class == "scratching" and cnn_top_prob >= 0.50) or (cnn_probs[scratching_idx] >= 0.50)
        has_confident_clicking = (cnn_top_class == "clicking" and cnn_top_prob >= 0.50) or (cnn_probs[clicking_idx] >= 0.50)
        if (
            peak_analysis["has_rotation"]
            and not has_mechanical_clicks
            and not peak_analysis["has_stall_beep"]
            and not has_confident_scratching
            and not has_confident_clicking
        ):
            rpm_str = peak_analysis["detected_rpm"].replace("_", " ").upper()
            return {
                "decision": "normal",
                "is_anomaly": False,
                "confidence": max(peak_analysis["rpm_confidence"], 0.85),
                "rpm_detected": peak_analysis["detected_rpm"],
                "rpm_nominal": peak_analysis["rpm_nominal"],
                "mechanism": f"Wykryto prawidłową, stabilną rotację silnika wrzeciona ({rpm_str}, f0={peak_analysis['rpm_details']['f0_found']:.1f} Hz).",
                "cnn_probabilities": {self.classes[i]: float(cnn_probs[i]) for i in range(len(self.classes))},
                "crest_factor": round(crest_factor, 2),
                "rms": round(rms, 5)
            }

        # B. Jeśli występują silne mechaniczne uderzenia głowicy (wysoki Crest Factor):
        #    -> AWARIA POZYCJONERA GŁOWIC (CLICKING)!
        if has_mechanical_clicks:
            return {
                "decision": "clicking",
                "is_anomaly": True,
                "confidence": float(cnn_probs[clicking_idx]),
                "rpm_detected": peak_analysis["detected_rpm"],
                "mechanism": f"Wykryto periodyczne uderzenia pozycjonera głowic w odbojnik (Crest Factor={crest_factor:.1f}).",
                "cnn_probabilities": {self.classes[i]: float(cnn_probs[i]) for i in range(len(self.classes))},
                "crest_factor": round(crest_factor, 2),
                "rms": round(rms, 5)
            }

        # C. Jeśli wykryto ostry pisk stojana (Stall Beep) przy braku rotacji i braku uderzeń głowic,
        #    a model CNN nie wskazuje z wysoką pewnością (>= 80%) na dźwięk normalny/wentylatora:
        #    -> ZATARCIE SILNIKA (BEEPING / SEIZED SPINDLE)!
        if peak_analysis["has_stall_beep"] and not peak_analysis["has_rotation"] and cnn_probs[normal_idx] < 0.80:
            return {
                "decision": "beeping",
                "is_anomaly": True,
                "confidence": 0.95,
                "rpm_detected": None,
                "mechanism": f"Wykryto ostry pisk stojana zatartego silnika wrzeciona (f={peak_analysis['stall_beep_freq_hz']} Hz). Brak rotacji talerzy!",
                "cnn_probabilities": {self.classes[i]: float(cnn_probs[i]) for i in range(len(self.classes))},
                "crest_factor": round(crest_factor, 2),
                "rms": round(rms, 5)
            }

        # D. Weryfikacja dźwięków otoczenia komputera (Wentylatory PC, Szum tła ~45 dB SPL):
        # Jeśli brak rotacji HDD, brak Stall Beep, brak klikania, a spektrum to szerokopasmowy szum:
        # -> Weryfikacja wielomodalnych prototypów SMPC dla 'scratching' zamiast ślepego fallbacku!
        if not peak_analysis["has_rotation"] and not has_mechanical_clicks and not peak_analysis["has_stall_beep"]:
            # Sprawdź dopasowanie do prototypów uszkodzeń SMPC
            is_validated_scratching = False
            scratching_sim = 0.0
            thresh_scratching = 0.40

            fault_classes = [c for c in self.classes if c != "normal"]
            scratch_fault_pos = fault_classes.index("scratching") if "scratching" in fault_classes else 2

            if cnn_top_class == "scratching" and cnn_top_prob >= 0.70:
                with torch.no_grad():
                    dense_feat = self.cnn_model.extract_features(t_input)
                    if hasattr(self.cnn_model, "compute_smpc_cosine_similarities"):
                        cos_sims = self.cnn_model.compute_smpc_cosine_similarities(dense_feat)
                        if cos_sims.shape[1] > scratch_fault_pos:
                            scratching_sim = float(cos_sims[0, scratch_fault_pos])
                            if hasattr(self.cnn_model, "fault_thresholds") and len(self.cnn_model.fault_thresholds) > scratch_fault_pos:
                                thresh_scratching = float(self.cnn_model.fault_thresholds[scratch_fault_pos])
                            if scratching_sim >= thresh_scratching:
                                is_validated_scratching = True

            if is_validated_scratching:
                return {
                    "decision": "scratching",
                    "is_anomaly": True,
                    "confidence": float(cnn_top_prob),
                    "rpm_detected": None,
                    "mechanism": f"Potwierdzone wielomodalne tarcie głowic o talerz (SMPC cos_sim={scratching_sim:.3f} >= {thresh_scratching:.3f}). Brak rotacji z powodu oporu mechanicznego.",
                    "cnn_probabilities": {self.classes[i]: float(cnn_probs[i]) for i in range(len(self.classes))},
                    "crest_factor": round(crest_factor, 2),
                    "rms": round(rms, 5)
                }

            if cnn_top_prob < 0.70 or cnn_top_class in ["scratching", "beeping", "clicking"]:
                return {
                    "decision": "ambient_pc",
                    "is_anomaly": False,
                    "confidence": 0.90,
                    "rpm_detected": None,
                    "mechanism": "Dźwięk tła komputera / wentylator chłodzenia. Brak charakterystycznych sygnatur fizycznych dysku HDD (odrzucono przez SMPC OOD).",
                    "cnn_probabilities": {self.classes[i]: float(cnn_probs[i]) for i in range(len(self.classes))},
                    "crest_factor": round(crest_factor, 2),
                    "rms": round(rms, 5)
                }

        # Domyślna decyzja z CNN
        return {
            "decision": cnn_top_class,
            "is_anomaly": (cnn_top_class != "normal"),
            "confidence": cnn_top_prob,
            "rpm_detected": peak_analysis["detected_rpm"],
            "mechanism": f"Klasyfikacja sieci neuronowej 2D CNN ({cnn_top_class}).",
            "cnn_probabilities": {self.classes[i]: float(cnn_probs[i]) for i in range(len(self.classes))},
            "crest_factor": round(crest_factor, 2),
            "rms": round(rms, 5)
        }
