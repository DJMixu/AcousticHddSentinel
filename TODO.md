# Zadania do wykonania — Acoustic HDD Sentinel

## [P0] Trening, kalibracja i weryfikacja modelu `smpc_v6` na oczyszczonym datasecie

### Kontekst
Po audycie i czyszczeniu nagrań (`ml/prepare_audio_dataset.py` + `ml/hdd_audio_encoder.py`):
- usunięto **11** nagrań nie-HDD / foley / syntetyków / mikrofonów kontaktowych / duplikatów (w tym przeciek `train <-> test`: `freesound_272347` <-> `hitachi_laptop_60gb_nospin_buzzing`),
- poprawiono klasyfikację **4** plików (`wd_5000gb_slowclicking_spindown` -> `clicking`; `freesound_71929`, `freesound_637063`, `freesound_825619` -> `normal`),
- odizolowano syntetyczne pliki `github_hdds_*` (`HDDSynth`) wyłącznie do `train`.

Nowy `dataset_encoded/` liczy **4 300 tensorów `.npy`** (`train = 3 908` / 248 plików, `validate = 167` / 25 plików, `test = 225` / 40 plików: 142 awarie, 83 sprawne). Obecny model produkcyjny `smpc_v5_calibrated` był trenowany przed czyszczeniem (inne przetasowanie grup), więc na nowym `dataset_encoded/test` osiąga `Recall = 61.27%`, `Precision = 89.69%`, ale `FPR = 12.05%` (`> 10.0%`). Konieczne jest czyste przetrenowanie `smpc_v6` od zera.

---

### Blokery z audytu 2026-12-16 (przed treningiem `smpc_v6`)
- [x] Przywrócono `reduction="sum"` w karach SMPC (`compute_orthogonality_loss`, `compute_inter_class_separation_loss`). Swarm z 12:24 zmienił je na `mean`, co osłabiało separację 54x i ortogonalność 12x względem przepisu v5.
- [x] `ml/calibrate_and_evaluate.py` nie zeruje już `normal_logit_bias`. `model_card.json` zapisuje bias.
- [ ] **Decyzja:** skład klasy `normal`. W samplerze tylko 28% masy to prawdziwe HDD: 35% to syntetyki `synth_*`, a 35% to `oe_*` (klawiatura, mlaskanie, gwizd, wentylator, buczenie).
- [ ] **Decyzja:** podział po fizycznym dysku/źródle (np. `freesound_829472`/`829473`, Aesonlabs 1.5TB Seagate Clicking vs Beeping, northwind spindle_lock vs stuck_spindle trafiają do różnych splitów).
- [ ] Ponowna regeneracja `dataset_categorized/` + `dataset_encoded/`. Obecny zbiór (11:56) powstał przed zmianą enkodera (loop-pad z crossfade, 12:11) i generatora syntetyków.
- [ ] Niezależny holdout (więcej dysków, także 7200 rpm), nieużywany przy żadnej decyzji.

### Lista kontrolna wykonania

1. **Warunki wstępne (VRAM & kopia zapasowa):**
   - [ ] Sprawdzić `ollama ps` (musi być puste przed treningiem PyTorch na RX 9060 XT 16 GB VRAM).
   - [ ] Zabezpieczyć bieżące artefakty `smpc_v5_calibrated` w katalogu zapasowym przed nadpisaniem `training_output/` i `exported_models/`.
   - [ ] Zweryfikować spójność oczyszczonego datasetu:
     ```bash
     .venv_rocm/bin/python tests/test_project_logic.py
     ```

2. **Trening i kalibracja walidacyjna `smpc_v6` (~12–13 min na RX 9060 XT):**
   - [ ] Uruchomić trening SMPC z wbudowaną walidacyjną kalibracją `normal_logit_bias` (`--target-val-fpr 0.09`, zero podglądu `test`/holdoutów):
     ```bash
     .venv_rocm/bin/python ml/train_cnn.py \
       --use-smpc \
       --epochs 35 \
       --batch-size 32 \
       --normal-target-share 0.56 \
       --smpc-scale 12.0 \
       --dropout 0.40 \
       --weight-decay 1e-3 \
       --label-smoothing 0.06 \
       --ood-threshold-min 0.30 \
       --target-val-fpr 0.09 \
       --output-dir training_output
     ```

3. **Eksport etapowy i bramka regresji binarnej (przed synchronizacją Androida):**
   - [ ] Wyeksportować ONNX FP32 + QDQ INT8 + TorchScript **bez** `--sync-android`:
     ```bash
     .venv_rocm/bin/python ml/export_model.py --weights training_output/best_hdd_cnn_model.pt --output-dir exported_models
     ```
   - [ ] Sprawdzić w logu eksportu: `0 ConvInteger`, `PyTorch vs FP32 Max Abs Diff < 1e-4`, zgodność argmax `INT8 vs FP32 >= 95%`.
   - [ ] Uruchomić audyt binarny na `exported_models/best_hdd_cnn_model_int8.onnx`:
     ```bash
     .venv_rocm/bin/python tests/verify_binary_verdict_and_real_drives.py
     ```
     Kryteria akceptacji (3/3):
     - `4-min study` (320 okien): `FPR <= 1.0%`
     - `PC ambient` (33 okna): `FPR <= 5.0%`
     - `dataset_encoded/test` (225 okien): `Recall >= 35%` i `FPR <= 10.0%`

4. **Synchronizacja z Androidem i pełna macierz testów (dopiero po zdaniu kroku 3):**
   - [ ] Zsynchronizować model i metadane z `android/app/src/main/assets/`:
     ```bash
     .venv_rocm/bin/python ml/export_model.py --weights training_output/best_hdd_cnn_model.pt --output-dir exported_models --sync-android
     ```
   - [ ] Uruchomić pełną weryfikację:
     ```bash
     .venv_rocm/bin/python tests/test_project_logic.py
     .venv_rocm/bin/python tests/test_smpc_architecture.py
     .venv_rocm/bin/python tests/test_dsp_guard_and_pipeline.py
     .venv_rocm/bin/python tests/test_rpm_harmonics_analyzer.py
     .venv_rocm/bin/python tests/test_computer_sound_rejection.py
     .venv_rocm/bin/python tests/verify_dsp_parity_python_java.py
     .venv_rocm/bin/python tests/evaluate_app_pipeline_on_dataset.py
     .venv_rocm/bin/python tests/test_full_dataset_fault_detection_rate.py
     cd android && ./gradlew test --rerun-tasks && cd ..
     ```
   - [ ] Zaktualizować [training_output/LAST_RUN_SUMMARY.md](training_output/LAST_RUN_SUMMARY.md) o metryki `smpc_v6`.

---

## [P1 / Backlog] Dalsze usprawnienia po wdrożeniu `smpc_v6`
- [ ] **Selektywna kuracja `data/raw/harvested_freesound/` (32 pliki):** przegląd ręczny i włączenie wartościowych nagrań realnych dysków (np. `7200_RPM_20TB_server_disk_under_heavy_load`, `4-Disk_Storage_Server_Running`, `NAS_drive_running`, `Harddrive_2tb_failure`, `Old_crashed_hard_drive`) z jednoczesnym odfiltrowaniem SFX (`typewriter_sfx`, `CD_Sounds_2`, `long_chain_falling_on_hard_drive_and_fork`).
- [ ] **Determinizm testu Android `RpmHarmonicsAnalyzerTest.java`:** zastąpić niezasiane `Math.random()` w `test5400RpmDetection` / `test7200RpmDetection` deterministycznym `new java.util.Random(42)` w celu eliminacji sporadycznego flake'a w `testReleaseUnitTest`.
- [ ] **Odświeżenie komitetu 3 modeli (`ml/train_ensemble.py`):** przetrenować `ensemble_model_{1..3}` na oczyszczonym datasecie (obecne checkpointy zespołu pochodzą sprzed zmian SMPC/czyszczenia).
- [ ] **Porządek w Git:** po pozytywnej weryfikacji `smpc_v6` usunąć zbędne tymczasowe artefakty (jeśli występują, np. `docx.zip`) i utworzyć czysty commit zmian kodu oraz modeli produkcyjnych.
