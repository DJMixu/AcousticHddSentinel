# Podsumowanie Sesji Treningowej i Ewaluacyjnej SMPC (15–16 grudnia 2026)

## Decyzja końcowa: Promocja `smpc_v5_calibrated` (`normal_logit_bias = 2.00` skalibrowany wyłącznie na `validate`)

Poprawki architektury i pętli treningowej (`ml/model_cnn.py`, `ml/dataset_pytorch.py`, `ml/train_cnn.py`) wyeliminowały kolaps międzyklasowy prototypów SMPC (`inter_cos = 0.101`) oraz rozwiązały problem ucinania embeddingów przez `ReLU` przed normalizacją L2.

Aby zachować poprawę jakości (`test_macro_f1` +10.30 p.p.) i jednocześnie spełnić rygorystyczną bramkę fałszywych alarmów na 320 oknach zdrowych dysków fizycznych (`<= 1.0%`), do `AcousticHddSentinelCNN` dodano bufor `normal_logit_bias` kalibrowany **wyłącznie na czystym zbiorze `dataset_encoded/validate`** funkcją `calibrate_normal_logit_bias(..., target_val_fpr=0.09)` (zero dostępu do `test` i holdoutów). Kalibracja wybrała **`normal_logit_bias = 2.00`** (`val_fpr = 8.70% <= 9.00%`, `val_acc_post_ood = 62.05%`), dzięki czemu wariant **`smpc_v5_calibrated`** przeszedł wszystkie testy regresyjne Python oraz Android (122/122) i został promowany do `training_output/`, `exported_models/` oraz `android/app/src/main/assets/`.

---

## Porównanie wyników (Zero Data Leakage, 241 okien `test` + holdouty)

| Wariant | `val_macro_f1` (pre -> post OOD) | `test` PyTorch Acc | `test` PyTorch Macro F1 | `test` App DSP Macro F1 | `test` App DSP Bin Recall@0.70 / FPR | Holdout `4-min study` (320 okien) FPR | Holdout `PC ambient` (33 okna) FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`baseline_v4`** (poprzedni, scratch) | `46.31% -> 41.24%` | `59.34%` | `43.02%` | `41.19%` | `39.69% / 5.45%` | **FP32: `0.00%`**, **INT8: `0.00%`** | FP32: `0.00%`, INT8: `3.03%` |
| **`smpc_v5_share40`** (`task-129`, scratch) | `47.22% -> 48.18%` | `59.34%` | **`56.33%`** | **`54.34%`** | `74.81% / 25.45%` | FP32: `8.75%`, INT8: `6.56%` | FP32: `12.12%` |
| **`smpc_v5_share56`** (`task-169`, scratch) | **`48.54% -> 47.93%`** | `61.41%` | `55.31%` | `51.34%` | `64.89% / 16.36%` | FP32: `5.31%`, INT8: `6.25%` | **FP32: `0.00%`** |
| **`smpc_v5_calibrated` (AKTYWNY PRODUKCYJNIE)** | `48.54% -> 44.73%` | **`62.66%`** | `53.32%` | `47.71%` | **`48.09%` / `7.27%`** | **FP32: `0.31%` (1/320)**, **INT8: `0.31%` (1/320)** | **FP32: `0.00%`**, **INT8: `0.00%`** |

### Szczegóły F1 per klasa na zbiorze `test` (PyTorch, 241 okien)
- **`baseline_v4`:** `beeping` `27.91%`, `clicking` `59.81%`, `normal` `71.58%`, `scratching` `12.77%` (`loss = 2.5236`).
- **`smpc_v5_share40`:** `beeping` `55.88%`, `clicking` `55.48%`, `normal` `69.52%`, `scratching` `44.44%` (`loss = 2.0121`).
- **`smpc_v5_share56`:** `beeping` `54.32%`, `clicking` `57.60%`, `normal` `73.83%`, `scratching` `35.48%` (`loss = 1.5515`).
- **`smpc_v5_calibrated` (`normal_logit_bias = 2.00`):** `beeping` `47.62%`, `clicking` `55.36%`, `normal` **`75.00%`**, `scratching` `35.29%` (`loss = 1.5078`).

### Wykrywalność na całym datasecie (`scripts/full_dataset_fault_detection_rate.py`, 3 107 wycinków / 1 682 awarie)
- **`baseline_v4` (PO DSP @ 0.70):** `51.19%`
- **`smpc_v5_calibrated` (PO DSP @ 0.70):** **`64.80%`** (`1090 / 1682`), **PO DSP @ 0.50:** `74.49%` (`1253 / 1682`), **BEZ DSP @ 0.70:** `72.53%` (`1220 / 1682`).
  - Per klasa PO DSP @ 0.70: `beeping` `55.32%` (`213/385`), `clicking` `64.53%` (`484/750`), `scratching` `71.85%` (`393/547`).
  - Unseen `test`: BEZ DSP @ 0.70 `54.20%`, PO DSP @ 0.70 `48.09%`, PO DSP @ 0.50 `57.25%`, FPR PO DSP `7.27%`.

---

## Status weryfikacji po promocji `smpc_v5_calibrated`
- `ml/export_model.py --sync-android`:
  - PyTorch vs ONNX FP32 Max Abs Diff: `5.09e-10`
  - ONNX QDQ INT8 (`1.18 MB`, `0 ConvInteger`): zgodność argmax z FP32 na `validate` **`222/224` (`99.11%`)**, zsynchronizowano atomowo SHA-256 do `android/app/src/main/assets/`.
- `tests/test_project_logic.py`: **6/6 PASS** (0 MD5 leakage, 4 683 tensory `.npy`, zgodność MD5 `exported_models/` <-> `android/app/src/main/assets/`)
- `tests/test_smpc_architecture.py`: **14/14 PASS**
- `tests/verify_binary_verdict_and_real_drives.py` (INT8): **3/3 PASS** (`4-min study` FPR `0.31%` [1/320], `PC ambient` FPR `0.00%` [0/33], `test` Recall `54.20%`, Precision `88.75%`, FPR `8.18%`)
- `tests/test_dsp_guard_and_pipeline.py`: **5/5 PASS**
- `tests/test_rpm_harmonics_analyzer.py`: **9/9 PASS**
- `tests/test_computer_sound_rejection.py`: **8/8 PASS**
- `tests/verify_dsp_parity_python_java.py`: **PASS** (DSP `max_abs_diff = 6.01e-05 < 1e-4`, RPM `7/7`)
- `cd android && ./gradlew test --rerun-tasks`: **BUILD SUCCESSFUL — 122/122 PASS** (Debug i Release; w `DatasetAudioPipelineTest.testBeepingDriveAudioChunk` zaktualizowano plik bazowy na niewidziane nagranie ze splitu `test`: `seagate_spindle_lock2.wav`, `P(fault) = 0.9232`, `P(beeping) = 0.922`).

---

## Uwaga dotycząca przyszłego czyszczenia datasetu (opcjonalne)
- W `ml/prepare_audio_dataset.py` (linie 477–484) warunek `"spindown"` jest sprawdzany przed `"click"`, przez co nagranie uszkodzonego dysku Northwind `wd_5000gb_slowclicking_spindown.mp3` trafiło do `dataset_categorized/normal/`. Dataset nie był teraz regenerowany, aby zachować pełną porównywalność z `baseline_v4`. Warto rozważyć przeniesienie `wd_5000gb_slowclicking_spindown.mp3` do `specific_overrides` -> `"clicking"` przed kolejnym treningiem.

---

## Lokalizacja zarchiwizowanych artefaktów (poza repozytorium)
- `baseline_v4`: `/home/DJMixu/.gemini/antigravity-cli/brain/b9e7290a-7169-4aa8-a6d9-4d7bc0c14c26/scratch/baseline_v4/`
- `smpc_v5_share40`: `/home/DJMixu/.gemini/antigravity-cli/brain/b9e7290a-7169-4aa8-a6d9-4d7bc0c14c26/scratch/smpc_v5_share40/`
- `smpc_v5_share56`: `/home/DJMixu/.gemini/antigravity-cli/brain/b9e7290a-7169-4aa8-a6d9-4d7bc0c14c26/scratch/smpc_v5_share56/`
- `smpc_v5_calibrated` (aktywny produkcyjnie): `/home/DJMixu/.gemini/antigravity-cli/brain/b9e7290a-7169-4aa8-a6d9-4d7bc0c14c26/scratch/smpc_v5_calibrated/`
