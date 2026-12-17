# Projekt: HDD Acoustic Fault Detection (2D CNN w PyTorch)
**Instrukcja dla agentów AI (Antigravity CLI / AGY) oraz developerów**

## 1. Cel i zakres projektu
System akustycznej detekcji i wieloklasowej klasyfikacji uszkodzeń mechanicznych dysków twardych (HDD) z wykorzystaniem głębokich sieci konwolucyjnych (2D CNN w PyTorch). Analiza opiera się na 3-sekundowych wycinkach audio przetworzonych do 3-kanałowej reprezentacji czasowo-częstotliwościowej:
- **Kanał 0:** Log-Mel Spektrogram (struktura widmowa, rezonanse, piski)
- **Kanał 1:** Delta – 1. pochodna czasowa (transjenty, impulsowe klikanie głowic)
- **Kanał 2:** Delta-Delta – 2. pochodna czasowa (dynamika przyspieszeń i zmian obrotowych)

---

## 2. Niezmienniki techniczne (Invariants) — ZAKAZ ŁAMANIA PRZEZ AGENTA
Każdy agent AGY modyfikujący lub rozwijający projekt **MUSI bezwzględnie** przestrzegać poniższych reguł zdefiniowanych w [ADR-001](file:///home/DJMixu/Pulpit/AcousticHddSentinel/docx/adr/adr.md):

1. **Brak Data Leakage (Podział na poziomie plików):**
   Podział na `train` (68%), `validate` (14%) i `test` (18%) **MUSI** odbywać się na całych nagraniach źródłowych przed ich pocięciem na 3-sekundowe okna czasowe. Nigdy nie stosuj losowego `train_test_split` bezpośrednio na wygenerowanych plikach `.npy`.
2. **Kształt tensora wejściowego:**
   - Na dysku w plikach `.npy`: tensor `float32` o stałych wymiarach **`(128, 259, 3)`** (Channel-Last).
   - W pamięci modelu PyTorch: tensor `(B, 3, 128, 259)` (Channel-First).
   - Klasa `AcousticHddSentinelCNN` w [ml/model_cnn.py](file:///home/DJMixu/Pulpit/AcousticHddSentinel/ml/model_cnn.py) transparentnie akceptuje oba układy wymiarów (automatyczna transpozycja).
3. **Parametry DSP (Digital Signal Processing):**
   - `TARGET_SR = 22050` Hz
   - `N_FFT = 1024` (okno ~46.4 ms)
   - `HOP_LENGTH = 256` (krok ~11.6 ms – kluczowy dla wysokiego Crest Factor)
   - `N_MELS = 128`
   - `FMIN = 50.0` Hz, `FMAX = 10000.0` Hz
   - `CHUNK_DURATION = 3.0` s (66 150 próbek)
   - `OVERLAP = 1.5` s dla zbioru `train` (50% augmentacji), `0.0` s dla `validate`/`test`.
   - Odrzucanie ramek ciszy i szumu tła: $RMS < 0.002$.
4. **Izolacja funkcji normalizacji:**
   Podczas pisania skryptów ewaluacyjnych, testowych lub inferencyjnych zawsze importuj `encode_audio_chunk`, `normalize_waveform_peak` oraz `normalize_tensor_zscore` z [ml/hdd_audio_encoder.py](file:///home/DJMixu/Pulpit/AcousticHddSentinel/ml/hdd_audio_encoder.py). Nie duplikuj kodu normalizacji.
5. **Loader PyTorch `DataLoader` z `HddNpyDataset`:**
   Wczytując pliki `.npy` z dysku, używaj `HddNpyDataset` i `create_pytorch_dataloaders` z [ml/dataset_pytorch.py](file:///home/DJMixu/Pulpit/AcousticHddSentinel/ml/dataset_pytorch.py) oraz funkcji ważenia klas `compute_balanced_class_weights`.

---

## 3. Mapa plików i uporządkowana architektura repozytorium

```
AcousticHddSentinel/
├── AGENTS.md                          # Główny przewodnik i Single Source of Truth dla agentów AGY
├── README.md                          # Główna dokumentacja projektu dla ludzi i developerów
├── kontekst.md                        # Całościowe podsumowanie dotychczasowych etapów i audytów
├── fineTuning.md                      # Dokumentacja prac optymalizacyjnych i wyników F1 >= 0.70
├── NOTES.md                           # Notatki badawcze (koncepcja Seed Ensembling)
├── requirements.txt                   # Zależności Python (PyTorch, Librosa, Scikit-learn, etc.)
├── .agents/                           # Customizacje agentów AGY (Antigravity CLI)
│   ├── rules/
│   │   ├── adr-001-audio-pipeline.md  # Reguła: niezmienniki DSP pipeline (always_on)
│   │   └── local-llm-orchestration.md # Reguła: kooperacja z lokalnymi LLM Ollama (always_on)
│   └── skills/
│       ├── local-llm-teamwork/        # Skill: Hybryda /teamwork + lokalne agenty LLM (Qwen 3.8 + Coder 14B)
│       │   └── SKILL.md               # Instrukcja integracji swarm, briefy i zarządzanie VRAM
│       └── dsp-adversarial-sentinel/  # Skill: Przetwarzanie sygnałów DSP, strażnicy fizyczni i testy adwersarialne
│           └── SKILL.md               # Standard analizy widmowej, RPM, filtracji wentylatorów i walidacji
├── .gitignore                         # Wykluczenia git (duże zbiory .npy, venv, cache)
│
├── ml/                                # 🧠 Pipeline uczenia maszynowego (PyTorch 2D CNN, DSP, eksport)
│   ├── model_cnn.py                   # Architektura sieci 2D CNN w PyTorch (AcousticHddSentinelCNN, SMPC Option A & FusedEnsemblePyTorch)
│   ├── dataset_pytorch.py             # PyTorch Dataset z preloadem RAM i SpecAugment (HddNpyDataset)
│   ├── hdd_audio_encoder.py           # Enkoder audio do tensorów .npy zgodny z ADR-001
│   ├── rpm_harmonics_analyzer.py      # Analizator pików częstotliwościowych, stacjonarności pitch w czasie (5 niespójnych przesunięć, interpolacja paraboliczna), ostrości piku (sharpness >= 6.0) oraz grzebienia harmonicznego RPM (5400/7200/10000)
│   ├── hybrid_acoustic_sentinel.py    # Hybrydowa fuzja decyzyjna (DSP RPM Guard + OOD Ambient Rejection + SMPC Gałąź D + 2D CNN); badawcza, NIE używana przez aplikację
│   ├── app_parity.py                  # diagnose_chunk_app_parity: decyzja okna 1:1 z MainViewModel.java (strażnik zawsze, P(fault) >= 0.70)
│   ├── dsp_adversarial_guard.py       # Strażnik adwersarialny (detekcja wentylatorów PC slope<=-1.80, kurtoza, clipping, VAD)
│   ├── prepare_audio_dataset.py       # Kategoryzator bazy audio i generator klasy 'normal'
│   ├── train_cnn.py                   # Kompletny pipeline treningowy w PyTorch (AdamW, Label Smoothing, ROCm, SMPC)
│   ├── train_ensemble.py              # Pipeline Seed Ensembling (komitet modeli o różnych ziarnach)
│   ├── export_model.py                # Eksport do formatów ONNX (FP32/INT8), TorchScript z auto-sync do Androida
│   └── compare_ensembles.py           # Narzędzie ewaluacji porównawczej komitetu modeli z modelem bazowym
│
├── tests/                             # 🧪 Wyłącznie testy z asercjami (niezerowy kod wyjścia przy błędzie)
│   ├── test_project_logic.py          # Automatyczny test integralności projektu i niezmienników ADR-001 (6/6)
│   ├── test_smpc_architecture.py      # Testy jednostkowe architektury Sub-Center Multi-Prototype Cosine (SMPC Option A, 17/17)
│   ├── test_rpm_harmonics_analyzer.py # Testy jednostkowe analizatora harmonicznych obrotowych RPM i odrzucania głosu (14/14)
│   ├── test_computer_sound_rejection.py # Decyzja okna jak w aplikacji (ml/app_parity.py, model INT8 z assetów): wentylatory, GPU, 45 dB, kolejność operacji (13 OK + 2 expectedFailure = znane różnice; nie jest dowodem odporności produktu)
│   ├── test_dsp_guard_and_pipeline.py # Testy jednostkowe strażnika DSP, deduplikacji datasetu, enkodera oraz eksportu ONNX (14/14)
│   ├── test_sampler_and_drive_split.py # Testy składu klasy 'normal' w samplerze i podziału po fizycznym dysku
│   ├── verify_binary_verdict_and_real_drives.py # Test 320 okien rzeczywistych dysków laboratoryjnych + ambient + unseen test
│   ├── verify_dsp_parity_python_java.py # Weryfikacja numerycznej parzystości DSP & RPM (Python vs Android Java 17)
│   ├── verify_cnn_model.py            # 6-etapowy test weryfikacyjny sprawności modelu PyTorch
│   ├── profile_normalization_quality.py # Profiler i weryfikator jakości normalizacji DSP
│   └── benchmark_dsp_guard_onnx.py    # Benchmark latencji i wycieków RAM potoku DSP + ONNX (FP32 & INT8)
│
├── scripts/                           # 🛠️ Skrypty narzędziowe i orkiestracja lokalnych modeli LLM
│   ├── install_apk.sh                 # Automatyczna instalacja APK i uruchomienie na telefonie Android
│   ├── record_mic.sh                  # Skrypt nagrywania z fizycznego mikrofonu (ALC1220 Analog)
│   ├── audio_hardware_config.json     # Konfiguracja fizycznych źródeł audio w systemie Linux
│   ├── local_llm_bridge.py            # Most orkiestrujący lokalne modele Ollama (27B + Coder 14B) z 7 presetami
│   ├── start_services.sh              # Skrypt uruchamiania usług Ollama i Open WebUI
│   ├── stop_services.sh               # Skrypt zatrzymywania usług Ollama i Open WebUI
│   ├── build_drive_map.py             # Szkic mapy nagranie -> fizyczny dysk (data/recording_drive_map.draft.csv)
│   ├── full_dataset_fault_detection_rate.py # Raport: wykrywalność awarii na całym datasecie audio (bez asercji)
│   ├── evaluate_app_pipeline_on_dataset.py # Raport: ewaluacja potoku aplikacji z DSP vs bez DSP (bez asercji)
│   ├── simulate_full_pipeline_dataset.py # Raport: symulacja pełnego potoku end-to-end na plikach WAV (bez asercji)
│   ├── stress_test.py                 # Raport: test ciągły potoku DSP + CNN (latencja, RAM, edge cases)
│   └── stress_test_vram.py            # Raport: obciążenie pamięci VRAM karty GPU
│
├── android/                           # 📱 Kompletny moduł natywnej aplikacji mobilnej (Android Studio / Gradle / Java 17, Material 3 UI)
│   ├── app/
│   │   ├── src/main/assets/           # Skwantyzowany model ONNX INT8, classes.json, model_card.json
│   │   ├── src/main/java/             # Pakiety: audio (AudioRecord, RAW mode), data (SQLite), dsp (Zero GC Churn), ml (Wzorzec Strategii Dual-Model), ui (MVVM & LiveData)
│   │   ├── src/main/res/              # Zasoby UI (układ radarowy, motywy Material 3, kolory, ikony)
│   │   ├── src/test/java/             # 20 klas testowych (133 testy jednostkowe w czystej Javie 17)
│   │   ├── build.gradle.kts           # Zależności: ONNX Runtime Mobile, AndroidX AppCompat, Material 3, Lifecycle (0 Kotlina)
│   │   └── AndroidManifest.xml        # Uprawnienia RECORD_AUDIO, deklaracje aktywności
│   ├── build.gradle.kts / settings.gradle.kts # Konfiguracja projektu Gradle
│   ├── gradlew / gradlew.bat          # Wrapper narzędzia Gradle
│   └── README.md                      # Instrukcja uruchomienia i testowania w Android Studio
│
├── data/                              # Baza surowych nagrań laboratoryjnych (Ground Truth)
│   └── raw/                           # 353 autentyczne nagrania audio (northwind, aesonlabs, archive, freesound, web, verified_real)
│       └── PROCESSED_SOURCES_REGISTRY.json # Rejestr unikalnych próbek i sum kontrolnych MD5
│
├── dataset_categorized/               # Nagrania źródłowe podzielone na 4 klasy
├── dataset_encoded/                   # 4 248 tensorów .npy z 313 nagrań (split_manifest.json: train 3 788, validate 170, test 290); synth_*, oe_* i github_hdds_* (oryginalne nagrania HDDSynth, nie syntetyki) tylko w train
│
├── training_output/                   # Produkcyjny model SMPC CNN v4, wagi i raporty ewaluacji (val_macro_f1 46.31%, test PyTorch Acc 59.34%)
│   ├── best_hdd_cnn_model.pt          # Wagi produkcyjnego modelu SMPC CNN v4 PyTorch
│   ├── fused_ensemble_model.pt        # Wagi zintegrowanego komitetu modeli
│   ├── ensemble_model_1_seed_42.pt    # Model składowy komitetu (seed 42)
│   ├── ensemble_model_2_seed_123.pt   # Model składowy komitetu (seed 123)
│   ├── ensemble_model_3_seed_777.pt   # Model składowy komitetu (seed 777)
│   ├── confusion_matrix.png           # Wykres macierzy pomyłek (liczby i procenty)
│   ├── training_curves.png            # Krzywe funkcji straty i dokładności (Train & Val)
│   ├── classification_report.txt      # Raport Precision, Recall, F1 per klasa
│   ├── test_evaluation_summary.json   # Podsumowanie metryk testowych w JSON
│   ├── evaluation_with_vs_without_dsp.json # Raport porównawczy modelu z DSP vs bez DSP
│   ├── full_dataset_fault_detection_summary.json # Podsumowanie ewaluacji całego datasetu audio (3 107 wycinków)
│   ├── normalization_quality_report.png # Wykres profilowania jakości normalizacji
│   ├── normalization_quality_metrics.json # Metryki numeryczne normalizacji
│   └── classes.json                   # Mapowanie klas i parametrów wejścia
│
├── exported_models/                   # Wyeksportowane modele dla urządzeń brzegowych i aplikacji mobilnych
│   ├── best_hdd_cnn_model.onnx        # Model ONNX FP32 z dynamiczną osią batcha (4.62 MB)
│   ├── best_hdd_cnn_model_int8.onnx   # Skwantyzowany model ONNX QDQ INT8 (1.18 MB - redukcja o ~74.5%, 0 ConvInteger)
│   ├── best_hdd_cnn_model_torchscript.pt # Model TorchScript / PyTorch Mobile (4.70 MB)
│   ├── AcousticClassifierAndroid.java # Szablon integracyjny w czystej Javie 17 dla Androida (ADR-002)
│   ├── model_card.json                # Karta modelu z parametrami DSP i specyfikacją
│   └── classes.json                   # Mapowanie indeksów klas dla aplikacji
│
└── docx/
    ├── adr/
    │   ├── adr.md                     # ADR-001: Architektura DSP i niezmienniki techniczne
    │   └── adr-002-mobile-architecture.md # ADR-002: Architektura aplikacji mobilnej Android
    ├── diagramOverView.svg            # Schemat architektury systemu
    └── specs.txt                      # Zaktualizowana specyfikacja techniczna wymagań
```

---

## 4. Polecenia szybkiego startu (Quickstart dla AGY)

Każdy agent lub programista może uruchomić kluczowe etapy za pomocą gotowych poleceń:

### A. Sprawdzenie integralności i oficjalnych zestawów testowych systemu:
```bash
# 1. Automatyczny test integralności projektu i niezmienników ADR-001 (6/6, 0 MD5 leakage):
python tests/test_project_logic.py

# 2. Test architektury wielomodalnych podcentrów (SMPC Option A, 17/17):
python tests/test_smpc_architecture.py

# 3. Test analizatora harmonicznych obrotowych RPM i odrzucania głosu (14/14):
python tests/test_rpm_harmonics_analyzer.py

# 4. Decyzja okna jak w aplikacji (ml/app_parity.py): 13 OK + 2 expectedFailure (znane różnice, zob. docstringi):
python tests/test_computer_sound_rejection.py

# 5. Testy jednostkowe strażnika DSP, deduplikacji datasetu, enkodera oraz eksportu ONNX:
python tests/test_dsp_guard_and_pipeline.py

# 6. Raport (nie test): wykrywalność awarii na całym datasecie audio:
python scripts/full_dataset_fault_detection_rate.py

# 7. Raport (nie test): ewaluacja potoku aplikacji (z DSP vs bez DSP):
python scripts/evaluate_app_pipeline_on_dataset.py

# 8. Zestaw testów jednostkowych aplikacji mobilnej Android (Czysta Java 17, 20 klas, 133 testy):
cd android && ./gradlew test && cd ..
```

### B. Weryfikacja sprawności modelu na GPU/CPU:
```bash
python tests/verify_cnn_model.py
```

### C. Profilowanie jakości normalizacji DSP:
```bash
python tests/profile_normalization_quality.py
```

### D. Regeneracja zbioru audio i tensorów:
```bash
python ml/prepare_audio_dataset.py
python ml/hdd_audio_encoder.py
```

### E. Uruchomienie pełnego treningu (PyTorch z akceleracją ROCm):
```bash
python ml/train_cnn.py --epochs 35 --batch-size 32 --output-dir ./training_output
```

### F. Trening komitetu modeli (Seed Ensembling):
```bash
python ml/train_ensemble.py --seeds 42 123 777 --use-smpc --epochs 35 --batch-size 32 --output-dir ./training_output/ensemble
# każdy członek przez train_cnn.run_training (flagi train_cnn przekazywane bez zmian); porównanie na validate:
python ml/compare_ensembles.py --ensemble-dir ./training_output/ensemble
```

### G. Eksport do formatów produkcyjnych (ONNX, TorchScript, Android Java 17):
```bash
python ml/export_model.py --weights training_output/best_hdd_cnn_model.pt --output-dir exported_models --sync-android
```

### H. Testy modułu aplikacji mobilnej Android:
```bash
cd android && ./gradlew test
```

---

## 5. Aktualne wyniki modelu produkcyjnego i ewaluacja całego datasetu (czysty dataset v4, 0 MD5 leakage)

> [!WARNING]
> **Liczby w tej sekcji są nieaktualne (audyt 2026-12-16).** Dotyczą modelu v4 i starego podziału (4 683 tensory). Obecny model produkcyjny to `smpc_v5_calibrated` (zob. `training_output/LAST_RUN_SUMMARY.md`), wytrenowany na podziale sprzed czyszczenia. `dataset_encoded/` liczy teraz 4 248 tensorów z 313 nagrań (train 3 788 / validate 170 / test 290, wg `split_manifest.json`) i nie jest niezależną ewaluacją tego modelu.
> Zbiór `test` oraz holdouty (`4-min study` = 4 dyski z jednej sesji, `PC ambient` = 3 pliki) były używane przy wyborze wariantów. Wyniki raportuj z przedziałami ufności (bootstrap po nagraniach). Bramka „FPR <= 1% na 320 oknach” jest statystycznie nierozstrzygalna.
- **Zbiór danych i ograniczenie pokrycia domenowego:**
  - Po deduplikacji MD5 PCM oraz cross-formatowej deduplikacji obwiedniowej RMS (`corr >= 0.90`), usunięciu próbek syntetycznych/OE z `validate` i `test` oraz wydzieleniu `tests/recordings_4min_study/` i `data/raw/computer_ambient/` jako niezależnych zbiorów holdout, czysty zbiór `dataset_encoded/` liczy **4 683 tensory**: `train = 4 218`, `validate = 224` (100% real), `test = 241` (100% real, **0 wspólnych MD5** między splitami).
  - Klasy mniejszościowe (`beeping`, `scratching`) nadal mają ograniczoną liczbę unikalnych nagrań źródłowych (fizyczny sufit generalizacji między nagraniami różnych modeli dysków).
- **Model Produkcyjny (SMPC CNN v4, `val_macro_f1 = 46.31%`, `val_acc = 59.82%`, QDQ INT8 `1.18 MB` ze zgodnością argmax `99.11%` na `validate`):**
  - **Zbiór testowy (`241` niewidzianych okien 3.0 s, 100% autentyczne nagrania):**
    * **Raw PyTorch (`test_evaluation_summary.json`):** Accuracy **59.34%**, Macro F1 **43.02%** (`beeping` 27.91%, `clicking` 59.81% przy `91.43%` precision, `normal` 71.58% przy `92.73%` recall, `scratching` 12.77%).
    * **BEZ DSP (ONNX FP32):** Accuracy **59.34%**, Macro F1 **43.02%**, Binary FPR **5.45%**.
    * **PO DSP (App Pipeline FP32):** Accuracy **58.51%**, Macro F1 **41.19%** (`beeping` 23.81%, `clicking` 56.31%, `normal` 70.99%, `scratching` 13.64%), Binary FPR **5.45%**, Binary Recall **39.69%**, wykrywalność rotacji RPM na `normal` **37.3%**.
- **Kompleksowa Ewaluacja na Całym Datasecie Audio (3 107 wycinków, 1 682 awarie):**
  - **Czułość wykrywania awarii przy progu operacyjnym $P(\text{fault}) \ge 0.70$:** Raw **52.68%** → PO DSP **51.19%** (Test: **39.69%** przy FPR **5.45%**, Validate: **41.28%**, Train: **52.98%**).
  - **Czułość wykrywania awarii przy standardowym progu $P(\text{fault}) \ge 0.50$ PO DSP:** **57.73%** (Test: **41.22%**, Validate: **48.62%**, Train: **59.92%**).
  - **Wykrywalność per klasa uszkodzenia PO DSP (próg 0.70):**
    * `beeping`: **30.13%** (116 / 385 wycinków)
    * `clicking`: **52.53%** (394 / 750 wycinków)
    * `scratching`: **64.17%** (351 / 547 wycinków)
- **Niezależne zbiory Holdout oraz Macierz Testów:**
  - **Holdout `4-min study` (320 okien rzeczywistych dysków HGST, Seagate, Toshiba, WD):** Raw FPR **0.00%** → DSP FPR **0.00%** (`0/320` fałszywych alarmów w FP32 i INT8!), detekcja RPM **40.9%**.
  - **Holdout `PC ambient` (33 okna):** FP32 Raw FPR **3.03%** → DSP FPR **0.00%** (`0/33`); INT8 PO DSP FPR **3.03%** (`1/33`).
  - **Macierz testów:** Android `./gradlew test` **133/133 PASS** (20 klas testowych, czysta Java 17); Python: `test_project_logic.py` **6/6**, `test_smpc_architecture.py` **17/17**, `test_rpm_harmonics_analyzer.py` **14/14**, `test_dsp_guard_and_pipeline.py` **14/14**, `test_computer_sound_rejection.py` **13 OK + 2 expectedFailure** (od H3 sprawdza decyzję aplikacji, nie fuzję hybrydową; dawne 8/8 dotyczyło `HybridAcousticSentinel`, którego aplikacja nie używa, więc nie dowodziło odporności produktu), `verify_dsp_parity_python_java.py` (`max_abs_diff = 6.01e-05 < 1e-4` + parytet RPM **7/7**).

---

## 6. Automatyczna Integracja z Lokalnymi Modelami LLM (Ollama & RX 9060 XT)
W systemie użytkownika działa lokalna instalacja Ollama (`http://localhost:11434` oraz Open WebUI na `http://localhost:8080`) z dwoma modelami open-weights zoptymalizowanymi pod architekturę RDNA4:
1. **Architekt / Planista (128k kontekstu, 12 GB VRAM):** `hf.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF:IQ3_S` (alias Ollama: `qwen3.8-architect`)
   - **Rola:** Główny Architekt Oprogramowania & DSP. Analizuje zadania, weryfikuje niezmienniki ADR-001, projektuje sygnatury i pseudokod.
   - **Parametry generowania:** `temperature: 0.2`, `top_p: 0.95`, `repeat_penalty: 1.05`, `num_ctx: do 131072`, `num_predict: -1` (brak limitu długości).
   - **Reasoning Stream:** Model typu RCO z kanałem myślenia (`thinking`), separowany od właściwej specyfikacji (`content`).
2. **Programista Wykonawczy / Coder (9 GB VRAM):** `qwen2.5-coder:14b` (alias Ollama: `qwen2.5-coder-expert`)
   - **Rola:** Senior Staff Software Engineer (PyTorch / DSP). Pisze gotowy do wdrożenia kod w Pythonie bez skrótów i placeholderów.
   - **Parametry generowania:** `temperature: 0.1` (deterministyczna), `top_p: 0.90`, `repeat_penalty: 1.05`, `num_predict: -1`.

### Zasady automatycznego wykorzystania przez każdego agenta:
- **Uruchomienie usług LLM w razie potrzeby:**
  Przed pracą z modelami lokalnymi agent może upewnić się o działaniu usług za pomocą `./scripts/start_services.sh` (lub zatrzymać je po pracy przez `./scripts/stop_services.sh`).
- **Opcjonalne delegowanie zadań programistycznych:**
  Agent może (nie musi) wykorzystać tandem modeli do prostych, weryfikowalnych zadań (zob. §7.1 pkt 1) za pomocą skryptu:
  ```bash
  python scripts/local_llm_bridge.py --task "<opis zadania>" [--context <plik_kontekstu>] [--output <plik_wyjścia>]
  ```
  *Skrypt automatycznie wstrzykuje kluczowe niezmienniki ADR-001 z AGENTS.md, obsługuje strumieniowanie myślenia Architekta i natychmiast zwalnia pamięć VRAM.*
- **Niezmiennik VRAM (16 GB) i architektura iGPU + dGPU:**
  Monitor i pulpit Linux działają na iGPU (Ryzen 7 7700), dzięki czemu karta **AMD Radeon RX 9060 XT (16 GB)** ma 100% VRAM (15.9 GB) wolne na czyste obliczenia AI. Dzięki FlashAttention i Q4_0 KV Cache w Ollama, model Qwen 3.8 27B obsługuje bezpiecznie kontekst **aż do 128k (`131072`)** bez wycieku do RAM CPU.
  Modele 27B i 14B nie mogą znajdować się w VRAM równocześnie. Skrypt `local_llm_bridge.py` automatycznie wyładowuje modele (`keep_alive=0`). Przed rozpoczęciem jakiegokolwiek treningu PyTorch na GPU agent **MUSI** upewnić się, że VRAM jest zwolniony (`ollama ps` puste).


---

## 7. Autonomiczne Zarządzanie Subagentami AI (Subagents & Parallel Workers)
Agent AGY (Antigravity) posiada pełne uprawnienie i zalecenie do autonomicznego tworzenia i orkiestracji niezależnych subagentów AI:
1. **Subagenci `self` (Klonowanie agenta głównego):**
   - Agent może w dowolnym momencie powoływać niezależnych subagentów `self` dziedziczących pełne uprawnienia, prompt, narzędzia i środowisko.
   - Stosować do długotrwałych zadań równoległych (np. wielogodzinny crawling archiwów, scraping forów dyskowych, generowanie syntetycznych ataków adversarial, niezależny audyt kodu).
2. **Subagenci wyspecjalizowani (`define_subagent`):**
   - Tworzenie dedykowanych workerów zadaniowych z precyzyjnie dobranym system promptem i zakresem uprawnień (np. `hdd-archive-scraper`, `dsp-verifier`, `code-reviewer`).
3. **Zasady koordynacji:**
   - Subagenci raportują wyniki asynchronicznie poprzez system wiadomości (`send_message`).
   - Agent główny nie polluje w pętli – oczekuje reaktywnie na powiadomienia o zakończeniu prac subagentów.

### 7.1 Oficjalny Standard Zespołowy: Natywny `swarm` z Modelami Qwen (Zastępuje generyczny `/teamwork`)
W projekcie obowiązuje **bezwzględny priorytet natywnego narzędzia `swarm`** nad generycznym `/teamwork`.
Skill `local-llm-teamwork` ([.agents/skills/local-llm-teamwork/SKILL.md](file:///home/DJMixu/Pulpit/AcousticHddSentinel/.agents/skills/local-llm-teamwork/SKILL.md)) definiuje oficjalne procedury pracy swarma:

1. **Dlaczego `swarm` jest standardem projektu?**
   - **Oszczędność ~90% tokenów chmurowych:** Koordynator zarządza jedynie zwięzłą tablicą wiadomości. Nie duplikuje gigantycznego kontekstu repozytorium do chmury, eliminując błędy `429 Resource Exhausted`.
   - **Czysty kod produkcyjny:** Wyspecjalizowany model `qwen2.5-coder:14b` na GPU (`temp=0.1`) generuje kompletne implementacje bez ucięć, skrótów i placeholderów `TODO`.
   - **Architekt 128k VRAM:** Model `Qwen 3.8 27B` (IQ3_S, RCO reasoning) analizuje całą architekturę w 12 GB VRAM z pełnym kanałem myślenia.
   - **Lokalne modele są opcjonalne (zniesiono zakaz pisania kodu przez chmurę, 2026-12-16):** Agent chmurowy może sam pisać i poprawiać kod produkcyjny. Delegacja do Qwena przez `scripts/local_llm_bridge.py` jest dopuszczalna dla prostych, automatycznie weryfikowalnych zadań (boilerplate, docstringi, szkielety testów, przekład Python→Java sprawdzany testem parytetu, generowanie sygnałów adwersarialnych). Wynik Qwena zawsze traktuj jako szkic do weryfikacji. Code review od Qwena nie może być jedynym ani rozstrzygającym przeglądem zmian w matematyce modelu, funkcjach straty, kalibracji ani DSP.

2. **Role workerów w `swarm` i profile zadań (`--preset`):**
   | Worker / Rola | Narzędzie Swarm | Delegacja na GPU | Flaga / Preset |
   |:---|:---|:---|:---|
   | `architect` | `swarm{action:"add", name:"architect"}` | ✅ Qwen 3.8 27B | `--arch-only` (128k ctx) |
   | `coder` | `swarm{action:"add", name:"coder"}` | ✅ Qwen 2.5 Coder 14B | `--coder-only` (temp=0.1) |
   | `implementer` | `swarm{action:"add", name:"implementer"}` | ✅ Tandem obu modeli | Pełny potok |
   | `verifier` / `reviewer` | `swarm{action:"add", name:"verifier"}` | ✅ Qwen 2.5 Coder 14B | `--preset code-review` |
   | `dsp-translator` | `swarm{action:"add", name:"dsp-translator"}` | ✅ Qwen 2.5 Coder 14B | `--preset dsp-translate` |
   | `adversarial-gen` | `swarm{action:"add", name:"adversarial-gen"}` | ✅ Qwen 3.8 27B | `--preset adversarial-gen` |
   | `android-opt` | `swarm{action:"add", name:"android-opt"}` | ✅ Qwen 2.5 Coder 14B | `--preset android-opt` |
   | `smpc-architect` | `swarm{action:"add", name:"smpc-architect"}` | ✅ Qwen 3.8 27B | `--preset smpc-arch` |
   | `num-auditor` | `swarm{action:"add", name:"num-auditor"}` | ✅ Qwen 2.5 Coder 14B | `--preset num-audit` |
   | `telemetry-analyst` | `swarm{action:"add", name:"telemetry-analyst"}` | ✅ Qwen 3.8 27B | `--preset smart-telemetry` |
   | `tester` | `swarm{action:"add", name:"tester"}` | ❌ Brak (AGY / Bash) | — |

3. **Sekwencyjność GPU i porządek zwolnienia pamięci:**
   Tylko jeden proces na raz może korzystać z GPU (16 GB VRAM). Kolejność w potoku:
   `Architect` $\to$ `Coder` $\to$ `Verifier` $\to$ czyszczenie VRAM przed jakimkolwiek treningiem PyTorch.

4. **Wczesne Uruchamianie (Front-Loaded Execution — ZAKAZ OPÓŹNIANIA):**
   Zadania dla modeli Qwen na GPU **MUSZĄ być zlecane w pierwszej kolejności na starcie każdego cyklu pracy**, eliminując przestoje zespołu.

5. **Sprawdzanie i zwalnianie VRAM:**
   ```bash
   python scripts/local_llm_bridge.py --check-ready   # Stan Ollama i VRAM
   python scripts/local_llm_bridge.py --free-vram      # Wyładowanie modeli przed treningiem
   ```

---

## 8. Niezmiennik Sprzętowy: Konfiguracja Mikrofonu Fizycznego Użytkownika (ZAKAZ POMYŁEK)
W systemie Linux użytkownika zainstalowane są różne urządzenia wejściowe audio w PipeWire / PulseAudio:
- **JEDYNY WŁAŚCIWY MIKROFON FIZYCZNY:**
  `alsa_input.pci-0000_7b_00.6.analog-stereo`
  (Opis urządzenia: *Ryzen HD Audio Controller / Realtek ALC1220 Analog* na płycie głównej komputera).
  Do tego złącza podłączony jest fizyczny mikrofon, do którego użytkownik mówi, puszcza dźwięki otoczenia i szum.
- **BEZWZGLĘDNY ZAKAZ UŻYWANIA:**
  `alsa_input.usb-C-Media_Electronics_Inc._USB_Advanced_Audio_Device-00.analog-stereo`
  (Jest to dongle / słuchawki bez podpiętego mikrofonu – rejestruje wyłącznie sztuczny szum cyfrowy o energii RMS ~0.00007).
  Nigdy nie używać źródła `default` bez uprzedniego upewnienia się, że wskazuje na kartę PCI ALC1220!
- **Gotowy skrypt rejestracji audio:**
  Każdy agent nagrywający dźwięk z otoczenia MUSI korzystać z gotowego skryptu lub jawnego źródła:
  ```bash
  # Użycie gotowego skryptu:
  ./scripts/record_mic.sh <czas_w_sekundach> <ścieżka_wyjściowa.wav>
  
  # Lub bezpośrednio przez ffmpeg:
  ffmpeg -y -f pulse -i alsa_input.pci-0000_7b_00.6.analog-stereo -t 10 -ar 22050 -ac 1 output.wav
  ```
  Przed nagraniem agent może upewnić się o poprawnym źródle za pomocą:
  `pactl set-default-source alsa_input.pci-0000_7b_00.6.analog-stereo`
- **Plik konfiguracyjny Single Source of Truth:**
  [scripts/audio_hardware_config.json](file:///home/DJMixu/Pulpit/AcousticHddSentinel/scripts/audio_hardware_config.json)

