# Acoustic HDD Sentinel 🛡️💽

> **Produkcyjny system wibroakustycznej detekcji i wieloklasowej klasyfikacji uszkodzeń mechanicznych dysków twardych (HDD) łączący sieć 2D CNN w PyTorch (SMPC Option A / Open-Set OOD), deterministycznych strażników DSP (`RpmHarmonicsAnalyzer` i `DSPAdversarialGuard`) oraz natywną aplikację mobilną Android w 100% czystej Javie 17 (MVVM, Material 3 UI, Wzorzec Strategii i tryb RAW Audio).**

![Python Tests](https://img.shields.io/badge/Python%20Suites-6%2F6%20Passed-brightgreen.svg)
![Android Tests](https://img.shields.io/badge/Android%20JUnit-20%20Classes%20%7C%20133%2F133%20Passed-brightgreen.svg)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org/)
![Android Pure Java 17](https://img.shields.io/badge/Android-Pure%20Java%2017%20(0%25%20Kotlin)-orange.svg)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20INT8-1.18%20MB%20(-74.47%25)-success.svg)

> [!NOTE]
> **Pełna dokumentacja techniczna (PDF & Markdown):**
> Kompletna specyfikacja matematyczna, opis warstw sieci, analiza parytetu Python–Java 17, wyniki testów i schematy architektoniczne znajdują się w **[docx/TECHNICAL_DOCUMENTATION.md](docx/TECHNICAL_DOCUMENTATION.md)** oraz w wersji publikacyjnej **[docx/TECHNICAL_DOCUMENTATION.pdf](docx/TECHNICAL_DOCUMENTATION.pdf)**.

---

## 📖 Spis treści
1. [O projekcie i taksonomia uszkodzeń](#-o-projekcie-i-taksonomia-uszkodzeń)
2. [Architektura systemu i potok DSP (ADR-001)](#-architektura-systemu-i-potok-dsp-adr-001)
3. [Model 2D CNN, SMPC Option A i Fuzja Hybrydowa](#-model-2d-cnn-smpc-option-a-i-fuzja-hybrydowa)
4. [Aplikacja Mobilna Android (Java 17, ADR-002)](#-aplikacja-mobilna-android-java-17-adr-002)
5. [Zbiór danych i ewaluacja ilościowa](#-zbiór-danych-i-ewaluacja-ilościowa)
6. [Instalacja, testy i szybki start](#-instalacja-testy-i-szybki-start)
7. [Struktura repozytorium GitHub i odnośniki](#-struktura-repozytorium-github-i-odnośniki)

---

## 🎯 O projekcie i taksonomia uszkodzeń

**Acoustic HDD Sentinel** diagnozuje dyski twarde (2.5" oraz 3.5") na podstawie 3-sekundowych okien audio ($22\,050\text{ Hz}$ mono, `66 150` próbek), klasyfikując cztery stany akustyczne zdefiniowane w [training_output/classes.json](training_output/classes.json):

| Indeks | Klasa | Zjawisko mechaniczne | Sygnatura w tensorze `(3, 128, 259)` |
|:---:|:---|:---|:---|
| `0` | **`beeping`** | Zatarte wrzeciono BLDC / *stiction* głowic | Wąskopasmowe piski stojana **`1050–3500 Hz`**, brak rotacji $f_0$ |
| `1` | **`clicking`** | Uderzenia pozycjonera VCM (*Click of Death*) | Krótkie transjenty o wysokim *Crest Factor* ($\ge 4.5$), silne impulsy w kanałach Delta |
| `2` | **`normal`** | Zdrowa praca łożysk FDB ($5400/7200/10\,000\text{ RPM}$) | Stabilny grzebień harmoniczny $k \cdot f_0$, niski *Crest Factor* (`3.2–4.3`) |
| `3` | **`scratching`** | Tarcie głowicy o powierzchnię talerza (*head crash*) | Ciągły szum szerokopasmowy sięgający **`4–10 kHz`** i mikromodulacja w Delta-Delta |

Operacyjne prawdopodobieństwo awarii wynosi $P(\text{fault}) = P(\text{beeping}) + P(\text{clicking}) + P(\text{scratching}) \ge 0.70$ (ADR-002).

![Architektura ekosystemu Acoustic HDD Sentinel](docx/diagrams/fig1_system_architecture.png)

---

## 🔬 Architektura systemu i potok DSP (ADR-001)

Zgodnie z [docx/adr/adr.md](docx/adr/adr.md) każde 3-sekundowe okno (`66 150` próbek, $f_s = 22\,050\text{ Hz}$) przechodzi przez deterministyczny potok w [ml/hdd_audio_encoder.py](ml/hdd_audio_encoder.py):

1. **Bramka ciszy (Silence Gate):** odrzucanie okien o $\text{RMS} < 0.002$ (z zachowaniem pierwszego pełnego okna jako zabezpieczenia awaryjnego).
2. **Normalizacja fali (`normalize_waveform_peak`):** usunięcie składowej stałej DC oraz skalowanie do $[-1.0, 1.0]$ (eliminujące `597.88×` rozrzut głośności mikrofonów w bazie danych).
3. **STFT & Bank Mel:** okno Hanna (`N_FFT = 1024`, `HOP_LENGTH = 256`, rozdzielczość $\approx 11.61\text{ ms}$), `128` filtrów trójkątnych Mel (`50–10 000 Hz`, normalizacja Slaney) oraz logarytmiczna kompresja mocy (`top_db = 80.0 dB`) $\to$ **Kanał 0 (Log-Mel)**.
4. **Pochodne czasowe Savitzky'ego-Golaya ($N_w = 9$):** **Kanał 1 (Delta)** uwypukla impulsy uderzeń głowic, a **Kanał 2 (Delta-Delta)** dynamikę przyspieszeń i tarcia.
5. **Standaryzacja Z-Score z podłogą wariancji (`normalize_tensor_zscore`):** niezależna normalizacja kanałowa z minimalnymi odchyleniami `channel_min_stds = [1.0, 0.15, 0.08]` oraz `MIN_STD = 1e-2` $\to$ tensor `float32` o stałym kształcie **`(128, 259, 3)`** (`(B, 3, 128, 259)` w PyTorch/ONNX).

---

## 🧠 Model 2D CNN, SMPC Option A i Fuzja Hybrydowa

### 1. Architektura `AcousticHddSentinelCNN` ([ml/model_cnn.py](ml/model_cnn.py))
- **4 bloki konwolucyjne** (`3 -> 32 -> 64 -> 128 -> 256` z `BatchNorm2d`, `ReLU`, `MaxPool2d(2,2)` i progresywnym `Dropout2d` `0.15/0.225/0.30`) $\to$ **Global Average Pooling** (`AdaptiveAvgPool2d((1,1))`) $\to$ projekcja `Linear(256 -> 128)` $\to$ głowica `Linear(128 -> 4)`.
- **Niezmiennik parametrów:** dokładnie **`1 206 756` parametrów trenowalnych**.
- **Wbudowana bramka Open-Set OOD / SMPC Option A:** nietrenowalne bufory prototypów awarii (`fault_prototypes`, `fault_thresholds = [0.4226, 0.3633, 0.4199]`, `gamma = 12.0`) wyliczające podobieństwo kosinusowe poprzez ONNX-safe `MatMul + view + ReduceMax` (zero `einsum`) oraz tłumienie logitów awarii poza rozkładem o maksymalnie `-9.21`.

### 2. Hybrydowa fuzja fizyczno-neuronowa ([ml/hybrid_acoustic_sentinel.py](ml/hybrid_acoustic_sentinel.py))
- **[ml/rpm_harmonics_analyzer.py](ml/rpm_harmonics_analyzer.py):** widmo Welcha (`nperseg=8192`), weryfikacja grzebienia harmonicznego `5400 / 7200 / 10000 RPM` (wraz z harmonicznymi stojana 2.5" `8x/9x/10x`), ostrość prążka $\ge 6.0$, test stacjonarności czasowej pitch w `5` przesunięciach ($\Delta f \le 1.5\text{ Hz}$ odrzucające mowę/wibrato) oraz detektor `stall_beep` w paśmie `1050–3500 Hz`.
- **[ml/dsp_adversarial_guard.py](ml/dsp_adversarial_guard.py):** wetowanie wentylatorów PC (`slope < -1.80`), pisku cewek (*coil whine*), metronomów, szumu miejskiego oraz przesterowań ADC z mechanizmem **Smart Clipping Bypass** chroniącym autentyczne zderzenia *Crash Stop*.

### 3. Eksport ONNX Opset 16 ([ml/export_model.py](ml/export_model.py))
- **`best_hdd_cnn_model.onnx` (FP32):** `4 833 479 B` (`4.61 MB`, `64` węzły grafu).
- **`best_hdd_cnn_model_int8.onnx` (Dynamic INT8):** `1 233 983 B` (`1.18 MB`, `121` węzłów grafu — **redukcja rozmiaru o `74.47%`**). Oba modele wraz z `classes.json` i `model_card.json` znajdują się w [android/app/src/main/assets/](android/app/src/main/assets/).

---

## 📱 Aplikacja Mobilna Android (Java 17, ADR-002)

Moduł [android/](android/) został zaimplementowany w **100% w czystej Javie 17 (0% Kotlin)** i działa **w pełni offline** (brak uprawnienia `INTERNET` w [AndroidManifest.xml](android/app/src/main/AndroidManifest.xml)):

- **30 klas Javy** w 5 pakietach (`audio`, `dsp`, `ml`, `data`, `ui`) + `AcousticSentinelApp`, kompilowanych pod `minSdk = 26`, `targetSdk = 34`, Gradle `8.4`, ONNX Runtime `1.17.1`, Material `1.11.0`, Lifecycle `2.7.0`.
- **Akwizycja RAW Audio (`AudioRecorder.java`):** kaskada źródeł `VOICE_RECOGNITION` $\to$ `UNPROCESSED` (`+18.06 dB`) $\to$ `MIC` (`+12.04 dB`), wyłączanie filtrów `NoiseSuppressor`, `AutomaticGainControl` i `AcousticEchoCanceler`, decymator 2:1 z FIR o fazie liniowej (79 tapów, equiripple: pasmo `0–10 kHz` z falistością `≤ 0.009 dB`, tłumienie `≥ 65.7 dB` od `12.05 kHz`, opóźnienie `39` próbek) dla urządzeń `44.1 kHz` oraz prealokowany bufor przesuwny `sampleBuffer` (`3.0–9.0 s`, do `5` okien co `1.5 s`).
- **Potok DSP Zero-GC (`AudioPreprocessor.java`, `StftTransformer.java`, `MelFilterBank.java`):** prealokacja wszystkich macierzy (`99 456` elementów float na wejście NCHW) oraz wysoka zgodność z Pythonem (`librosa 0.11.0` na sygnale `seed=42`): korelacja Pearsona **`r = 0.999215`** (Log-Mel), `r = 0.992679` (Delta) i `r = 0.993139` (Delta-Delta).
- **Wzorzec Strategii i fallback (`ModelStrategyManager.java`):** wybór między `LegacyCnnDetector` i `AlternativeCnnDetector`, automatyczny fallback z modelu `INT8` na `FP32` (np. gdy runtime bez jądra `ConvInteger(10)` na x86_64 JVM zgłosi `ORT_NOT_IMPLEMENTED`).
- **Persystencja i UI (`DiagnosticDbHelper.java`, `MainViewModel.java`, `MainActivity.java`):** lokalna baza SQLite v2 (`16` kolumn, migracja v1 $\to$ v2 bez utraty danych), animowany radar Material 3, wczesne zatrzymanie (*Early Stopping*) oraz eksport spektrogramów Inferno `259×128` i plików WAV.

---

## 📊 Zbiór danych i ewaluacja ilościowa

> [!WARNING]
> **Model nie spełnia kryteriów akceptacji** (FPR ≤ 5% i czułość ≥ 85% na poziomie sesji, równa waga dysków). Wcześniejsze wersje tego README podawały Macro F1 `84.63%`, a później Accuracy `70.74%` i czułość `80.05%`. Te liczby były zawyżone (zob. niżej) i zostały wycofane.

- **Po regeneracji danych (2026-12-29, `cv_runs/new_data_2026-12-29/`)**: `310` nagrań → `3 634` tensory (`train 3 197` / `validate 130` / `test 307`), `175` dysków (`45` sprawnych / `130` uszkodzonych), 3 powtórzenia każdego wariantu. To główne, aktualne wyniki; nie są wprost porównywalne ze starszymi (inne dane i etykiety).

  | Wariant (3 powt.) | CNN: FPR / czułość | CNN + DSP: FPR / czułość |
  | :--- | :---: | :---: |
  | A: przepis v5, 1 model | `5.1%` (2.4–8.3) / `34.9%` (30.3–39.5) | `5.9%` (2.8–9.5) / `32.8%` (28.0–37.8) |
  | B: komitet 3 seedów | `5.4%` (2.6–8.6) / `35.4%` (30.5–40.3) | `5.4%` (2.5–8.6) / `36.1%` (30.7–41.7) |

  Kryteria niespełnione. B nie jest istotnie lepszy od A (czułość CNN +0.5 pp, CI −3.6…+4.4; CNN + DSP +3.3 pp, CI −0.8…+7.4); wcześniejsza przewaga B z 1 powtórzenia się nie potwierdziła. Strażnik DSP w A pogarsza czułość o 2.1 pp (CI −3.8…−0.5) i FPR o 0.8 pp (CI +0.1…+1.8), w B bez istotnej zmiany. Rozrzut czułości między powtórzeniami A: 26–45%. Wariantu C nie trenowano na nowych danych.
- **Zbiór danych starszej CV (do 2026-12-29):** `358` plików źródłowych w `data/raw/` (rejestr [data/raw/PROCESSED_SOURCES_REGISTRY.json](data/raw/PROCESSED_SOURCES_REGISTRY.json)) $\to$ `313` nagrań po deduplikacji (MD5 PCM i korelacja obwiedni RMS między formatami) $\to$ **`4 248` tensorów `.npy`** `(128, 259, 3)`: `train: 3 788`, `validate: 170`, `test: 290` ([dataset_encoded/split_manifest.json](dataset_encoded/split_manifest.json)).
  - Podział `68% / 14% / 18%` po **fizycznym dysku** (mapa [data/recording_drive_map.csv](data/recording_drive_map.csv)), a nie po pliku. Nagrania syntetyczne (`synth_*`), `oe_*` i `github_hdds_*` trafiają wyłącznie do `train`.
  - Holdouty spoza podziału: `tests/recordings_4min_study/` (4 sprawne dyski z jednej sesji, `320` okien) i `data/raw/computer_ambient/` (`33` okna tła PC).
- **Główna ocena: walidacja krzyżowa po fizycznych dyskach** (`scripts/cross_validate.py`, `scripts/cv_analyze.py`, [cv_runs/SUMMARY.md](cv_runs/SUMMARY.md)): 5 foldów, `179` dysków (`44` sprawne / `135` uszkodzone), sesje 9 s / 5 okien, bias `normal` dobierany cross-fit, 95% CI z bootstrapu po dyskach.

  | Wariant | FPR (95% CI) | Czułość (95% CI) |
  | :--- | :---: | :---: |
  | A: przepis v5, CNN (3 powtórzenia) | `7.1%` (3.3–11.6) | `31.1%` (26.4–35.7) |
  | A: CNN + strażnik DSP | `6.4%` | `33.7%` |
  | B: komitet 3 seedów, CNN + DSP (1 powtórzenie) | `5.0%` | `38.2%` (30.9–45.6) |
  | C: inny skład klasy `normal`, CNN | `5.9%` | `23.5%` |

  Wiersze „+ DSP” dotyczą strażnika po poprawkach M7/M8/M10/L1–L3 ([cv_runs/SUMMARY_dsp_v2.md](cv_runs/SUMMARY_dsp_v2.md)). Strażnik DSP nie zmienia istotnie FPR. Bias klasy `normal` jest niestabilny między powtórzeniami (2.2 / 3.8 / 3.45), więc pojedynczy próg produkcyjny byłby arbitralny.
- **Model w aplikacji (od 2026-12-20):** model C z builda demo (`normal_logit_bias = −1.4`), prototyp nieoceniony protokołem CV po dyskach.
- **Poprzedni model aplikacji (`smpc_v5_calibrated`, [training_output/LAST_RUN_SUMMARY.md](training_output/LAST_RUN_SUMMARY.md)):** na starym podziale (`241` okien `test`): Accuracy `62.66%`, Macro F1 `53.32%` (`beeping` 47.62%, `clicking` 55.36%, `normal` 75.00%, `scratching` 35.29%); potok aplikacji z DSP: czułość `48.09%` przy FPR `7.27%` (próg $P(\text{fault}) \ge 0.70$). Wynik jest optymistyczny: ten `test` służył do wyboru wariantu, a podział był po pliku i zawierał duplikaty MP3/WAV. Holdout `4-min study`: FPR `0.31%` (1/320), `PC ambient`: `0/33`; przy 4 dyskach z jednej sesji to nie jest statystycznie rozstrzygające.
- **`smpc_v6`** (podział po dyskach, `247` okien `test`): FPR `25.8%` (CI 10–45%), czułość `66.7%` (51–82%). Nie eksportowany.

### Dlaczego wcześniejsze wyniki były zawyżone
1. **Klasa `normal` była w całości syntetyczna** (od pierwszej wersji potoku, 2026-11-10): `generate_healthy_hdd_sound()` sumowało sinusy harmonicznych RPM z filtrowanym szumem. Model uczył się odróżniać syntezę od prawdziwego nagrania, stąd `normal` F1 = `1.000` w raporcie 84.63%.
2. **Te same nagrania w różnych splitach:** podział po nazwie pliku bez deduplikacji treści. Audyt 2026-12-07 znalazł 19 grup duplikatów MD5 (9 ze sprzecznymi etykietami), `21.5%` okien `validate` i `14.9%` okien `test` identycznych bajt w bajt z `train`. Po deduplikacji MD5 zostały pary MP3/WAV tego samego nagrania (korelacja 1.000) oraz wiele nagrań tego samego dysku w różnych splitach.
3. **Strojenie na zbiorze testowym:** mały `test` (`117` okien) oglądano, a potem przebudowano dane i podział; raportowano najlepszy z 3 seedów.
4. **Test szczelności był ślepy:** `test_project_logic.py` porównywał tylko prefiksy nazw plików, więc „zero data leakage” przechodziło mimo wycieku.

---

## 💻 Instalacja, testy i szybki start

### 1. Konfiguracja środowiska Python
```bash
git clone git@github.com:DJMixu/AcousticHddSentinel.git
cd AcousticHddSentinel

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Uruchomienie wszystkich oficjalnych zestawów testowych
```bash
# 1. Integralność projektu, AST, brak wspólnych MD5 między splitami i parzystość MD5 Androida (6/6 PASS)
python tests/test_project_logic.py

# 2. Architektura wielomodalnych podcentrów SMPC Option A (17/17 PASS)
python tests/test_smpc_architecture.py

# 3. Analizator harmonicznych obrotowych RPM i odrzucanie mowy (14/14 PASS)
python tests/test_rpm_harmonics_analyzer.py

# 4. Decyzja okna jak w aplikacji: wentylatory PC, GPU, 45 dB (13 OK + 2 expectedFailure = znane chybienia)
python tests/test_computer_sound_rejection.py

# 5. Audyt wykrywalności awarii na całym zakodowanym zbiorze (raport, bez asercji)
python scripts/full_dataset_fault_detection_rate.py

# 6. Porównanie potoku aplikacji z DSP vs bez DSP (320 okien HDD + 33 okna tła PC)
python scripts/evaluate_app_pipeline_on_dataset.py

# 7. Zestaw testów jednostkowych i integracyjnych Android Java 17 (20 klas, 133/133 PASS)
cd android && ./gradlew testDebugUnitTest --rerun-tasks --console=plain && cd ..
```

### 3. Regeneracja zbioru, trening, eksport i inferencja
```bash
# Przygotowanie bazy WAV i kodowanie tensorów .npy (wymaga lokalnych nagrań w data/raw/)
python ml/prepare_audio_dataset.py
python ml/hdd_audio_encoder.py

# Trening modelu PyTorch i eksport ONNX FP32/INT8 z auto-synchronizacją do Androida
python ml/train_cnn.py --epochs 35 --batch-size 32 --output-dir ./training_output
python ml/export_model.py --weights training_output/best_hdd_cnn_model.pt --output-dir exported_models

# Analiza pojedynczego pliku WAV lub nagrania z fizycznego mikrofonu ALC1220
./scripts/record_mic.sh 3 /tmp/hdd_sample.wav
python ml/hybrid_acoustic_sentinel.py --input /tmp/hdd_sample.wav
```

### 4. Budowanie i instalacja aplikacji Android
```bash
cd android && ./gradlew assembleDebug && cd ..
./scripts/install_apk.sh --build
```

---

## 📁 Struktura repozytorium GitHub i odnośniki

```
AcousticHddSentinel/
├── README.md                                  # Główny przewodnik projektu
├── requirements.txt                           # Zależności Pythona (PyTorch, Librosa, SciPy, NumPy)
├── ml/                                        # Pipeline ML, DSP (ADR-001), SMPC Option A, fuzja i eksport ONNX
├── tests/                                     # Oficjalne zestawy testowe, audyty parzystości i testy obciążeniowe
├── scripts/                                   # Skrypty nagrywania ALC1220, instalacji APK, LLM bridge i kuracji
├── android/                                   # Natywna aplikacja Android (100% Java 17, 30 klas, 20 klas testowych / 133 testy)
│   └── app/src/main/assets/                   # best_hdd_cnn_model_int8.onnx, best_hdd_cnn_model.onnx, classes.json, model_card.json
├── data/raw/PROCESSED_SOURCES_REGISTRY.json   # Rejestr przejrzanych źródeł (sumy MD5 są w metadata.json źródeł)
├── training_output/                           # Raporty ewaluacyjne JSON/CSV/TXT i classes.json (wagi .pt generowane lokalnie)
├── exported_models/                           # Karta modelu model_card.json i classes.json (artefakty .onnx generowane lokalnie)
└── docx/                                      # Dokumentacja techniczna, ADR-y i diagramy
    ├── TECHNICAL_DOCUMENTATION.md             # Kompletna dokumentacja techniczna (Markdown)
    ├── TECHNICAL_DOCUMENTATION.pdf            # Dokumentacja techniczna (publikacja PDF XeLaTeX)
    ├── AUDIO_PREPROCESSING_AND_CNN_ARCHITECTURE.md # Szczegółowe kompendium matematyczne DSP i 2D CNN
    ├── RAPORT_TESTOW_RZECZYWISTYCH.md         # Raport z badań empirycznych na 4 fizycznych dyskach HDD
    ├── diagramOverView.svg                    # Schemat poglądowy systemu
    ├── adr/
    │   ├── adr.md                             # ADR-001: Niezmienniki potoku DSP i kodowania danych
    │   └── adr-002-mobile-architecture.md     # ADR-002: Architektura aplikacji mobilnej Android
    └── diagrams/                              # 6 diagramów architektonicznych i wykresów ewaluacyjnych (PNG 300 DPI)
```

### Kluczowe diagramy i dokumenty:
- **[docx/TECHNICAL_DOCUMENTATION.md](docx/TECHNICAL_DOCUMENTATION.md)** / **[docx/TECHNICAL_DOCUMENTATION.pdf](docx/TECHNICAL_DOCUMENTATION.pdf)** — pełna dokumentacja techniczna systemu.
- **[docx/adr/adr.md](docx/adr/adr.md)** — ADR-001 (specyfikacja potoku DSP i brak wycieku danych).
- **[docx/adr/adr-002-mobile-architecture.md](docx/adr/adr-002-mobile-architecture.md)** — ADR-002 (architektura aplikacji mobilnej).
- **[docx/AUDIO_PREPROCESSING_AND_CNN_ARCHITECTURE.md](docx/AUDIO_PREPROCESSING_AND_CNN_ARCHITECTURE.md)** — kompendium matematyczne tensorów 3-kanałowych i SMPC.
- **[docx/RAPORT_TESTOW_RZECZYWISTYCH.md](docx/RAPORT_TESTOW_RZECZYWISTYCH.md)** — raport z weryfikacji na 4 rzeczywistych dyskach twardych.
- Diagramy w [docx/diagrams/](docx/diagrams/): [fig1_system_architecture.png](docx/diagrams/fig1_system_architecture.png), [fig2_dsp_pipeline.png](docx/diagrams/fig2_dsp_pipeline.png), [fig3_cnn_smpc_architecture.png](docx/diagrams/fig3_cnn_smpc_architecture.png), [fig4_hybrid_decision_engine.png](docx/diagrams/fig4_hybrid_decision_engine.png), [fig5_android_mvvm_architecture.png](docx/diagrams/fig5_android_mvvm_architecture.png), [fig6_evaluation_metrics.png](docx/diagrams/fig6_evaluation_metrics.png).
