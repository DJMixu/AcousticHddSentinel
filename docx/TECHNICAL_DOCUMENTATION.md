---
title: "Acoustic HDD Sentinel"
subtitle: "Dokumentacja Techniczna Systemu Wibroakustycznej Detekcji Uszkodzeń Mechanicznych HDD"
author: "Zespół Inżynierii Acoustic HDD Sentinel"
date: "25 listopada 2026 r. (dane i wyniki zaktualizowane 17 grudnia 2026 r.)"
abstract: |
  Dokumentacja techniczna systemu **Acoustic HDD Sentinel** — rozwiązania wibroakustycznej diagnostyki dysków twardych łączącego sieć **2D CNN w PyTorch** (`AcousticHddSentinelCNN`, **1 206 756** parametrów, bramka Open-Set OOD **SMPC Option A**), deterministyczny potok DSP zgodny z **ADR-001**, fizycznych strażników widmowych (`RpmHarmonicsAnalyzer` i `DSPAdversarialGuard`) oraz natywną aplikację **Android w 100% czystej Javie 17** (**ADR-002**, ONNX Runtime Mobile FP32/INT8, pełny tryb offline). Wszystkie stałe, wymiary tensorów, ścieżki i metryki pochodzą bezpośrednio z kodu źródłowego oraz zweryfikowanych raportów w repozytorium.
lang: pl
toc: true
toc-depth: 3
toc-title: "Spis treści"
numbersections: true
geometry:
  - a4paper
  - top=22mm
  - bottom=22mm
  - left=18mm
  - right=18mm
mainfont: "Times New Roman"
mainfontoptions:
  - AutoFakeSlant=0.2
sansfont: "Times New Roman"
sansfontoptions:
  - AutoFakeSlant=0.2
monofont: "Hack"
monofontoptions:
  - Scale=0.88
fontsize: 12pt
linestretch: 1.5
colorlinks: true
linkcolor: "PrimaryNavy"
urlcolor: "AccentBlue"
toccolor: "PrimaryNavy"
---

> **Stan dokumentu (2026-12-17):** rozdziały o zbiorze danych i ewaluacji opisują stan bieżący. Opisy architektury, treningu i aplikacji pochodzą z 25 listopada 2026 r. Liczby treningowe w nich (np. `val_acc`) dotyczą starego, nieszczelnego podziału i nie są miarą jakości modelu.

# Przegląd systemu i wymagania architektoniczne

**Acoustic HDD Sentinel** wykrywa i klasyfikuje uszkodzenia mechaniczne dysków twardych (2.5" i 3.5") na podstawie 3-sekundowych okien audio ($22\,050\text{ Hz}$ mono, `66 150` próbek), przekształcanych do trójkanałowego tensora `(128, 259, 3)` i ocenianych dwutorowo:

1. **Sieć neuronowa 2D CNN (`AcousticHddSentinelCNN`):** lekki klasyfikator (`1 206 756` parametrów) z wbudowaną w graf obliczeniowy bramką Open-Set OOD (**SMPC Option A** opartą o `MatMul + view + ReduceMax`, bez `einsum`).
2. **Strażnicy fizyki sygnału (`RpmHarmonicsAnalyzer` + `DSPAdversarialGuard` / `DspPhysicalGuard`):** analiza widma Welcha potwierdzająca stacjonarne harmoniczne wrzeciona ($5400 / 7200 / 10\,000 / 15\,000\text{ RPM}$), test stacjonarności czasowej pitch odrzucający mowę/wibrato, detekcja tonu zablokowanego wirnika (`1050–3500 Hz`) oraz wetowanie szumu wentylatorów PC i zakłóceń środowiskowych.

![Architektura ekosystemu Acoustic HDD Sentinel (Python, ONNX, Android Java 17)](diagrams/fig1_system_architecture.png)

Niezmienniki projektu wynikają z decyzji [ADR-001](adr/adr.md) i [ADR-002](adr/adr-002-mobile-architecture.md):

| ID | Wymaganie | Realizacja i weryfikacja w repozytorium |
|:---------|:-------------------------------------|:----------------------------------------|
| **FR-01** | Klasyfikacja `beeping`, `clicking`, `normal`, `scratching` + tło `ambient` | 4-klasowy 2D CNN + 6-etapowa kaskada fuzji hybrydowej |
| **FR-02** | Okna `3.0 s` (`66 150` próbek @ `22 050 Hz`), nasłuch do `9.0 s` (`5` okien co `1.5 s`) | `AudioRecorder.java` + `AdaptiveAudioRecorderThread` |
| **FR-03** | Bramka ciszy ($\text{RMS} < 0.002$) chroniąca przed szumem własnym ADC | `slice_waveform`, `DspPhysicalGuard`, `RpmHarmonicsAnalyzer` |
| **FR-04** | Lokalna persystencja werdyktu, Softmax, spektrogramu PNG i nagrania WAV | `DiagnosticDbHelper` (SQLite v2, `16` kolumn) |
| **NFR-01** | **Zero Data Leakage** — podział po fizycznym dysku przed cięciem | `data/recording_drive_map.csv`, `split_manifest.json`, `test_project_logic.py` |
| **NFR-02** | Praca w 100% offline (serwerownie air-gapped) | Brak uprawnienia `INTERNET` w `AndroidManifest.xml` |
| **NFR-03** | Parytet matematyczny DSP Python (`librosa`) vs Java 17 | Korelacja Pearsona $r = 0.9992$ (Ch0), $r \ge 0.9927$ (Ch1/Ch2) |
| **NFR-04** | Model brzegowy `< 2 MB` oraz przetwarzanie bez alokacji sterty (Zero GC) | `best_hdd_cnn_model_int8.onnx` = `1.18 MB` (`1 233 983 B`) |
| **NFR-05** | FPR ≤ 5% przy czułości ≥ 85% (sesja 9 s, CV po dyskach) | **Niespełnione:** FPR `6.4%`, czułość `33.7%` (wariant A, CNN + DSP) |


# Taksonomia uszkodzeń i zbiór danych

## Klasy akustyczne i prawdopodobieństwo awarii

Kolejność etykiet w `training_output/classes.json` i `exported_models/classes.json` jest alfabetyczna:

| Indeks | Klasa | Mechanizm fizyczny | Sygnatura czasowo-częstotliwościowa |
|:-------:|:------------|:----------------------------------------|:----------------------------------------|
| `0` | `beeping` | Zatarte łożysko wrzeciona / *stiction* głowic (impulsy PWM stojana) | Ostre prążki wąskopasmowe **`1050–3500 Hz`**, brak rotacji $f_0$ |
| `1` | `clicking` | Uderzenia ramienia VCM o ogranicznik (*Click of Death*) | Pionowe transjenty o wysokim *Crest Factor* ($\ge 4.5$, maks. `143.42`) |
| `2` | `normal` | Sprawna praca łożysk FDB ($5400/7200/10\,000\text{ RPM}$) oraz tło PC/OOD | Grzebień harmoniczny $k \cdot f_0$ ($f_0 \in \{90, 120, 166.67\}\text{ Hz}$), Crest `3.2–4.3` |
| `3` | `scratching` | Tarcie suwaka głowicy o powierzchnię talerza (*head crash*) | Ciągły szum wysokoczęstotliwościowy **`4–10 kHz`** i modulacja Delta-Delta |

Zgodnie z ADR-002 operacyjne prawdopodobieństwo awarii wynosi (próg alarmowy $\ge 0.70$):

$$P(\text{fault}) = P(\text{beeping}) + P(\text{clicking}) + P(\text{scratching}) = p_0 + p_1 + p_3$$

W buforze prototypów SMPC indeksy awarii `[0, 1, 3]` mapowane są na wymiar `(3, ...)` w kolejności `[beeping, clicking, scratching]`.

## Kuracja nagrań, podział Zero Data Leakage i normalizacja

Surowa baza w `data/raw/` liczy **`358` plików audio** w 11 źródłach (`northwind` 82, `outliers_oe` 62, `independent_web_hdd` 57, `freesound_hdd` 42, `harvested_archive` 33, `harvested_freesound` 32, `archive_hdd` 21, `additional` 13, `aesonlabs` 9, `verified_real` 4, `computer_ambient` 3), z rejestrem pochodzenia i sum MD5 w `data/raw/PROCESSED_SOURCES_REGISTRY.json`.

Moduł `ml/prepare_audio_dataset.py` buduje `dataset_categorized/` z **`313` nagrań** (`normal=161`, `clicking=92`, `beeping=30`, `scratching=30`):

- **Bramka ciszy przed wzmocnieniem:** ciche pliki nie są podbijane (usunięto `check_and_boost_audio`); okna z $\text{RMS} < 0.002$ (`RMS_SILENCE_THRESHOLD`, jak `DspConstants.RMS_SILENCE_THRESHOLD` w Javie) są odrzucane.
- **Filtry i deduplikacja:** usuwa mowę (`speech_pct > 5.0%` wg Silero VAD) i duplikaty (MD5 PCM, korelacja obwiedni RMS między formatami, `scripts/check_near_duplicates.py`); wyklucza nagrania nie-HDD.
- **Nagrania tylko do `train`:** syntetyczne profile `synth_*`, domieszka `oe_*` i oryginalne nagrania HDDSynth `github_hdds_*`. W samplerze stanowią odpowiednio 17% i 18% masy klasy `normal` (`--normal-composition`), a `github_hdds_*` liczą się jako nagrania prawdziwe.
- **Holdouty spoza podziału:** `tests/recordings_4min_study/` i `data/raw/computer_ambient/`.

Podział w `ml/hdd_audio_encoder.py` (`seed = 42`, proporcje `0.68 / 0.14 / 0.18`) odbywa się **po fizycznym dysku** (mapa `data/recording_drive_map.csv`), przed cięciem na okna. Losowanie odbywa się osobno dla każdej klasy. Wynik zapisuje `dataset_encoded/split_manifest.json`; checkpointy i `model_card.json` przechowują jego sumę SHA-256.

| Podzbiór | Nagrania (`b/c/n/s`) | Krok okien | Tensory `.npy` `(128, 259, 3)` | Rozkład (`b / c / n / s`) |
|:------------|:-------------------:|:-----------:|:---------------:|:-----------------------|
| **`train`** | `241` (`20/59/143/19`) | `1.5 s` (`50%`) | **`3 788`** | `877 / 542 / 1 076 / 1 293` |
| **`validate`** | `31` (`3/16/7/5`) | `3.0 s` (`0%`) | **`170`** | `21 / 56 / 79 / 14` |
| **`test`** | `41` (`7/17/11/6`) | `3.0 s` (`0%`) | **`290`** | `40 / 94 / 114 / 42` |
| **Łącznie** | **`313`** | — | **`4 248`** | **`938 / 692 / 1 269 / 1 349`** |

Główna ocena modelu nie korzysta z tego podziału, tylko z walidacji krzyżowej po dyskach (rozdz. „Testy i ewaluacja”). `validate` ma za mało dysków (`3` dyski `beeping`), żeby dobierać na nim checkpoint lub bias.

Profilowanie `training_output/normalization_quality_metrics.json` (stan z 25.11.2026, stary zbiór: `353` pliki wejściowe $\to$ `6 840` tensorów) wyjaśnia potrzebę agresywnej normalizacji: rozpiętość surowego RMS wynosi **`597.88×`** (`0.000880` do `0.526211`, średnia `0.076215`), maksymalny Crest Factor sięga `143.420` (`p95 = 65.199`), a offset DC dochodzi do `0.376656`. Po standaryzacji uzyskano **`0` wartości `NaN`/`Inf`**, średnie kanałowe $\approx 0$ (`~1e-9`) oraz odchylenie standardowe **`1.000000`** na wszystkich 3 kanałach (`1.0012%` próbek $>3\sigma$).


# Potok DSP zgodny z ADR-001

Wszystkie moduły Python (`ml/hdd_audio_encoder.py`) i Java 17 (`DspConstants.java`) stosują identyczne stałe:

| Parametr (`Python / Java`) | Wartość | Rola w detekcji uszkodzeń |
|:---------------------------|:--------------------:|:----------------------------------------|
| `TARGET_SR` / `SAMPLE_RATE` | `22 050 Hz` | Pasmo Nyquista `11 025 Hz` obejmuje tarcie do `10 kHz` przy 2× mniejszym strumieniu niż `44.1 kHz` |
| `CHUNK_DURATION` / `CHUNK_SAMPLES` | `3.0 s` (`66 150`) | Mieści min. 3–4 cykle wolnego klikania głowic (`~1.2 Hz`) |
| `OVERLAP_DURATION` | `1.5 s` (`33 075`) | Przesunięcie `50%` w treningu i streamingu Android; `0%` w walidacji/teście |
| `N_FFT` / `HOP_LENGTH` | `1024` / `256` | $\Delta f \approx 21.53\text{ Hz}$ (`513` prążków) i krok `11.61 ms` (`86.13` ramek/s) zachowujący impulsy |
| `N_MELS` / `FMIN`–`FMAX` | `128` / `50–10 000 Hz` | Skala Mel (`htk=False`, Slaney) z odcięciem przydźwięku sieciowego `50 Hz` |
| `TRIM_DB` / `TOP_DB` / `RMS` Gate | `30 dB` / `80 dB` / `0.002` | Przycięcie ciszy brzegowej, kompresja dB mocy oraz odrzucanie okien ciszy (`y[:66150]` fallback) |
| Kształt wyjściowy | `(128, 259, 3)` lub `(3, 128, 259)` | $1 + \lfloor 66\,150 / 256 \rfloor = 259$ ramek czasu, `float32` (`99 456` el., `397 824 B`) |

![Potok przetwarzania sygnałów DSP zgodny z ADR-001](diagrams/fig2_dsp_pipeline.png)

Kolejność czterech transformacji deterministycznych:

1. **Usunięcie DC i normalizacja szczytowa (`normalize_waveform_peak`):** po przejściu bramki $\text{RMS} \ge 0.002$:
   $$y_{\text{centered}}[n] = y[n] - \frac{1}{N}\sum_{i=0}^{N-1} y[i], \qquad y_{\text{norm}}[n] = \frac{y_{\text{centered}}[n]}{\max(\max_k |y_{\text{centered}}[k]|,\; 10^{-6})}$$
2. **STFT (okno Hanna) i Log-Mel (Kanał 0):** widmo mocy $P(k, t) = |X(k, t)|^2$ rzutowane na `128` filtrów Mel Slaney i kompresowane decybelowo:
   $$S_{\text{Mel}}(m, t) = \sum_{k=0}^{512} P(k, t) \cdot H_m(k)$$
   $$S_{\text{LogMel}}(m, t) = \max\!\left(10 \log_{10}\!\left(\frac{\max(S_{\text{Mel}}(m, t), 10^{-10})}{\max_{m',t'} S_{\text{Mel}}(m', t')}\right),\; -80.0\right)$$
3. **Pochodne Savitzky'ego-Golaya $N_w = 9$ (Kanały 1 i 2):** promień $R = 4$ ramek ($\approx 104.5\text{ ms}$):
   $$\Delta(m, t) = \frac{1}{60}\sum_{n=1}^{4} n \cdot \big(S_{\text{LogMel}}(m, t+n) - S_{\text{LogMel}}(m, t-n)\big)$$
   Kanał 2 ($\Delta^2$) odpowiada dopasowaniu wielomianowemu 2. rzędu (`librosa.feature.delta(..., order=2)` / wagi `[28, 7, -8, -17, -20, -17, -8, 7, 28]/462` w Javie).
4. **Standaryzacja Z-score per kanał z podłogą wariancji (`normalize_tensor_zscore`):** chroni przed wzmacnianiem szumu w ciszy przez wektor `channel_min_stds = [1.0, 0.15, 0.08]` i `MIN_STD = 1e-2`:
   $$\sigma_{\text{eff}, c} = \max\!\big(\text{std}(X_c),\; \text{channel\_min\_stds}[c],\; \text{MIN\_STD},\; \epsilon\big), \qquad \hat{X}_c = \frac{X_c - \mu(X_c)}{\sigma_{\text{eff}, c}}$$

> **Uwaga o parytecie Python–Java:** `AudioPreprocessor.java` przekazuje do `normalizeChannelZScore` stałą `EPSILON = 1e-6f` (mimo zdefiniowanych `MIN_STD_*` w `DspConstants.java`); dla sygnałów dyskowych o $\sigma_c > \sigma_{\min, c}$ oba tory są zgodne.


# Architektura 2D CNN, SMPC Option A i eksport ONNX

## Topologia sieci `AcousticHddSentinelCNN`

Model w `ml/model_cnn.py` obsługuje układy `(B, 3, 128, 259)` i `(B, 128, 259, 3)`. Warstwy splotowe mają jądra $3\times 3$ (`padding=1, bias=False`), `BatchNorm` stosuje `eps=1e-3, momentum=0.01`, a `dropout_rate = 0.3` rośnie progresywnie (`0.5×`, `0.75×`, `1.0×`).

| Blok | Operacje | Wymiar wyjściowy | Parametry |
|:----------|:----------------------------------------------|:--------------------|:------------:|
| **Blok 1** | `conv1_1(3->32)` + `conv1_2(32->32)` + `MaxPool2d` + `Dropout2d(0.15)` | `(B, 32, 64, 129)` | `10 208` |
| **Blok 2** | `conv2_1(32->64)` + `conv2_2(64->64)` + `MaxPool2d` + `Dropout2d(0.225)` | `(B, 64, 32, 64)` | `55 552` |
| **Blok 3** | `conv3_1(64->128)` + `conv3_2(128->128)` + `MaxPool2d` + `Dropout2d(0.30)` | `(B, 128, 16, 32)` | `221 696` |
| **Blok 4** | `conv4_1(128->256)` + `conv4_2(256->256)` + `MaxPool2d` + `Dropout(0.30)` | `(B, 256, 8, 16)` | `885 760` |
| **Głowica** | `AdaptiveAvgPool2d((1,1))` $\to$ `Linear(256->128, bias=False)` + `BN` + `ReLU` $\to$ `Dropout(0.30)` $\to$ `Linear(128->4)` | `(B, 4)` | `33 540` |
| **Suma** | **Parametry trenowalne (niezmiennik)** | — | **`1 206 756`** |

![Architektura AcousticHddSentinelCNN z bramkowaniem SMPC OOD i Gałęzią D](diagrams/fig3_cnn_smpc_architecture.png)

## Bramka Open-Set OOD / SMPC Option A

Aby ograniczyć zawyżoną pewność Softmax na sygnałach spoza dziedziny (OOD), sieć zawiera nietrenowalne bufory (`use_open_set`, `fault_prototypes`, `fault_thresholds`, `gamma = 12.0`). Wariant **SMPC Option A** zastępuje `torch.einsum` operacjami kompatybilnymi z mobilnym ONNX Runtime INT8 (`MatMul + view + ReduceMax`):

$$\mathbf{z}_{\text{norm}} = \frac{\mathbf{z}}{\|\mathbf{z}\|_2}, \qquad \text{sims} = \big(\mathbf{z}_{\text{norm}} \, \mathbf{P}_{\text{flat}}^T\big).\text{view}(B, 3, M), \qquad \cos\theta_k = \max_{m \in \{1,\dots,M\}} \text{sims}_{:, k, m}$$

$$g_k = \sigma\Big(\gamma \cdot \big(\cos\theta_k - \tau_k\big)\Big), \qquad \text{suppression}_k = \ln(g_k + 10^{-4}) \in [-9.2103,\; 0.0]$$

Tłumienie trafia do logitów awarii `[0, 1, 3]` (`normal` otrzymuje `0.0`). W punkcie kontrolnym `training_output/best_hdd_cnn_model.pt` bufor ma kształt `(3, 128)`, $\gamma = 12.0$, a progi `fault_thresholds = [0.422595, 0.363302, 0.419861]`. W trybie wielomodalnym (`train_cnn.py --use-smpc`) działają `SubCenterArcMarginLoss` (`margin = 0.25 rad`, `scale = 16.0`, `label_smoothing = 0.03`), kara ortogonalności i `spherical_kmeans` na $S^{127}$:

$$\mathcal{L}_{\text{ortho}} = \sum_{k=0}^{K-1} \sum_{m_1 < m_2} \max\!\big(0,\; W_{k,m_1} \cdot W_{k,m_2} - 0.30\big), \qquad \lambda_{\text{ortho}} = 0.10$$

## Trening, Seed Ensembling i eksport ONNX

- **Trening (`ml/train_cnn.py`, `ml/dataset_pytorch.py`):** `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `ReduceLROnPlateau` (`factor=0.5`, `patience=3`), `EarlyStopping` (`patience=8`), `batch_size=32`, `SpecAugment` w locie (`max_freq_mask=16`, `max_time_mask=24`), zbalansowane wagi klas (`beeping=1.3097`, `clicking=1.2306`, `normal=1.5000`, `scratching=0.9900`). Zapisany `best_hdd_cnn_model.pt` (`4.63 MB`) osiągnął najlepsze `val_loss=0.833178` (`val_acc=71.43%`) w epoce `5`.
- **Komitet (`ml/train_ensemble.py`):** uśrednianie miękkie (*Soft Voting*) 3 modeli o ziarnach `[42, 123, 777]` (`fused_ensemble_model.pt`, `13.89 MB`).
- **Eksport (`ml/export_model.py`, Opset 16, `dynamo=False`):** dynamiczna oś `batch_size`, wejście `input_audio_tensor: [B, 3, 128, 259]`, wyjście `probabilities: [B, 4]` z osadzonymi buforami OOD i automatyczną synchronizacją do `android/app/src/main/assets/`:
  - `best_hdd_cnn_model.onnx` (FP32): **`4 833 479 B` (`4.61 MB`, `64` węzły)**
  - `best_hdd_cnn_model_int8.onnx` (Dynamic `QInt8`): **`1 233 983 B` (`1.18 MB`, `121` węzłów — redukcja o `74.47%`)**
  - `classes.json` (`77 B`), `model_card.json` (`1 243 B`) oraz opcjonalny TorchScript (`.pt`) / PyTorch Mobile (`.ptl`).


# Hybrydowy strażnik fizyczny i silnik fuzji

![Kaskada decyzyjna hybrydowego silnika detekcji](diagrams/fig4_hybrid_decision_engine.png)

## Analizator harmonicznych RPM (`ml/rpm_harmonics_analyzer.py`)

Po przejściu bramki ciszy (`rms >= 0.002`) moduł wylicza widmo Welcha (`nperseg=8192`, `noverlap=4096`, okno Hanna, $\Delta f \approx 2.69\text{ Hz}$):

- **Profile grzebieni `RPM_PROFILES`:** `5400_rpm` ($f_0=90\text{ Hz}$, pasmo `85.5–94.5 Hz`, mnożniki `{2,3,4,5,6,8,9,10,12}` z harmonicznymi stojana 2.5"), `7200_rpm` ($120\text{ Hz}$, `{2,3,4,5,6,12}`), `10000_rpm` ($166.67\text{ Hz}$, `{2,3,4,6,12}`).
- **Detekcja grzebienia (`evaluate_harmonic_comb`):** prążek zaliczany przy $h_{\text{peak}}/h_{\text{bg}} > 1.6$ i $h_{\text{peak}} > 0.05 \cdot \overline{\text{spec}}$; akceptacja przy wariancie wielopasmowym (`harmonic_hits >= 2`, `comb_score >= 3.0`, `f0_prominence >= 2.2` lub `>= 1.8` dla `>= 3` trafień) lub wirniku FDB (`has_2nd_harmonic_hit`, `f0_prominence >= 3.0`, ostrość piku $\ge 6.0$).
- **Stacjonarność pitch (`verify_temporal_pitch_stationarity`):** interpolacja paraboliczna $f_0$ w 5 niespójnych przesunięciach (`[0.0, 0.37, 0.83, 1.41, 2.11] * sr`, `n_fft=4096`); dryf $> 1.5\text{ Hz}$ odrzuca rotację (ochrona przed mową i wibrato).
- **Detekcja *Stall Beep*:** przy braku rotacji skanuje `1050–3500 Hz` (udział energii $\ge 0.005$, prominencja w oknie $\pm 65\text{ Hz}$ z wyłączeniem $\pm 12\text{ Hz}$ równa $\ge 2.0$).

## Strażnik adwersarialny (`ml/dsp_adversarial_guard.py`) i kaskada fuzji

`DSPAdversarialGuard` analizuje `8` cech kanału Log-Mel (`narrowband_ratio`, `temporal_stability`, `mel_entropy`, `transient_density`, `inter_event_cv`, `periodicity_score`, `num_events`, `event_spectral_consistency`) oraz statystyki fali czasowej w 8 regułach:

1. **`is_coil_whine`:** `narrowband_ratio > 0.22`, `temporal_stability > 0.93`, `transient_density < 0.012` — blokuje fałszywy `scratching > 0.25`.
2. **`is_periodic_metronome`:** `num_events >= 3`, `inter_event_cv < 0.005`, `event_spectral_consistency > 0.96` — odrzuca sztuczne metronomy.
3. **`is_aerodynamic_fan`:** nachylenie widma `slope (100–4000 Hz) < -1.80`, `kurtosis < 4.5`, `crest < 4.2` (z bezpiecznikiem przy `crest > 6.5`, `kurtosis > 6.0` lub energii $>4\text{ kHz} > 15\%$).
4. **`is_microphone_clipped_or_distorted` + Smart Clipping Bypass:** blokuje nasycenie ADC (`peak >= 0.35`, `clip_ratio > 0.02`, `max_run >= 3`), ale przepuszcza autentyczne zderzenia *Crash Stop* (`crest >= 4.5` i energia $>4\text{ kHz} > 18\%$) oraz `stall_beep`.
5. **`is_city_traffic_noise`:** $>75\%$ energii poniżej `300 Hz` i $<3.5\%$ powyżej `4 kHz`.
6. **Weto rotacji na `beeping` / filtr beztransjentowego `clicking` / `is_enterprise_spindle_windage`:** rotacja wyklucza `beeping > 0.15`; brak zdarzeń przekierowuje fałszywe `clicking` do `scratching` lub `normal`; szum `10–15k RPM` nie wyzwala fałszywego `scratching`.

**Kaskada decyzyjna (`ml/hybrid_acoustic_sentinel.py`):** (1) `rms < 0.002` $\to$ `SILENCE`; (2) **Gałąź A:** `has_rotation` bez klików (`!(crest > 4.5 and p1 > 0.40)`) i bez `stall_beep` $\to$ `normal`; (3) **Gałąź B:** `crest > 4.5` i `p1 > 0.40` $\to$ `clicking`; (4) **Gałąź C:** `has_stall_beep` bez rotacji i `p2 < 0.80` $\to$ `beeping`; (5) **Gałąź D (SMPC + PC OOD):** `scratching` zatwierdzane wyłącznie przy `top_prob >= 0.70` i `cos_sim[2] >= fault_thresholds[2]` (domyślnie `0.40`), inaczej bezpieczne `ambient_pc`; (6) Fallback do wiodącej klasy CNN.


# Aplikacja mobilna Android (Java 17, ADR-002)

> **Uwaga architektoniczna:** Wczesny szkic w [adr-002-mobile-architecture.md](adr/adr-002-mobile-architecture.md) wspomina o Kotlinie, Room i `StateFlow`. Produkcyjna aplikacja w `android/` została w całości napisana w **100% w czystej Javie 17 (Zero Kotlin)** z użyciem **MVVM (`LiveData` + `ExecutorService`)**, natywnego `SQLiteOpenHelper` (wersja 2), Gradle `8.4`, AGP `8.3.2`, `minSdk = 26`, `targetSdk = 34`, `onnxruntime-android:1.17.1`, `material:1.11.0`, bez uprawnienia `INTERNET`.

![Architektura aplikacji mobilnej Android (Java 17, MVVM, Strategy, Zero-GC DSP)](diagrams/fig5_android_mvvm_architecture.png)

**Inwentarz 30 typów Java w `com.acoustichddsentinel` (`AcousticSentinelApp` + 5 pakietów):**

| Pakiet | Klasy / interfejsy (`30` łącznie) | Kluczowa odpowiedzialność |
|:-------------|:-----------------------------------|:--------------------------------------------|
| *(root)* | `AcousticSentinelApp` | Inicjalizacja aplikacji w trybie 100% offline |
| `audio` (`5`) | `AudioChunk`, `AudioPreferences`, `AudioRecorder`, `WavAudioSaver`, `AudioPlaybackHelper` | Tryb RAW, decymator FIR 79 tapów, bufor `sampleBuffer`, WAV |
| `dsp` (`7`) | `DspConstants`, `StftTransformer`, `MelFilterBank`, `AudioPreprocessor`, `RpmHarmonicsAnalyzer`, `DspPhysicalGuard`, `SpectrogramImageSaver` | Potok Zero-GC FFT Radix-2, bank Slaney, Savitzky-Golay `N=9`, Welch 4096, weta fizyczne, PNG Inferno `259×128` |
| `ml` (`8`) | `ModelType`, `DiskFailureDetector`, `ClassificationResult`, `ModelPreferences`, `LegacyCnnDetector`, `AlternativeCnnDetector`, `ModelStrategyManager`, `AcousticClassifier` | Wzorzec Strategii (zamykanie `OrtSession`), fallback `INT8 -> FP32`, mapowanie zaleceń serwisowych |
| `data` (`3`) | `DiagnosticModel`, `DiagnosticDbHelper`, `DiagnosticRepository` | SQLite `"acoustic_sentinel.db"` v2 (`16` kolumn, migracja v1 $\to$ v2), CRUD |
| `ui` (`6`) | `DiagnosticUiState`, `MainViewModel`, `MainActivity`, `DiagnosticAdapter`, `FaqBottomSheetDialog`, `SystemSpecsBottomSheetDialog` | Material 3, animacja radaru `1200 ms`, adaptacyjny nasłuch `3–9 s` i Early Stopping |

- **Akwizycja RAW i buforowanie (`AudioRecorder`):** kaskada źródeł `VOICE_RECOGNITION` $\to$ `UNPROCESSED` (`+18.06 dB`) $\to$ `MIC` (`+12.04 dB`) z wyłączonymi filtrami NS/AGC/AEC (`AudioFxController`); przy `44.1 kHz` działa `ButterworthDecimator` (nazwa historyczna): FIR o fazie liniowej, 79 tapów (`remez`, pasmo `0–10 kHz` z falistością `≤ 0.009 dB`, tłumienie `≥ 65.7 dB` od `12.05 kHz`, opóźnienie grupowe `39` próbek przy `44.1 kHz`), decymacja 2:1 bez przycinania szczytów. Wątek `"AdaptiveAudioRecorderThread"` zapisuje do **prealokowanego liniowego bufora przesuwnego `sampleBuffer`** (`214 834` floatów dla `9 s`, `ReentrantLock`), wycina co `1.5 s` okno `3.0 s` i wzmacnia ciche okna (`0.0003f <= rms < 0.005f`) do `TARGET_BOOST_RMS = 0.025f` (maks. `40.0f`).
- **Zero-GC DSP i Strategia ONNX:** `AudioPreprocessor` prealokuje wszystkie macierze w konstruktorze (`preallocatedFlatTensor[99456]`). `LegacyCnnDetector` próbuje załadować `best_hdd_cnn_model_int8.onnx` i w razie `ORT_NOT_IMPLEMENTED` (np. brak jądra `ConvInteger(10)` na desktopowym x86_64 JVM) automatycznie przechodzi na FP32 (`best_hdd_cnn_model.onnx`). `MainViewModel` zwraca `fault` przy $\ge 2$ oknach z $P(\text{fault}) \ge 0.70$, `normal` przy potwierdzonej rotacji RPM lub `ambient`.

**Zweryfikowany parytet numeryczny Python (`librosa 0.11.0`) vs Java 17 (JDK `17.0.21+9`, sygnał `seed=42`):**

| Kanał tensora `(3, 128, 259)` | Pearson $r$ | MAE (całość) | MAE ($t=5..253$) | Przyczyna różnic na krawędziach ($t < 4, t > 254$) |
|:------------------------|:-----------:|:------------:|:-------------:|:-----------------------------------------|
| **Kanał 0 (Log-Mel)** | **`0.999215`** | `5.57e-3` | **`2.21e-3`** | `librosa.stft` używa zero-paddingu, a `StftTransformer` reflect-pad |
| **Kanał 1 (Delta)** | **`0.992679`** | `3.34e-2` | `1.56e-2` | `savgol_filter(interp)` vs powtarzanie wartości brzegowych `dRow[4]`/`dRow[254]` |
| **Kanał 2 (Delta-Delta)** | **`0.993139`** | `3.37e-2` | `1.61e-2` | Kumulacja różnic brzegowych Kanału 1 (`MelFilterBank` zgodny $< 4\times 10^{-9}$) |


# Testy i ewaluacja

## Zestawienie pakietów testowych (stan 2026-12-17)

Wszystkie pakiety zwracają niezerowy kod wyjścia przy błędzie. Skrypty w `scripts/` (`evaluate_app_pipeline_on_dataset.py`, `full_dataset_fault_detection_rate.py`, `simulate_full_pipeline_dataset.py`, `stress_test*.py`) są raportami bez asercji, a nie testami.

| Pakiet testowy | Zakres weryfikacji | Wynik |
|:-----------------------------------------|:-----------------------------------------|:-----------------:|
| `tests/test_project_logic.py` | Niezmienniki ADR-001, brak wycieku między splitami, format `(128,259,3)`, zgodność modelu Androida | **`6 / 6`** |
| `tests/test_smpc_architecture.py` | SMPC Option A, prototypy, kary `reduction="sum"`, eksport ONNX | **`17 / 17`** |
| `tests/test_rpm_harmonics_analyzer.py` | Harmoniczne RPM, odrzucanie mowy, stall beep, granice binów | **`14 / 14`** |
| `tests/test_dsp_guard_and_pipeline.py` | Strażnik DSP, deduplikacja, enkoder | **`13 / 13`** |
| `tests/test_computer_sound_rejection.py` | Decyzja okna jak w aplikacji (`ml/app_parity.py`, model INT8 z assetów) | **`13` OK + `2` expectedFailure** |
| `tests/test_sampler_and_drive_split.py` | Skład klasy `normal` w samplerze, podział po fizycznym dysku, ukryte duplikaty | **`15 / 15`** |
| `tests/test_training_provenance.py` | Proweniencja checkpointu, ochrona przed nadpisaniem | **`2 / 2`** |
| `tests/test_export_and_calibration_safety.py` | Eksport etapowy, parytet FP32/INT8, kalibracja biasu | **`12 / 12`** |
| `tests/test_low_priority_ml.py`, `tests/test_low_priority_scripts.py` | Ścieżki latentne z audytu 2026-12-16 | **`19 / 19`**, **`15 / 15`** |
| `tests/verify_dsp_parity_python_java.py` | Parytet numeryczny DSP i strażników Python vs Java | `max_abs_diff < 1e-4` |
| `cd android && ./gradlew test` | Testy jednostkowe Java 17 | **`133 / 133`** |

Dwa `expectedFailure` to prawdziwe błędy aplikacji, a nie wady testu: zatarte wrzeciono jest klasyfikowane jako `normal`, a syntetyczny dysk 7200 RPM z drapaniem jest wetowany przez regułę coil whine.

## Główna ocena: walidacja krzyżowa po fizycznych dyskach

Wcześniejsze wersje tego rozdziału podawały Macro F1 `84.63%` (`N=117`), a później Accuracy `70.74%` i czułość `80.05%` (`6 840` tensorów). **Te liczby są nieważne** i zostały wycofane:

1. klasa `normal` była początkowo w całości syntetyczna (model odróżniał syntezę od nagrania);
2. te same nagrania (duplikaty MD5, pary MP3/WAV, nagrania tego samego dysku) trafiały do różnych splitów;
3. dane i podział przebudowano po obejrzeniu zbioru `test`, a raportowano najlepszy z 3 seedów;
4. test szczelności porównywał tylko prefiksy nazw plików.

Obecny protokół (`scripts/cross_validate.py`, `scripts/cv_analyze.py`):

- 5 foldów `StratifiedGroupKFold` po `drive_id` (mapa `data/recording_drive_map.csv`);
- `179` fizycznych dysków: `44` sprawne i `135` uszkodzone, każdy oceniany dokładnie raz w powtórzeniu;
- nagrania `synth_*`, `oe_*` i `github_hdds_*` zawsze w `train`;
- decyzja na poziomie sesji 9 s jak w aplikacji: 5 okien, awaria gdy co najmniej 2 okna mają $P(\text{fault}) \ge 0.70$;
- bias klasy `normal` dobierany cross-fit na pozostałych foldach (cel FPR 5%);
- równa waga dysków, 95% CI z bootstrapu po dyskach.

**Kryteria akceptacji:** FPR ≤ 5% i czułość ≥ 85%.

![Walidacja krzyżowa po dyskach: czułość i FPR wariantów A/B/C (`scripts/plot_cv_metrics.py`, `cv_runs/cv_report_dsp_v2.json`)](diagrams/fig6_evaluation_metrics.png)

| Wariant | Tryb | Powt. | FPR (95% CI) | Czułość (95% CI) |
|:------------------------------|:-----------|:---:|:---------------:|:----------------:|
| **A: przepis v5, seed 777** | CNN | 3 | `7.1%` (3.3–11.6) | `31.1%` (26.4–35.7) |
| | CNN + DSP | 3 | `6.4%` (2.7–11.0) | `33.7%` (28.8–38.4) |
| B: komitet 777 + 42 + 123 | CNN | 1 | `5.1%` (1.1–10.1) | `33.5%` (26.4–40.7) |
| | CNN + DSP | 1 | `5.0%` (1.4–9.5) | `38.2%` (30.9–45.6) |
| C: `normal` real/oe/synth = 80/10/10 | CNN | 3 | `5.9%` (2.7–9.7) | `23.5%` (19.3–27.9) |
| | CNN + DSP | 3 | `5.0%` (2.1–8.6) | `23.2%` (18.7–28.0) |

Tryb „CNN + DSP” to strażnik po poprawkach M7/M8/M10/L1–L3 (`cv_runs/SUMMARY_dsp_v2.md`).

**Wnioski:**

- **Żaden wariant nie spełnia kryteriów.** Cel czułości 85% leży daleko poza przedziałami ufności. Nie wytrenowano modelu `smpc_v7`, a aplikacja zostaje na `smpc_v5_calibrated`. Model v5 nie był oceniony tym protokołem, więc to wynik „v7 się nie nadaje”, a nie dowód, że v5 jest lepszy.
- **C odpada:** czułość istotnie niższa niż w A (Δ −7.6 pp, CI −12.8…−2.3).
- **B jest obiecujący, ale niepotwierdzony.** Ma jedno powtórzenie i dzieli seed 777 z A. W porównaniu z powtórzeniem 0 wariantu A czułość CNN jest wyższa o +7.0 pp (CI +0.8…+13.6).
- **Strażnik DSP nie zmienia istotnie FPR** (A: ΔFPR −0.7 pp, CI −2.9…+1.3).
- **Bias klasy `normal` jest niestabilny** (A: 2.2 / 3.8 / 3.45 w kolejnych powtórzeniach), więc pojedynczy próg produkcyjny byłby arbitralny na poziomie ±1 logitu.
- **Wąskim gardłem są dane:** czułość ~30% przy FPR ≈ 5% wynika z małej liczby nagrań awarii na dysk i braku holdoutu nagranego telefonem. Dalsze strojenie przepisu na tych samych foldach groziłoby przeuczeniem się do CV.

## Model w aplikacji i holdouty (wyniki pomocnicze)

- **`smpc_v5_calibrated`** (`training_output/LAST_RUN_SUMMARY.md`), oceniony na starym podziale po pliku (`241` okien `test`): Accuracy `62.66%`, Macro F1 `53.32%`. Potok aplikacji z DSP: czułość `48.09%` przy FPR `7.27%`. Wynik jest optymistyczny, bo ten `test` służył do wyboru wariantu, a podział zawierał pary MP3/WAV.
- **Holdout `4-min study`** (4 sprawne dyski z jednej sesji, `320` okien): FPR `0.31%` (1/320). **`PC ambient`** (`33` okna): `0/33`. Przy 4 dyskach z jednej sesji ten wynik nie jest statystycznie rozstrzygający.
- **`smpc_v6`** (podział po dyskach, `247` okien `test`): FPR `25.8%` (CI 10–45%), czułość `66.7%` (51–82%). Model nie został wyeksportowany.
- **Stress test GPU** (`AMD RX 9060 XT`, `vram_stress_test_report.json`): `2 320.64` wycinków/s, `p50 = 27.53 ms` na batch `64`, `0` wartości `NaN`/`Inf`.

# Szybki start i narzędzia operacyjne

```bash
# 1. Środowisko i regeneracja danych (wymaga nagrań w data/raw/)
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python ml/prepare_audio_dataset.py && python ml/hdd_audio_encoder.py

# 2. Trening PyTorch (opcjonalnie --use-smpc / train_ensemble.py) i eksport ONNX z auto-sync Androida
python ml/train_cnn.py --epochs 35 --batch-size 32 --output-dir ./training_output
python ml/export_model.py --weights training_output/best_hdd_cnn_model.pt --output-dir exported_models

# 3. Testy (raporty w scripts/ nie mają asercji)
python tests/test_project_logic.py
python tests/test_smpc_architecture.py
python tests/test_rpm_harmonics_analyzer.py
python tests/test_computer_sound_rejection.py
python scripts/full_dataset_fault_detection_rate.py
python scripts/evaluate_app_pipeline_on_dataset.py
cd android && ./gradlew testDebugUnitTest --rerun-tasks --console=plain && cd ..
python scripts/simulate_full_pipeline_dataset.py

# 4. Budowanie APK i analiza pliku WAV / mikrofonu ALC1220
./scripts/install_apk.sh --build
./scripts/record_mic.sh 3 /tmp/hdd_sample.wav && python ml/hybrid_acoustic_sentinel.py --input /tmp/hdd_sample.wav
```

**Narzędzia w `scripts/` (`14` plików):**

| Skrypt / Plik | Rola operacyjna |
|:----------------------------------|:--------------------------------------------------------|
| `install_apk.sh` | Budowanie APK (`--build`), instalacja ADB, nadanie `RECORD_AUDIO` i start `.ui.MainActivity` |
| `record_mic.sh` / `audio_hardware_config.json` | Nagrywanie `22 050 Hz` Mono z podstawowego mikrofonu `Realtek ALC1220` i pomiar RMS / Crest / Clipping |
| `local_llm_bridge.py`, `start_services.sh`, `stop_services.sh` | Orkiestracja lokalnych modeli Ollama na 16 GB VRAM (`Qwen3.8-27B` 128k ctx + `qwen2.5-coder:14b`, `7` presetów) |
| `create_notebooklm_bundle.py` | Eksport dokumentacji i metryk do `/tmp/notebooklm_staging` |
| `harvest_*.py`, `curate_freesound.py`, `deep_audio_curation.py`, `detect_speech_silero.py` | Pozyskiwanie próbek HDD, konwersja `22 050 Hz` Mono, filtracja mowy Silero VAD (`<= 5%`) i deduplikacja MD5 |
