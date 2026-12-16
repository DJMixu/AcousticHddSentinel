---
title: "Acoustic HDD Sentinel"
subtitle: "Dokumentacja Techniczna Systemu Wibroakustycznej Detekcji Uszkodzeń Mechanicznych HDD"
author: "Zespół Inżynierii Acoustic HDD Sentinel"
date: "25 listopada 2026 r."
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
| **NFR-01** | **Zero Data Leakage** — podział wyłącznie na całych plikach przed cięciem | `SPLIT_RATIOS = (0.68, 0.14, 0.18)`, `test_project_logic.py` |
| **NFR-02** | Praca w 100% offline (serwerownie air-gapped) | Brak uprawnienia `INTERNET` w `AndroidManifest.xml` |
| **NFR-03** | Parytet matematyczny DSP Python (`librosa`) vs Java 17 | Korelacja Pearsona $r = 0.9992$ (Ch0), $r \ge 0.9927$ (Ch1/Ch2) |
| **NFR-04** | Model brzegowy `< 2 MB` oraz przetwarzanie bez alokacji sterty (Zero GC) | `best_hdd_cnn_model_int8.onnx` = `1.18 MB` (`1 233 983 B`) |
| **NFR-05** | Ochrona przed fałszywymi alarmami wentylatorów PC i zdrowych HDD | `0.00%` FPR na `320` oknach fizycznych HDD i `33` oknach tła PC |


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

Moduł `ml/prepare_audio_dataset.py` buduje zbiór **`388` skategoryzowanych plików `.wav`** (`normal=204`, `clicking=112`, `beeping=37`, `scratching=35`):

- Wzmacnia ciche nagrania ($0 < \text{RMS} < 0.002$) do `target_rms = 0.025` (`check_and_boost_audio`).
- Filtruje mowę (`speech_pct > 5.0%` wg Silero VAD w `freesound_hdd`), deduplikuje warianty `_mp3`/`_m4a` i wyklucza `10` plików nieakustycznych (`known_ood_non_acoustic`).
- Dołącza pocięte fragmenty 24 s z 4 fizycznych dysków (`tests/recordings_4min_study/`) oraz generuje `45` syntetycznych profili klasy `normal` (`15 × 5400 RPM`, `15 × 7200 RPM`, `15 ×` wentylatory PC `900–1800 RPM`).

Podział w `ml/hdd_audio_encoder.py` (`split_files`, `RANDOM_SEED = 42`, `SPLIT_RATIOS = (0.68, 0.14, 0.18)`) odbywa się **przed** cięciem na okna, zapewniając `0` wspólnych plików bazowych między podzbiorami:

| Podzbiór | Pliki `.wav` (`b/c/n/s`) | Krok okien | Augmentacja `pitch_shift` | Tensory `.npy` `(128, 259, 3)` | Rozkład (`b / c / n / s`) |
|:------------|:-------------------:|:-----------:|:------------------------:|:---------------:|:-----------------------|
| **`train`** (`68%`) | `262` (`25/76/138/23`) | `1.5 s` (`50%`) | `b,s`: $3\times$ (`0,±1.5`); `n`: $2\times$ (`0,+1.0`); `c`: $1\times$ | **`6 045`** | `881 / 998 / 2 624 / 1 542` |
| **`validate`** (`14%`) | `52` (`5/15/28/4`) | `3.0 s` (`0%`) | Brak | **`279`** | `27 / 82 / 148 / 22` |
| **`test`** (`18%`) | `74` (`7/21/38/8`) | `3.0 s` (`0%`) | Brak | **`516`** | `63 / 107 / 303 / 43` |
| **Łącznie** | **`388`** | — | — | **`6 840`** | **`971 / 1 187 / 3 075 / 1 607`** |

Profilowanie `training_output/normalization_quality_metrics.json` (`353` pliki wejściowe $\to$ `6 840` tensorów) wyjaśnia potrzebę agresywnej normalizacji: rozpiętość surowego RMS wynosi **`597.88×`** (`0.000880` do `0.526211`, średnia `0.076215`), maksymalny Crest Factor sięga `143.420` (`p95 = 65.199`), a offset DC dochodzi do `0.376656`. Po standaryzacji uzyskano **`0` wartości `NaN`/`Inf`**, średnie kanałowe $\approx 0$ (`~1e-9`) oraz odchylenie standardowe **`1.000000`** na wszystkich 3 kanałach (`1.0012%` próbek $>3\sigma$).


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
| `audio` (`5`) | `AudioChunk`, `AudioPreferences`, `AudioRecorder`, `WavAudioSaver`, `AudioPlaybackHelper` | Tryb RAW, decymator Butterwortha 4. rzędu, bufor `sampleBuffer`, WAV |
| `dsp` (`7`) | `DspConstants`, `StftTransformer`, `MelFilterBank`, `AudioPreprocessor`, `RpmHarmonicsAnalyzer`, `DspPhysicalGuard`, `SpectrogramImageSaver` | Potok Zero-GC FFT Radix-2, bank Slaney, Savitzky-Golay `N=9`, Welch 4096, weta fizyczne, PNG Inferno `259×128` |
| `ml` (`8`) | `ModelType`, `DiskFailureDetector`, `ClassificationResult`, `ModelPreferences`, `LegacyCnnDetector`, `AlternativeCnnDetector`, `ModelStrategyManager`, `AcousticClassifier` | Wzorzec Strategii (zamykanie `OrtSession`), fallback `INT8 -> FP32`, mapowanie zaleceń serwisowych |
| `data` (`3`) | `DiagnosticModel`, `DiagnosticDbHelper`, `DiagnosticRepository` | SQLite `"acoustic_sentinel.db"` v2 (`16` kolumn, migracja v1 $\to$ v2), CRUD |
| `ui` (`6`) | `DiagnosticUiState`, `MainViewModel`, `MainActivity`, `DiagnosticAdapter`, `FaqBottomSheetDialog`, `SystemSpecsBottomSheetDialog` | Material 3, animacja radaru `1200 ms`, adaptacyjny nasłuch `3–9 s` i Early Stopping |

- **Akwizycja RAW i buforowanie (`AudioRecorder`):** kaskada źródeł `VOICE_RECOGNITION` $\to$ `UNPROCESSED` (`+18.06 dB`) $\to$ `MIC` (`+12.04 dB`) z wyłączonymi filtrami NS/AGC/AEC (`AudioFxController`); przy `44.1 kHz` działa IIR `ButterworthDecimator` (`fc = 9500 Hz`, 2 sekcje biquad bez przycinania szczytów). Wątek `"AdaptiveAudioRecorderThread"` zapisuje do **prealokowanego liniowego bufora przesuwnego `sampleBuffer`** (`214 834` floatów dla `9 s`, `ReentrantLock`), wycina co `1.5 s` okno `3.0 s` i wzmacnia ciche okna (`0.0003f <= rms < 0.005f`) do `TARGET_BOOST_RMS = 0.025f` (maks. `40.0f`).
- **Zero-GC DSP i Strategia ONNX:** `AudioPreprocessor` prealokuje wszystkie macierze w konstruktorze (`preallocatedFlatTensor[99456]`). `LegacyCnnDetector` próbuje załadować `best_hdd_cnn_model_int8.onnx` i w razie `ORT_NOT_IMPLEMENTED` (np. brak jądra `ConvInteger(10)` na desktopowym x86_64 JVM) automatycznie przechodzi na FP32 (`best_hdd_cnn_model.onnx`). `MainViewModel` zwraca `fault` przy $\ge 2$ oknach z $P(\text{fault}) \ge 0.70$, `normal` przy potwierdzonej rotacji RPM lub `ambient`.

**Zweryfikowany parytet numeryczny Python (`librosa 0.11.0`) vs Java 17 (JDK `17.0.21+9`, sygnał `seed=42`):**

| Kanał tensora `(3, 128, 259)` | Pearson $r$ | MAE (całość) | MAE ($t=5..253$) | Przyczyna różnic na krawędziach ($t < 4, t > 254$) |
|:------------------------|:-----------:|:------------:|:-------------:|:-----------------------------------------|
| **Kanał 0 (Log-Mel)** | **`0.999215`** | `5.57e-3` | **`2.21e-3`** | `librosa.stft` używa zero-paddingu, a `StftTransformer` reflect-pad |
| **Kanał 1 (Delta)** | **`0.992679`** | `3.34e-2` | `1.56e-2` | `savgol_filter(interp)` vs powtarzanie wartości brzegowych `dRow[4]`/`dRow[254]` |
| **Kanał 2 (Delta-Delta)** | **`0.993139`** | `3.37e-2` | `1.61e-2` | Kumulacja różnic brzegowych Kanału 1 (`MelFilterBank` zgodny $< 4\times 10^{-9}$) |


# Testy, ewaluacja i eksperyment pełnego potoku

## Zestawienie oficjalnych pakietów testowych

| Pakiet testowy | Zakres weryfikacji | Wynik |
|:-----------------------------------------|:-----------------------------------------|:-----------------:|
| `tests/test_project_logic.py` | Analiza AST `8` skryptów, brak wycieku danych, format `(128,259,3)` `.npy`, zgodność MD5 ONNX Androida | **`6 / 6` PASS** |
| `tests/test_smpc_architecture.py` | SMPC Option A (brak `einsum`), kształt prototypów, tłumienie OOD, eksport ONNX | **`7 / 7` PASS** |
| `tests/test_rpm_harmonics_analyzer.py` | `5400/7200/10000 RPM`, grzebień harmoniczny, odrzucanie mowy z wibrato i tła PC, `stall_beep` | **`9 / 9` PASS** |
| `tests/test_computer_sound_rejection.py` | Odporność fuzji na wentylatory PC, coil whine GPU i ciche sygnały `45 dB` | **`6 / 6` PASS** |
| `scripts/full_dataset_fault_detection_rate.py` | Audyt ONNX FP32 + `DSPAdversarialGuard` na 100% zakodowanego zbioru (`6 840` tensorów) | **PASS** (`80.05%` @ `0.70`) |
| `scripts/evaluate_app_pipeline_on_dataset.py` | Porównanie potoku z DSP vs bez DSP na zbiorze testowym, szumie PC (`33`) i 4 HDD (`320`) | **PASS** (`0.00%` FPR) |
| `cd android && ./gradlew testDebugUnitTest` | Testy jednostkowe i integracyjne Java 17 (ONNX, SQLite, Zero-GC DSP, Audio, UI) | **`17` klas, `92 / 92` PASS** |

![Ewaluacja ilościowa systemu Acoustic HDD Sentinel na podstawie metryk JSON](diagrams/fig6_evaluation_metrics.png)

## Wyniki na podziałach testowych i badaniach empirycznych

Porównanie aktualnego podziału `dataset_encoded/test` (`N=516`) ze starszymi migawkami (`N=358` z `test_evaluation_summary.json` i historycznym `N=117`):

| Model / Migawka | Zbiór | Acc | W-F1 | M-F1 | beeping | clicking | normal | scratch. |
|:---------------------------|:-------------|------:|------:|------:|--------:|---------:|-------:|---------:|
| **`best_hdd_cnn_model_int8.onnx`** *(INT8)* | Bieżący (`N=516`) | **`71.32%`** | **`71.20%`** | **`57.86%`** | `35.77%` | `54.55%` | **`86.84%`** | `54.29%` |
| `best_hdd_cnn_model.onnx` *(FP32)* / `.pt` | Bieżący (`N=516`) | `70.74%` | `70.63%` | `57.13%` | `34.15%` | `54.55%` | `86.33%` | `53.52%` |
| `fused_ensemble_model.pt` *(bez OOD)* | Bieżący (`N=516`) | `35.66%` | `30.41%` | `36.91%` | `32.17%` | `71.71%` | `15.81%` | `27.93%` |
| `test_evaluation_summary.json` | Poprzedni (`N=358`) | `62.29%` | `57.19%` | `41.95%` | `24.14%` | `57.97%` | `83.11%` | `2.56%` |
| Archiwalny benchmark laboratoryjny | Czysty (`N=117`) | `83.76%` | — | `84.63%` | `86.36%` | `78.48%` | `100.0%` | `73.68%` |

**Dodatkowe weryfikacje środowiskowe i obciążeniowe:**

- **Szum wentylatorów PC (`evaluation_with_vs_without_dsp.json`, `33` okna):** aktywacja `RpmHarmonicsAnalyzer` + `DSPAdversarialGuard` redukuje FPR z `30.30%` (`10/33`) do **`0.00%` (`0/33`)**.
- **4 fizyczne dyski 5400 RPM (`RAPORT_TESTOW_RZECZYWISTYCH.md`, `320` okien — Toshiba P300, WD Blue, Seagate Momentus, HGST Travelstar):** mimo ostrych rezonansów stojana 2.5" (`823.6 Hz` w Seagate i `899.0 Hz` w HGST) osiągnięto **`0.00%` FPR na wszystkich `320` oknach** (Crest Factor `3.2–4.3`, maks. surowa pewność fałszywego alarmu `< 38%`).
- **Stress test GPU (`AMD RX 9060 XT`, `vram_stress_test_report.json`):** w `60.01 s` przetworzono `139 264` wycinki audio (`2 320.64` wycinków/s, `p50 = 27.53 ms` na batch `64`) przy `0` błędach `NaN`/`Inf` i praktycznie zerowym dryfie RAM (`+0.0078 MB`).

## Weryfikacja przeuczenia, dobór epok i eksperymenty z ziarnami

- **Mechanizmy przeciwprzeuczeniowe:** brak wycieku danych (`SPLIT_RATIOS = (0.68, 0.14, 0.18)` w `tests/test_project_logic.py`), `AdaptiveAvgPool2d((1,1))` redukujący `Flatten` z `32 768` do `256` cech (`1 206 756` parametrów), progresywny `Dropout2d` (`0.15/0.225/0.30`) + `Dropout(0.30)`, `AdamW` (`weight_decay=1e-4`), `label_smoothing=0.03` oraz `SpecAugment` (`freq=16`, `time=24`) wyłącznie na `train`.
- **Dowód empiryczny z `training_output/training_history.csv` (`best_hdd_cnn_model.pt`, `seed=777`) i dobór epok:** budżet `epochs=30` (CLI `--epochs 35`, obok testów `[25, 30, 40]` w `ml/compare_ensembles.py`) sterowany jest przez `ReduceLROnPlateau(factor=0.5, patience=3)` i `EarlyStopping(patience=8)` na `val_loss`, gdyż minimum `val_loss` wypada w epokach `5–10`:
  - **Epoka 1:** `train_loss=0.9135`, `train_acc=66.37%`, `val_loss=1.0419`, `val_acc=59.69%`, `lr=1e-3`.
  - **Epoka 5 (zapisany checkpoint):** `train_loss=0.5885`, `train_acc=80.03%`, `val_loss=0.8332` (min.), `val_acc=71.43%`.
  - **Epoki 6–13 (`lr=0.0005` od epoki 10):** `train_acc` wzrosło do **`92.73%`** (`train_loss=0.3188`), podczas gdy `val_loss` wahało się w `0.8562–1.1050` (epoka 13: `val_loss=1.0677`, `val_acc=66.84%`). Cofnięcie do epoki 5 zatrzymało przeuczenie — luka generalizacji między `val_acc` (`71.43%`) a nowym zbiorem `test` (`N=516`: `70.74%` FP32 / `71.32%` INT8) wynosi **`< 1 p.p.`**
- **Testy ziaren i Seed Ensembling (`ml/train_ensemble.py`, `seeds = [42, 123, 777]`):** w przebiegu komitetu `FusedEnsemblePyTorch` (`13.89 MB`, Soft Voting) pojedyncze ziarna osiągnęły minimum `val_loss`: `seed=42` — **epoka 7** (`val_loss=0.7953`, `val_acc=60.92%`), `seed=123` — **epoka 6** (`val_loss=0.7704`, `val_acc=75.86%`), `seed=777` — **epoka 10** (`val_loss=0.8618`, `val_acc=63.22%`). Do wdrożenia Android wybrano pojedynczy skalibrowany model `seed=777` z Open-Set OOD (`1.18 MB` INT8 vs `13.89 MB` komitetu; `71.32%` vs `35.66%` Acc na `N=516`).

## Czy system osiąga $\ge 70\%$ recall? (Analiza z rozbiciem na ujęcia)

Odpowiedź zależy od tego, czy oceniamy **binarną detekcję awarii** na zakodowanych wycinkach, **pełny potok z rygorystycznymi strażnikami DSP**, czy **nieagregowaną klasyfikację 4-klasową**:

1. **TAK — w binarnej detekcji awarii $P(\text{fault}) \ge 0.70$ na zakodowanych tensorach `.npy` (`full_dataset_fault_detection_summary.json`, `6 840` tensorów / `3 765` awarii):**
   - **Czułość globalna:** **`80.05%`** (`3 014 / 3 765`; surowy CNN: `80.35%`).
   - **Podział po zbiorach @ `0.70`:** `test` = **`70.89%`** (`N=516`, FPR `9.57%`), `validate` = **`73.28%`** (FPR `12.16%`), `train` = **`80.88%`** (FPR `8.00%`).
   - **Per klasa awarii @ `0.70`:** `beeping` = **`86.71%`** (`842/971`), `scratching` = **`81.58%`** (`1 311/1 607`), `clicking` = **`72.54%`** (`861/1 187`).
   - **Przy standardowym progu binarnym `0.50`:** **`89.03%`** globalnie (**`85.92%`** `test`, `86.26%` `validate`, `89.33%` `train`).
2. **NIE — w dwóch bardziej restrykcyjnych ujęciach (jawny kompromis czułość–precyzja):**
   - **(a) Pełny potok na surowym WAV z aktywną fuzją DSP (`evaluation_with_vs_without_dsp.json`):** binarna czułość na oknach `test` (`N=516`) spada do **`49.30%`** (na wycinkach `train`: `54.40%`), ponieważ strażnicy `RpmHarmonicsAnalyzer` i `DSPAdversarialGuard` tłumią niepewne okna w zamian za redukcję FPR z `9.57%` do **`6.27%`** na `test`, z `30.30%` do **`0.00%`** na szumie PC i utrzymanie **`0.00%` FPR** na `320` oknach fizycznych HDD.
   - **(b) Nieagregowana klasyfikacja 4-klasowa per okno (`test_evaluation_summary.json`, `N=358`):** `macro recall = 47.07%` (`clicking: 72.29%`, `normal: 86.59%`, `beeping: 28.00%`, `scratching: 1.41%`; `accuracy = 62.29%`, `macro F1 = 41.95%`).

## Eksperyment: Symulacja pełnego potoku na całej bazie (`388` plików / `2 458` okien)

Raport `full_pipeline_simulation_results.json` (katalog `training_output/`, skrypt `scripts/simulate_full_pipeline_dataset.py`) odwzorowuje produkcyjny potok aplikacji mobilnej end-to-end na wszystkich **`388` plikach WAV** z `dataset_categorized/` (`184` awarie + `204` zdrowe; `2 458` bezkolizyjnych okien `3.0 s` = `1 291` awarii + `1 167` zdrowych). W trybie sesyjnym symulowana jest logika `MainViewModel.java`: okna `3.0 s` co `1.5 s`, maks. `5` okien (do `9.0 s`), **Early Stopping** (awaria w $\ge 2$ oknach, potwierdzona rotacja RPM przy $\ge 80\%$ pewności lub konsensus 3 zdrowych okien $\ge 70\%$) oraz reguła werdyktu `>= 2` okien awarii (vs surowy `argmax` ze średniej Softmax).

Mechanizm **Early Stopping** zadziałał w **`290 / 388` (`74.74%`)** sesji. Zbiorcze porównanie wariantów **Surowy CNN** vs **Pełny Potok DSP**:

| Poziom ewaluacji / Podzbiór | Acc (Raw $\to$ DSP) | Macro F1 (Raw $\to$ DSP) | Binarny Fault Recall (Raw $\to$ DSP) | `normal` Recall (Raw $\to$ DSP) | FPR na `normal` (Raw $\to$ DSP) |
|:------------------------------|:------------------|:------------------|:-----------------------|:-------------------|:-------------------|
| **Sesyjny — Cała baza (`388` plików)** | `65.21%` $\to$ `65.21%` | `53.10%` $\to$ `43.20%` | **`81.52%`** (`150/184`) $\to$ **`59.78%`** (`110/184`) | `80.39%` $\to$ **`89.71%`** (`183/204`) | `19.61%` (`40/204`) $\to$ **`10.29%`** (`21/204`) |
| **Sesyjny — Split `test` (`74` plików)** | `64.86%` $\to$ **`66.22%`** | — $\to$ `43.75%` | — $\to$ `55.56%` (`20/36`) | — $\to$ **`92.11%`** (`35/38`) | — $\to$ **`7.89%`** (`3/38`) |
| **Okienkowy — Cała baza (`2 458` okien)** | `70.83%` $\to$ `63.71%` | `61.43%` $\to$ `43.52%` | `83.27%` $\to$ `55.62%` | `87.23%` $\to$ **`93.66%`** (`1093/1167`) | `12.77%` $\to$ **`6.34%`** (`74/1167`) |

*(Pozostałe podziały sesyjne z DSP: `validate` `52` pliki — Acc `55.77% -> 57.69%`, Macro F1 `37.14%`; `train` `262` pliki — Acc `67.18% -> 66.41%`, Macro F1 `44.27%`).*

**Kluczowy wniosek diagnostyczny i dalsze kroki:**
Bramkowanie DSP + RPM + SMPC niemal **dwukrotnie obniża odsetek fałszywych alarmów** na zdrowych dyskach i tle PC (`19.61% -> 10.29%` sesyjnie, `12.77% -> 6.34%` okienkowo, `7.89%` na `test`). Jednocześnie eksperyment ujawnia silny kompromis na klasie **`scratching` (`0 / 35` sesji utrzymało etykietę `scratching`)**: `17 / 35` sesji zostało poprawnie wychwyconych jako awaria (przeklasyfikowane do `beeping` — `6` lub `clicking` — `11`), natomiast `18 / 35` słabszych lub cichszych przypadków tarcia spadło do `normal` (na poziomie okien `3 / 333` zachowały klasę `scratching`). Wyznacza to jasny kierunek dalszych prac: odzyskanie czułości dla słabego `scratching` (kalibracja progu energii $>4\text{ kHz}$ i złagodzenie warunku `top_prob >= 0.70` w Gałęzi D oraz wielomodalny trening `--use-smpc`) przy zachowaniu `0.00%` FPR na fizycznych HDD.


# Szybki start i narzędzia operacyjne

```bash
# 1. Środowisko i regeneracja danych (wymaga nagrań w data/raw/)
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python ml/prepare_audio_dataset.py && python ml/hdd_audio_encoder.py

# 2. Trening PyTorch (opcjonalnie --use-smpc / train_ensemble.py) i eksport ONNX z auto-sync Androida
python ml/train_cnn.py --epochs 35 --batch-size 32 --output-dir ./training_output
python ml/export_model.py --weights training_output/best_hdd_cnn_model.pt --output-dir exported_models

# 3. Uruchomienie wszystkich 7 oficjalnych zestawów testowych i symulacji pełnego potoku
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
