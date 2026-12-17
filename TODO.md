# Zadania do wykonania — Acoustic HDD Sentinel

## [Ustalenie 2026-12-17] Skąd wzięły się zawyżone wyniki historyczne

Źródło: historia git oraz sesje AGY (`~/.gemini/antigravity-cli/brain/b155a9ec-…/app_audit_report.md` C1, `brain/161d1486-…/python_pipeline_audit_report.md` K1).

- **2026-11-10, `876d65a` (pierwsza wersja potoku CNN), błąd główny:** klasa `normal` była w całości syntetyczna (`generate_healthy_hdd_sound()`: suma sinusów harmonicznych RPM + filtrowany szum). Model uczył się odróżniać syntezę od prawdziwego nagrania. Stąd `normal` P/R/F1 = 1.000 (27/27) w raporcie 84.63%.
- **2026-11-11, `7192caf`:** pierwszy raz pojawia się Macro F1 = 84.63% (`test`, 117 okien). Podział po pliku, bez deduplikacji treści i bez grupowania po dysku. Po słabym pierwszym wyniku dane i podział przebudowano po obejrzeniu `test` („ślepe random.shuffle umieściło w zbiorze testowym pliki wieloobjawowe…”, `fineTuning.md`). Raportowano najlepszy z 3 seedów (777). Liczba trafiła do `AGENTS.md` i README.
- **Do 2026-12-07 niewykryte:** `test_project_logic.py` porównywał tylko prefiksy nazw plików, więc „Zero Data Leakage” przechodziło.
- **2026-12-07, audyt C1:** 19 grup duplikatów MD5 (9 ze sprzecznymi etykietami), 21.5% okien `validate` i 14.9% okien `test` identycznych bajt w bajt z `train` (zbiór 6 840 tensorów, na którym README podawało Accuracy 70.74% i czułość 80.05%).
- **2026-12-15, `6118489`:** deduplikacja MD5. Audyt K1: zostały pary MP3/WAV tego samego nagrania (corr = 1.000) w różnych splitach. Potem korelacja obwiedni i podział po fizycznym dysku.
- **Realny poziom:** CV po dyskach (2026-12-17, `2da393b`): FPR ~7%, czułość ~31%.

### Zadania
- [x] README: sekcja wyników przepisana na CV po dyskach i v5, stare liczby wycofane z wyjaśnieniem (2026-12-17).
- [ ] `docx/diagrams/fig6_evaluation_metrics.png` i `docx/TECHNICAL_DOCUMENTATION.md` (+ PDF): nadal pokazują stare, zawyżone liczby. Wygenerować z `cv_runs/cv_report.json`. Odnośnik do fig6 usunięto z README.
- [ ] `AGENTS.md` §5: zastąpić nieaktualne liczby v4 wynikami CV po dyskach.
- [ ] `fineTuning.md`: dopisać na górze, że 84.63% jest nieważne (syntetyczny `normal`, wyciek, strojenie na `test`).
- [ ] Rozważyć usunięcie `synth_*` z klasy `normal` także w `train` (dziś 17% masy klasy przez `--normal-composition`), bo to sygnał „syntetyk = zdrowy”, którego nie ma w terenie. Decyzja użytkownika; sprawdzić w CV, nie na `test`.

---

## [P0] Trening, kalibracja i weryfikacja modelu `smpc_v6` na oczyszczonym datasecie

### Kontekst
Po audycie i czyszczeniu nagrań (`ml/prepare_audio_dataset.py` + `ml/hdd_audio_encoder.py`):
- usunięto **11** nagrań nie-HDD / foley / syntetyków / mikrofonów kontaktowych / duplikatów (w tym przeciek `train <-> test`: `freesound_272347` <-> `hitachi_laptop_60gb_nospin_buzzing`),
- poprawiono klasyfikację **4** plików (`wd_5000gb_slowclicking_spindown` -> `clicking`; `freesound_71929`, `freesound_637063`, `freesound_825619` -> `normal`),
- odizolowano pliki `github_hdds_*` (oryginalne nagrania `HDDSynth`, liczone jako `real`) wyłącznie do `train`.

Nowy `dataset_encoded/` liczy **4 300 tensorów `.npy`** (`train = 3 908` / 248 plików, `validate = 167` / 25 plików, `test = 225` / 40 plików: 142 awarie, 83 sprawne). Obecny model produkcyjny `smpc_v5_calibrated` był trenowany przed czyszczeniem (inne przetasowanie grup), więc na nowym `dataset_encoded/test` osiąga `Recall = 61.27%`, `Precision = 89.69%`, ale `FPR = 12.05%` (`> 10.0%`). Konieczne jest czyste przetrenowanie `smpc_v6` od zera.

---

### Blokery z audytu 2026-12-16 (przed treningiem `smpc_v6`)
- [x] Przywrócono `reduction="sum"` w karach SMPC (`compute_orthogonality_loss`, `compute_inter_class_separation_loss`). Swarm z 12:24 zmienił je na `mean`, co osłabiało separację 54x i ortogonalność 12x względem przepisu v5.
- [x] `ml/calibrate_and_evaluate.py` nie zeruje już `normal_logit_bias`. `model_card.json` zapisuje bias.
- [x] **Skład klasy `normal` (decyzja 2026-12-16):** `oe_*` zostają w `normal` jako domieszka. Sampler: prawdziwe dyski 65%, `oe_*` 18%, `synth_*` 17% masy klasy (`--normal-composition`). `synth_*`, `oe_*` i `github_hdds_*` tylko w train. Limit 10% podgrupy `real` na jeden fizyczny dysk (`--normal-drive-cap`).
- [x] **Bramka ciszy przed wzmocnieniem (decyzja 2026-12-16):** `prepare_audio_dataset.py` nie podbija już cichych plików. Wspólna stała `RMS_SILENCE_THRESHOLD = 0.002` (Python) = `DspConstants.RMS_SILENCE_THRESHOLD` (Java, już działała na `rawRms` przed pre-gainem). Skutek: `wd_laptop_clicking` (0/6 okien) i `WD5000AAKS` (1/12) praktycznie wypadają z treningu.
- [x] **ADR-001:** wykreślono trimming `top_db = 30` (nie wdrażamy).
- [x] **Skrypty bez asercji** przeniesione z `tests/` do `scripts/` (raporty): `evaluate_app_pipeline_on_dataset`, `full_dataset_fault_detection_rate`, `simulate_full_pipeline_dataset`, `stress_test`, `stress_test_vram`.
- [x] **Zatwierdzenie mapy „nagranie → dysk”:** `data/recording_drive_map.csv` zatwierdzona (wszystkie wiersze `niepewny` mają adnotację „zatwierdzone 2026-12-16”).
- [x] Ponowna regeneracja `dataset_categorized/` + `dataset_encoded/` po poprawkach M4/M6/H2 (2026-12-16, druga): lista plików kategorii bez zmian (313), nowy split (RNG per klasa): train 3788 / validate 170 / test 290 tensorów, `dataset_encoded/split_manifest.json`. **Liczby v6 poniżej (FPR 25.8%) dotyczą poprzedniego splitu i nie są porównywalne.**
- [x] Regeneracja zbioru z zatwierdzoną mapą dysków (2026-12-16): train 3938 / validate 133 / test 247 tensorów, 0 przecieków dysków.
- [x] Trening `smpc_v6` (`training_output/smpc_v6/`, przepis v5, bias 2.30): **nie spełnia kryteriów**. Test (9 zdrowych / 28 uszkodzonych dysków, `scripts/evaluate_acceptance.py`): FPR 25.8% (95% CI 10–45%), czułość 66.7% (51–82%). Validate (133 okna, 3 dyski beeping) jest za mały do wyboru checkpointu i biasu. Nie eksportować.
- [x] **Walidacja krzyżowa po fizycznych dyskach** (decyzja 2026-12-16; zakończona 2026-12-17 ~05:40, 0 błędów; wyniki niżej)
  - `scripts/cross_validate.py prepare` → 5 foldów (StratifiedGroupKFold po `drive_id`, warstwa = klasa), 179 dysków real, każdy oceniany dokładnie raz, 0 przecieków. `synth_*`, `oe_*`, `github_hdds_*` zawsze w train. Cache `cv_cache/` (tryb train i eval), foldy `cv_runs/folds/fold_k/` (dowiązania + własny `split_manifest.json`).
  - **Zmiana projektu (H1):** wewnętrzny validate foldu ma tylko ~5 zdrowych i ~3 piszczące dyski, więc służy WYŁĄCZNIE do early stopping. Bias `normal` NIE jest kalibrowany w foldzie (`--target-val-fpr 0`); progi OOD = hiperparametr `--ood-threshold-min 0.30` (w v6 i tak wszystkie leżały na podłodze).
  - `scripts/cross_validate.py train --variant A|B|C` zapisuje logity BEZ biasu dla okien sesji (9 s / 5 okien, krok 1.5 s) wszystkich nagrań testowych foldu (`session_logits.csv`).
  - `scripts/cv_analyze.py [--with-dsp]`: bias dobierany **cross-fit** (dla foldu k na logitach pozostałych 4 foldów, ≥15 zdrowych dysków w puli), na poziomie sesji, równa waga dysków, cel FPR ≤ 5%; metryki z bootstrapem po dyskach; ablacja CNN-only vs strażnik DSP (`DSPAdversarialGuard` dla każdego okna, jak `MainViewModel.java`; przybliżenie, zob. H3).
  - Warianty (limit, żeby nie przeuczyć się do CV): **A** przepis v5 seed 777; **B** komitet 777+42+123 (seed 777 z A); **C** `--normal-composition real=0.80,oe=0.10,synth=0.10`.
  - **Stan 2026-12-16 ~20:50:** gotowe A foldy 0–2 (powt. 0); przerwane na prośbę użytkownika (GPU/CPU potrzebne do innych zadań). Wznowienie: `scripts/run_cv_overnight.sh` (~9.5 h: A, C → podsumowanie pośrednie `cv_runs/SUMMARY_interim.md` → B → powtórzenia 1 i 2 z innym losem foldów dla A i C → analiza końcowa z DSP: `cv_runs/SUMMARY.md`, `cv_runs/cv_report.json`; log `cv_runs/overnight.log`).
  - Wynik CV decyduje o wariancie; potem trening produkcyjny na wszystkich danych, eksport, synchronizacja z Androidem. README i `model_card` aktualizować dopiero po tym.
  - **Wynik (2026-12-17, `cv_runs/SUMMARY.md`, `cv_runs/cv_report.json`): ŻADEN wariant nie spełnia kryteriów. Brak synchronizacji z Androidem; aplikacja zostaje na v5.** v5 nie był oceniony tym protokołem (trenowany na starym splicie), więc to decyzja „v7 się nie nadaje”, a nie dowód, że v5 jest lepszy.
    - Łącznie (średnia ocena dysku z powtórzeń; 44 zdrowe / 135 uszkodzonych dysków): A cnn FPR 7.1% (CI 3.3–11.6), czułość 31.1% (26.4–35.7); A cnn+dsp 6.5% / 31.7%; C cnn 5.9% / 23.5%; C cnn+dsp 5.6% / 22.2%; B (1 powt.) cnn 5.1% / 33.5%, cnn+dsp 5.0% / 38.8% (CI 31.6–46.2). Cel czułości 85% jest daleko poza CI.
    - **C odpada:** czułość istotnie niższa niż A (Δ −7.6 pp, CI −12.8…−2.3; z DSP −9.5 pp).
    - **B vs A, uczciwie tylko powt. 0** (B ma 1 powtórzenie i dzieli seed 777 z A; zestawienie w SUMMARY.md porównuje B z A uśrednionym po 3 powt.): cnn ΔFPR −4.2 pp (CI −10.6…+0.2), Δczułość +7.0 pp (CI +0.8…+13.6); cnn+dsp ΔFPR −2.3 pp, Δczułość +5.7 pp (CI −0.3…+11.7). Komitet obiecujący, niepotwierdzony.
    - **Strażnik DSP:** dla A po 3 powt. brak mierzalnego efektu (ΔFPR −0.6 pp, CI −2.6…+1.0; Δczułość +0.6 pp, CI −2.1…+3.2); dla B (1 powt.) +5.4 pp czułości (CI +1.1…+9.7). Liczby DSP zdezaktualizują się po poprawkach M7/M8/M10/L1–L3.
    - **Ablacja DSP po poprawkach M7/M8/M10/L1–L3** (`cv_runs/SUMMARY_dsp_v2.md`): A cnn+dsp FPR 6.4%, czułość 33.7%; DSP − CNN-only dla A: ΔFPR −0.7 pp (CI −2.9…+1.3), Δczułość +2.5 pp (CI −0.5…+5.5); dla B +4.8 pp (CI +0.4…+9.1); dla C bez efektu. Poprawki nie pogorszyły wyniku. Strażnik nadal nie ma istotnego wpływu na FPR.
    - **Bias niestabilny:** bias całej puli OOF dla A: 2.2 / 3.8 / 3.45 w kolejnych powtórzeniach, per fold 0.3–4.0; C 3.6–5.35. Pojedynczy bias produkcyjny byłby arbitralny na poziomie ±1 logitu. To problem większy niż wybór wariantu.
    - **Wniosek:** wąskim gardłem jest czułość (~30%) przy FPR ≈ 5%, a nie wybór wariantu. Kolejne kroki to dane i sygnał (więcej nagrań klas awarii z różnych dysków, holdout z telefonu), a nie strojenie przepisu na tej samej CV (ryzyko przeuczenia się do CV).
  - Trening produkcyjny `smpc_v7` wstrzymany: nie da się go wdrożyć, a `export_model.py` nie obsługuje komitetu (klasy sprawdzane z jednego checkpointu).
- [ ] **Ablacja na v6:** CNN-only vs pełna fuzja `hybrid_acoustic_sentinel.py`. Fuzję przenosimy do Javy tylko przy realnym zysku FPR/czułości; inaczej Python upraszczamy do progu z aplikacji.
- [ ] **Niezależny holdout** nagrany docelowym telefonem (liczba dysków: do ustalenia z użytkownikiem). Nieużywany przy żadnej decyzji.
- [ ] **Kalibracja progu RMS** (`0.0015–0.002`) na nagraniach z telefonu.
- [ ] **Android na telefonie:** potwierdzić 5 okien na sesję. Osobny wątek inferencji tylko jeśli `AudioRecord` nadal gubi próbki. Zero GC Churn i decymator po v6.

**Kryteria akceptacji v6 (decyzja 2026-12-16):** poziom nagrania (5 okien), bootstrap 95% CI po fizycznych dyskach/nagraniach. Minima robocze: **FPR ≤ 5%** i **czułość wykrycia awarii ≥ 85%**.

### Lista kontrolna wykonania

1. **Warunki wstępne (VRAM & kopia zapasowa):**
   - [ ] Sprawdzić `ollama ps` (musi być puste przed treningiem PyTorch na RX 9060 XT 16 GB VRAM).
   - [ ] Zabezpieczyć bieżące artefakty `smpc_v5_calibrated` w katalogu zapasowym przed nadpisaniem `training_output/` i `exported_models/`.
   - [ ] Zweryfikować spójność oczyszczonego datasetu:
     ```bash
     .venv_rocm/bin/python tests/test_project_logic.py
     ```

2. **Trening produkcyjny (po decyzji z walidacji krzyżowej) — NIGDY do `training_output/` (nadpisałby v5):**
   - [ ] `train_cnn.py` odmawia nadpisania istniejącego modelu bez `--overwrite`. Przepis jak w `scripts/cross_validate.py` (`RECIPE`) + wybrany wariant, `--output-dir training_output/smpc_v7`, bias z CV (zob. wyżej).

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
     .venv_rocm/bin/python scripts/evaluate_app_pipeline_on_dataset.py
     .venv_rocm/bin/python scripts/full_dataset_fault_detection_rate.py
     cd android && ./gradlew test --rerun-tasks && cd ..
     ```
   - [ ] Zaktualizować [training_output/LAST_RUN_SUMMARY.md](training_output/LAST_RUN_SUMMARY.md) o metryki `smpc_v6`.

---

## [P0] Poprawki z audytu `ml/` (2026-12-16)
Pełny opis (root cause, scenariusz, diff, testy): [docx/audit-ml-2026-12-16.md](docx/audit-ml-2026-12-16.md). Poprawki DSP zmieniać **jednocześnie w Pythonie i Javie**. Test parytetu sprawdza tylko nominalne f0, więc trzeba dopisać przypadki brzegowe.

### Przed walidacją krzyżową / treningiem (blokery)
- [x] **H1 – kalibracja na tym samym validate** (2026-12-16):
  - `val_*_post_ood` → `val_*_insample` (checkpoint i `test_evaluation_summary.json`);
  - bramka `--min-bias-recordings` (domyślnie 15 nagrań `normal`) w `calibrate_normal_logit_bias`;
  - `--save-test-logits` zapisuje logity okien bez biasu; w CV bias dobierany cross-fit (`scripts/cv_analyze.py`), raport z bootstrap CI po dyskach;
  - test: `tests/test_training_provenance.py` (2/2).
- [x] **H2 – etykiety po podciągu nazwy** (2026-12-16): odsłuch użytkownika — `toshiba_degrading_bearings-1` = scratching, `Head Crash HDD` = clicking (jawnie w `specific_overrides`). `classify_by_filename()`: „ring” tylko jako osobny token (pozostałe słowa jako podciąg, bo nazwy bywają sklejone: `acs_badhead`). Porównanie starej i nowej reguły na 358 plikach `data/raw`: różnice tylko dla plików z jawnym nadpisaniem. Test w `tests/test_sampler_and_drive_split.py`.
- [x] **M2 – zabezpieczenie v5 i proweniencja** (2026-12-16): odmowa nadpisania bez `--overwrite` (przed epoką 1), zapis `best_hdd_cnn_model.tmp.pt` → `os.replace` po kalibracji, `checkpoint["hparams"] = vars(args)` i `split_manifest_sha256`. Test: `tests/test_training_provenance.py`.
- [x] **M1 – `calibrate_and_evaluate.py`** (2026-12-16): `--ood-threshold-min` domyślnie z checkpointu; zapis do `<stem>.recalibrated.pt` (nadpisanie tylko z `--in-place`); `test_evaluation_summary.json` scalany (klucz `recalibration`); bramka `--min-bias-recordings 15`. Test: `tests/test_export_and_calibration_safety.py` (12/12).
- [ ] **M4 – mapa dysków:** kod gotowy (2026-12-16): `load_drive_map` rzuca przy braku pliku/kolumn `plik`, `drive_id`; RNG per klasa (`random.Random(f"{seed}:{cls}")`); testy z `drive_map={}`. **Zostaje: commit `data/recording_drive_map.csv`.**
- [x] **M5 – manifest splitu** (2026-12-16): enkoder zapisuje `split_manifest.json` (plik, klasa, split, group_key, n_tensors, sha256 mapy, seed), `train_cnn` i `model_card.json` zapisują jego hash. `evaluate_acceptance`, `full_dataset_*`, `evaluate_app_pipeline_*`, `simulate_*` czytają manifest i odmawiają przy niezgodnym/brakującym hashu (v5/v6 nie mają hasha → tylko z `--allow-legacy-split` i ostrzeżeniem).
- [x] **M6 – ukryty duplikat** (2026-12-16): `max_shifted_correlation()` (przebieg 8 kHz, pasmo 150–3500 Hz, krótszy plik przesuwany wzdłuż dłuższego, bez bramki długości) + `scripts/check_near_duplicates.py` (dataset + OE + holdouty ambient/4-min study; ~1 min). Wynik: 2 pary > 0.5 (99.9 percentyl par: 0.25): `wd_loud_clicking` ↔ `WD_bad_heads_click_of_death` (0.94) i `acs_seagate_seized_spindle_motor_m4a` ↔ `seagate_barracuda_seized_stiction` (0.67, okna z tonem 0.80–0.89 przy stałym przesunięciu) — obie pary mają teraz wspólny `drive_id`; 0 błędów. Test w `tests/test_sampler_and_drive_split.py`.
- [x] **M3 – `rmtree` przed walidacją** (2026-12-16): `assert_safe_output_dir()` (/, $HOME, korzeń projektu, `data/`, `data/raw`, wyjście = wejście lub zagnieżdżone, puste wejście) w enkoderze i `prepare_audio_dataset.py`; enkoder liczy split przed kasowaniem. Testy w `tests/test_sampler_and_drive_split.py`.

### Przed eksportem / synchronizacją z Androidem
- [x] **M9 / L19 / L20 – `export_model.py`** (2026-12-16): eksport do katalogu staging, weryfikacja, potem `os.replace`; pusty/brakujący `eval_dir` → wyjątek; parytet PyTorch/FP32/TorchScript < 1e-4 na 32 próbkach validate; zgodność argmax INT8 ≥ 95% (było 90%), maks./P99 różnicy prawdopodobieństw INT8 raportowane; `--sync-android` przerywa przy brakującym pliku; klasy z `checkpoint["classes"]` porównywane z `classes.json`; IR ≤ 9 i czyszczenie opsetów dla FP32 i INT8. Próbny eksport v5 na CPU: FP32 diff 4.8e-7, INT8 98.24%. Test: `tests/test_export_and_calibration_safety.py`.

### DSP / fałszywe alarmy (Python + Java razem)
- [x] **(2026-12-17) M7 – stall beep:** moc tonu (pik ±2 biny minus tło) ≥ 1% mocy pasma 50–10 kHz w Pythonie i Javie; ton −27 dB: 0/20. Koszt: wykrycia stall beep w klasie beeping 142 → 74/215 okien (detektor i tak nie odróżniał beeping od normal). Było: łapie ton −27 dB względem szumu (39/40 prób), a wykryty ton wyłącza weta beeping dla wentylatora i ruchu miejskiego (`DspPhysicalGuard.java:401-405`). Dodać bezwzględny wymóg mocy tonu lub SNR ≥ 6 dB.
- [x] **(2026-12-17) M8 – crest factor:** próg = 1.167·√(2 ln N) ≈ 5.5; reguła klikania: transjent ∧ (crest ≥ 5.5 ∨ kurtoza ≥ 3.5); kolorowy szum Gaussa 0/120 (było 34/120). Koszt: weta clicking na klasie clicking 56 → 66/431; holdout 4-min (zdrowe) 100 → 282/320. Otwarte: licznik transjentów MAD reaguje na niskoczęstotliwościowy szum Gaussa (~60% okien), co blokuje weto wentylatora. Było: progi 4.2/4.5 leżą w rozkładzie szumu Gaussa (mediana 4.42 dla 66 150 próbek). Przejść na crest względem √(2 ln N) albo na kurtozę z transjentami. Test: szum Gaussa przy p_click = 0.8 ma być wetowany.
- [x] **(2026-12-17) M10 – enterprise windage:** Java sprawdza stacjonarność f0 jak Python. Było: w Javie (`DspPhysicalGuard.java:732-808`) brak sprawdzenia stacjonarności f0, które Python ma (`dsp_adversarial_guard.py:417`).
- [x] **(2026-12-17) L1–L3 – granice binów:** Java = Python (ceil dolna / floor górna). Dla stall beep przeszukiwanie floor(1050/bw)..ceil(3500/bw) i filtr częstotliwości po interpolacji (ton 1051 Hz ma maksimum w binie 1049.7 Hz). Testy: Python 14+14, Java 133/133, parytet 41 PASS (z nową sekcją porównania strażników). Liczby testów w AGENTS.md/README nieaktualne. Było:
  - okna f0 (`RpmHarmonicsAnalyzer.java:253-254`: ±1 bin względem Pythona);
  - tło lokalne (`:381-385`);
  - pasma w `_compute_spectral_bands` (Java `Math.round`);
  - `bin_min = ceil(1050/bw)` dla stall beep.

  Testy brzegowe: f0 = 85.6 i 94.4 Hz; ton 1049 i 1051 Hz.

### Python ≠ aplikacja
- [x] **(2026-12-17) H3:** `ml/app_parity.py` → `diagnose_chunk_app_parity()` (lustro `MainViewModel.java`: model na każdym oknie, potem bramka ciszy na surowym RMS i strażnik zawsze; gain/boost jak `AudioRecorder.prepareAudioChunk`; asset INT8). `test_computer_sound_rejection.py`: 13 OK + 2 expectedFailure (prawdziwe znaleziska):
  - zatarte wrzeciono (seized spindle): aplikacja daje „normal” (P(fault) 0.26; głosowanie sesji też „nie awaria”); stary test przechodził tylko dzięki wymuszeniu beeping w gałęzi C fuzji Pythona;
  - syntetyczny 7200 RPM + scratching 0.90: weto coil-whine (sygnał czysto harmoniczny) daje „normal”. Do sprawdzenia, czy realne nagrania drapiących dysków 7200 RPM też je wyzwalają.
  - Wentylator, GPU i Toshiba przechodzą, bo model INT8 daje ~99% normal; strażnik nie zadziałał.
  - `protect_and_sanitize_predictions(pre_boost_waveform=...)`: clipping na próbkach sprzed boosta, jak w Javie.
- [x] **(2026-12-17, poza ablacją w `cv_analyze.py`, która ma logity bez gain/boost) Raporty → prawdziwe liczby aplikacji:** `scripts/evaluate_app_pipeline_on_dataset.py`, `simulate_full_pipeline_dataset.py` i ablacja DSP w `scripts/cv_analyze.py` przybliżają aplikację (bez gain/boost, cisza na RMS po przetworzeniu, clipping na sygnale po boostcie). Przepiąć na `diagnose_chunk_app_parity`.
- Pierwotny opis H3: `HybridAcousticSentinel` jest używany tylko w testach, a jego logika (gałęzie A–D, strażnik tylko bez rotacji) różni się od `MainViewModel.java` (strażnik zawsze, P(fault) ≥ 0.70).
  - Dodać `diagnose_chunk_app_parity()` jako lustro aplikacji i przepiąć na nią asercje `test_computer_sound_rejection.py`.
  - Poprawić AGENTS.md, który cytuje 8/8 jako dowód odporności produktu.
  - Wiąże się z ablacją „CNN-only vs fuzja” wyżej.

### Niski priorytet (ścieżki latentne)
- **Stan 2026-12-17:** zrobione wszystkie pozycje poniżej poza L14 (zmieniłoby split: 9 plików przeszłoby między validate/train/test; do decyzji przy następnej regeneracji). Wyjście bez zmian bit w bit (tensory, logity 5 checkpointów, split, wagi samplera). Testy: `tests/test_low_priority_ml.py` (19), `tests/test_low_priority_scripts.py` (15).
  - **Do decyzji (L5):** przy wczytaniu checkpointu z inną głowicą (liniowa/SMPC) model przełącza się na typ z checkpointu zamiast rzucać wyjątek przy `strict=True` (stare `ensemble_model_*.pt` wczytują się bez zmian).
  - L16: jeden klucz grupy się zmienił (`acs_seagate_500gb_7200_10_m4a` → `acs_seagate_500gb_7200`); split bez zmian, bo nadpisuje go mapa dysków.
  - `train_ensemble.py` trenuje członków przez `train_cnn.run_training`, domyślnie do `training_output/ensemble`; ranking na validate. Raporty aplikacji używają `diagnose_chunk_app_parity`. Na obecnych danych liczby się nie zmieniły (okna z RMS < 0.002 i tak są odrzucane wcześniej).
  - Usunięto `check_and_boost_audio` razem z jego testami.
- [ ] **`model_cnn.py`:**
  - `_load_from_state_dict` obchodzi `strict=True` i tworzy `zeros_like` na urządzeniu checkpointu (L5);
  - walidacja H/W = (128, 259) (L10);
  - ostrzeżenie, gdy `normal_logit_bias` jest kalibrowany przy wyłączonym `use_open_set` (L6).
- [ ] **`train_cnn` / `dataset_pytorch`:**
  - `drop_last`, gdy `len % batch_size == 1` (L11);
  - `try/finally` od `train_ds.augment = False` (L13);
  - `worker_init_fn` oparty na `torch.initial_seed()`;
  - `normal_weight_cap` tylko dla klasy normal;
  - walidacja kształtu i NaN w `HddNpyDataset`;
  - błąd, gdy val/test ma klasę spoza train (L15).
- [ ] **`hdd_audio_encoder.py`:**
  - kwoty grup przez `round` lub największą resztę; klasa z mniej niż 3 grupami → train z ostrzeżeniem (L14);
  - `sr != TARGET_SR` → `ValueError`;
  - `normalize_tensor_zscore`: `moveaxis` i `nan_to_num` jak w Javie;
  - wykrywanie kolizji nazw `{stem}_chunkNNN`;
  - regexy kluczy grup (L16).
- [ ] **`prepare_audio_dataset.py`:**
  - licznik błędów i `sys.exit(1)` zamiast cichych `except` (L17); błąd parsowania `speech_vad_results.json` ma być fatalny;
  - walidacja `category_hint`;
  - blokada odrzuconych ID Freesound we wszystkich katalogach;
  - usunąć `check_and_boost_audio` (martwy kod, łamie zasadę „gate before gain”).
- [ ] **Ensemble:**
  - `train_ensemble` i `compare_ensembles` ujednolicić z `train_cnn`;
  - ranking na validate, nie na test;
  - sprawdzanie, czy `fused_ensemble_model.pt` pasuje do członków;
  - `seeds=[]` → `ValueError`;
  - przekazywać `use_smpc`.
- [ ] **`dsp_adversarial_guard.py`:**
  - `np.asarray` zamiast `np.array(copy=False)`;
  - opcjonalny parametr `classes=`;
  - `nan_to_num` na wejściu `probs`.
- [ ] **Dokumentacja:**
  - liczby tensorów w AGENTS.md/TODO (faktycznie 4 318: 3 938 / 133 / 247);
  - `github_hdds_*` to oryginalne nagrania HDDSynth, nie syntetyki. Poprawić opis w enkoderze i w kontekście wyżej; sampler i test liczą je poprawnie jako `real`.

---

## [P1 / Backlog] Dalsze usprawnienia po wdrożeniu `smpc_v6`
- [ ] **Selektywna kuracja `data/raw/harvested_freesound/` (32 pliki):** przegląd ręczny i włączenie wartościowych nagrań realnych dysków (np. `7200_RPM_20TB_server_disk_under_heavy_load`, `4-Disk_Storage_Server_Running`, `NAS_drive_running`, `Harddrive_2tb_failure`, `Old_crashed_hard_drive`) z jednoczesnym odfiltrowaniem SFX (`typewriter_sfx`, `CD_Sounds_2`, `long_chain_falling_on_hard_drive_and_fork`).
- [ ] **Determinizm testu Android `RpmHarmonicsAnalyzerTest.java`:** zastąpić niezasiane `Math.random()` w `test5400RpmDetection` / `test7200RpmDetection` deterministycznym `new java.util.Random(42)` w celu eliminacji sporadycznego flake'a w `testReleaseUnitTest`.
- [ ] **Odświeżenie komitetu 3 modeli (`ml/train_ensemble.py`):** przetrenować `ensemble_model_{1..3}` na oczyszczonym datasecie (obecne checkpointy zespołu pochodzą sprzed zmian SMPC/czyszczenia).
- [ ] **Porządek w Git:** po pozytywnej weryfikacji `smpc_v6` usunąć zbędne tymczasowe artefakty (jeśli występują, np. `docx.zip`) i utworzyć czysty commit zmian kodu oraz modeli produkcyjnych.
