# Zadania do wykonania — Acoustic HDD Sentinel

## [P0] Audyt 2026-12-29 (raport: `~/AcousticHddSentinel_audit_2026-12-29/report.md`)

Wdrożone: łatka audytu (H1, H2, M1–M10, M12–M16 i większość Low) oraz to, czego w niej brakowało: reguła ciszy i H2 w skryptach Pythona, M11 (`data/phone_drive_aliases.csv`), M17, M18, Gradle wrapper 8.4 z sumą, karta modelu w APK bez ścieżek domowych, przypięty silero-vad v6.2.3. Regresje: `tests/test_audit_2026_12_29.py`, `AuditSessionRulesTest.java`.

- [ ] Sprawdzić na telefonie (tylko kompilacja i testy jednostkowe): dialogi przy jasnym motywie, ostrzeżenia na karcie wyniku, błąd mikrofonu w trakcie skanu, estymator luk, stop z oknami w kolejce, czas skanu przy cichym dysku (9 s zamiast 6 s).
- [ ] `tests/verify_binary_verdict_and_real_drives.py --encoded-dir ~/demo_work/dataset_v7c`: model C NIE przechodzi bramki, FPR okien na test 41/113 (36.3% > 10%); 38 z 41 alarmów to jeden dysk (`freesound_session_114172`). Nie luzować progu; sprawdzić etykietę i brzmienie tego nagrania. *(2026-12-29: źródło sprawdzone, etykieta NIEZMIENIONA (decyzja użytkownika). Autor na Freesound opisuje pliki 114172–114174 jako zbliżenie na „working/struggling hard drive” podczas defragmentacji, mikrofon w „already noisy drive”; nie mówi, czy dysk był sprawny. W repo te same pliki (MD5) mają dwa opisy: `freesound_hdd/metadata.json` (ericstrausser, zgodny ze stroną) i `harvested_archive/metadata.json` (błędny autor Benboncan, `category_hint: clicking`). Model C daje tam `clicking` w 38/60 oknach. Bramka liczy okna: bez tego dysku FPR = 3/53 = 5.7% i część FPR by przeszła, więc o wyniku decyduje ta jedna etykieta. Rozstrzygać na podstawie wiedzy o dysku, nie wyniku bramki. (Średnia po 8 dyskach: 16.8%, bez niego 10.2%.))*
- [x] Ablacja DSP (`cv_analyze.py --with-dsp`) z nową regułą sesji: nieprzeliczona, liczby CNN+DSP w AGENTS.md są ze starej reguły. *(2026-12-29: przeliczona, `cv_runs/guard_loo_2026-12-29/full.md`; CNN+DSP: A 7.3/35.3, B 4.7/40.2, C 6.4/28.0 (FPR/czułość). DSP − CNN: (bias dobierany osobno dla każdego trybu, cross-fit) czułość A +3.3 pp (CI +0.7…+5.9), B +5.0 (+0.4…+9.7, 1 powt.), C +2.0 (−0.1…+4.2); FPR bez istotnej zmiany. Zysk bierze się z niższego biasu dobranego przy strażniku; przy stałym biasie, jak w aplikacji (−1.4), weta mogą czułość tylko obniżyć. Kryteria nadal niespełnione.)*
- [x] Przed regeneracją datasetu: wiersz w `recording_drive_map.csv` dla nagrania winchester 2003-fluid (deduplikacja już go nie odrzuca, `split_files` zgłosi brak); `build_drive_map.py` nie zna zatwierdzonych scaleń (wd_loud_clicking, acs_seagate_seized_spindle_motor, freesound_199676/251549). Pamięć tensorów CV przeliczy się raz od zera. *(2026-12-29: wiersz dodany z `drive_id=github_winchester_boot-xp-2003` (ostrożnie: ten sam rok i źródło), pewność `niepewny`, DO ZATWIERDZENIA; `build_drive_map.py` zna scalenia, test porównuje szkic z zatwierdzoną mapą. Pamięć tensorów CV nadal przeliczy się raz.)*
- [ ] Decyzja: karta wyniku każe natychmiast robić kopię (`strings.xml:65`), FAQ natychmiast odciąć zasilanie (`dialog_faq.xml:223`). Potrzebna jedna instrukcja.
- [x] Sesja z 1 oknem awarii i 4 czystymi nadal pokazuje „brak sygnatur uszkodzeń”. *(2026-12-29: werdykt bez zmian, ale karta i historia piszą „Niepotwierdzone oznaki awarii” zamiast „Profil akustyczny prawidłowy”, a karta dodaje „w 1 z 5 okien wykryto oznaki awarii… zalecany ponowny pomiar”. Nagłówek nadal „DYSK SPRAWNY”. Wygląd na telefonie niesprawdzony.)*
- [x] Bias kalibrowany na FPR po oknach, a bramka liczy nagrania zamiast dysków (`dataset_pytorch.py:939-949`). *(2026-12-29: FPR to średnia z dysków, minimum (`--min-bias-recordings`, nazwa bez zmian) liczy dyski z `split_manifest.json`, tak samo w teście przed epoką 1. Obecny validate: 6 zdrowych dysków < 15, więc bramka nadal blokuje kalibrację.)*
- [x] Oba analizatory RPM: pomijać podokna z cyfrową ciszą (3 prawdziwe okna dają inną rotację w Javie i Pythonie). *(2026-12-29: podokno z cyfrową ciszą = brak potwierdzenia obrotów. Samo pomijanie dawało fałszywe 15000 i 5400 RPM w sąsiednich oknach nagrania pisku `freesound_443025`. Java = Python na wszystkich 2485 oknach CV; zmienia się 1 okno.)*
- [x] `android/gradle.properties`: `org.gradle.java.home` na stałe; przenieść do `~/.gradle/gradle.properties`. *(2026-12-29: przeniesione do `~/.gradle/gradle.properties` (dotyczy teraz wszystkich projektów Gradle na tym komputerze); test parytetu czyta oba miejsca.)*
- [x] Komenda eksportu v5 (AGENTS.md 4.G) nie przechodzi bramki INT8, a z `--sync-android` podmieniłaby model C. *(2026-12-29: ostrzeżenie jest w AGENTS.md 4.G; `--sync-android` nie jest domyślne.)*
- [ ] Reszta Low i pozycje niezweryfikowane: sekcje „Sprawdzone przeze mnie”, „Zgłoszone, niezweryfikowane” i „UNCERTAIN” raportu. *(2026-12-29: zrobione: `setAdapter(null)` w `onDestroy`, stop po komplecie okien nie jest już „skrócony”, fałszywe twierdzenie o MD5 w rejestrze poprawione w README i AGENTS.md. Pozostałe otwarte.)*
- [ ] **Tło jako „DYSK SPRAWNY”** (pomiar 2026-12-29, model C, głośność normalna): 251 z 289 sesji hałasu otoczenia bez żadnego dysku dostaje werdykt „sprawny”, tylko 24 „brak pewnego wyniku”, 14 „uszkodzony”. Klasa `normal` zawiera szum tła, więc „sprawny” znaczy tu „nie słychać awarii”. Do decyzji: „sprawny” tylko przy wykrytych obrotach albo osobna klasa tła.

## [P0] Audyt całości 2026-12-21: testy, potok aplikacji, logika, DSP, trening

Stan: `audit/v6-prep` @ 66b15ba. Testy Python zielone poza `test_computer_sound_rejection` (exit 1: „unexpected success” seized spindle po zmianie modelu na C). `./gradlew test` 133/133, `verify_dsp_parity_python_java.py` OK. Testy mutacyjne (commit 66b15ba): Android 9/43 zabitych, Python model/trening 25/50, DSP i dane/loadery: wyniki niżej; kod CV bez żadnych testów.

### Dane i ewaluacja (wpływ na wszystkie liczby)
- [x] *(2026-12-29: zregenerowany, 310 nagrań / 3 634 tensory; nowa CV A/B × 3: `cv_runs/new_data_2026-12-29/SUMMARY.md`, kryteria niespełnione, B ≈ A.)* `dataset_encoded/` zawierał nagrania odrzucone 2026-12-18 (muzyka `archive_slowly_degenerating_hdd` = ~46% train/scratching, cewki EM `freesound_250214` w test i `250217` w train, 4 pliki bez `SPEECH_CUTS`, jeden w test). Regeneracja + nowa CV (pokrywa się z „Integracja” niżej).
- [x] `split_files`/`resolve_group_key` (`ml/hdd_audio_encoder.py:382-388`): plik spoza mapy dysków po cichu dostaje klucz z nazwy → ten sam dysk może trafić do dwóch splitów. Błąd dla niezmapowanych plików spoza train-only; nazwy `synth_computer_fan_*` bez losowego RPM (13 nazw w mapie już nie istnieje). *(2026-12-21: `split_files` rzuca błąd dla plików spoza mapy (poza train-only), `allow_unmapped` jako opt-in; na obecnych danych 0 niezmapowanych.)* *(2026-12-29, audyt: poprzednia poprawka była niepełna; `cross_validate.list_files` też zgłasza teraz pliki spoza mapy.)*
- [x] `apply_segment_cuts` (`ml/prepare_audio_dataset.py:112-119`): twarde sklejenie po wycięciu mowy daje transjent jak klik; crossfade 10–20 ms. *(2026-12-21: crossfade equal-power 15 ms (`crossfade_ms`).)*
- [x] Holdout „PC ambient” (`scripts/evaluate_app_pipeline_on_dataset.py:363`): 15 z 33 okien to pliki identyczne (MD5) z `oe_pc_fan_turbulent_*` w train; glob tylko `*.wav` gubi `.ogg`. Wykluczać po hashu, globować wszystkie rozszerzenia. *(2026-12-21: glob wszystkich rozszerzeń + wykluczenie po MD5; wszystkie 15 `oe_pc_fan_turbulent_*` to duplikaty train, zostają 3 pliki (holdout za mały).)* *(2026-12-29, audyt: poprzednia poprawka była niepełna; `tests/verify_binary_verdict_and_real_drives.py` wyklucza kopie z treningu i wymaga minimum okien; `.ogg` czytany przez librosa. Holdout: 3 pliki, 51 okien.)*
- [x] Reguła sesji w CV ≠ aplikacja (`cross_validate.py:179-189`, `evaluate_acceptance.py:88-98`, `cv_analyze.py:73`): sesje 1–4 okien z ogonów, reguła 1-z-1, brak wczesnego zatrzymania. Wspólna funkcja sesji (≥2, early stop jak w `MainViewModel`), krótkie ogony dopełniać ciszą jak aplikacja albo odrzucać. Na pełnych sesjach A rep0: 9.3/26.5 → 8.6/23.9. *(2026-12-21: wspólne `session_verdict`/`early_stop_index` w `ml/app_parity.py`, użyte w CV, `evaluate_acceptance`, `cv_analyze`, symulacji i demo; ogony dopełniane ciszą. Po zmianie: A 6.3%/31.8%, B 5.0%/33.2%, C 7.2%/26.8% (wcześniej 7.1/31.1, 5.1/33.5, 5.9/23.5).)* *(2026-12-29, audyt: poprzednia poprawka była niepełna; 1-oknowe ogony pomijane, cisza nie kończy sesji jako sprawnej.)*
- [x] `cv_analyze.py:298-301`: B−A porównuje B rep0 ze średnią A z 3 powtórzeń; parować w tym samym powtórzeniu (vs A rep0 ≈ +7 pp czułości, nie +2.4). *(2026-12-21: parowanie per powtórzenie: B−A Δczułość +6.4 pp (CI +1.6…+11.2) z nową regułą sesji; tylko 1 para (rep0), B dzieli seed 777 z A, więc nadal niepotwierdzone.)*
- [x] `cv_analyze.py:177`: ablacja DSP liczy bias na siatce 0.25, a CNN na 0.05 (różnica ~0.6 pp = rozmiar efektu DSP). Ta sama siatka; dopuścić bias < 0 (`:41`, oraz `calibrate_normal_logit_bias` w `dataset_pytorch.py:994`); `first_ok` (`:171`) nie może po cichu zwracać 8.0. *(2026-12-21: wspólna siatka 0.05 od −2.0, `select_bias` z flagą `met`; `calibrate_normal_logit_bias` ma `min_bias=-4.0`, `max_bias=8.0`, `target_met`. UWAGA: zmienia zachowanie `train_cnn` (może wybrać bias < 0).)*
- [x] Skrypty raportów pomijają wyjątki bez licznika w JSON (`evaluate_app_pipeline_on_dataset.py:234,389`, `full_dataset_fault_detection_rate.py:123,127`). *(2026-12-21: liczniki `file_errors`/`failed_files` w JSON.)* *(2026-12-29, audyt: poprzednia poprawka była niepełna; licznik błędów także w `simulate_full_pipeline_dataset.py`.)*
- [x] `scripts/demo_session_eval.py`: własna kopia `speaker_chain` ze starym pogłosem (zamiast `ml.playback_augment.speaker_chain`); OOD liczone z tekstu powodu (coil whine nie łapany, jeden powód na okno) zamiast z flag; `source_pre_gain=1.0` zamiast 4.0 jak w aplikacji; wynik per sesja, nie per dysk. *(2026-12-21: wspólny `speaker_chain`, OOD z flag, pre-gain 4.0, agregacja per dysk, wczesne zatrzymanie z `app_parity`.)*
- [x] Model C: bias −1.4 dobrany na `demo_test` i trenowany na łańcuchu odtwarzania sprzed poprawki DRR (2620d78). Zapisać `bias_source`/`bias_selected_on` w checkpoincie i `model_card.json`; progi OOD = 0.30 to podłoga clampa, nie kalibracja. Przed jakimkolwiek cytowaniem: CV po dyskach. *(2026-12-21: `train_cnn`/`calibrate_and_evaluate` zapisują `bias_source`, `bias_selected_on`, podłogę progów; eksport przepisuje je do `open_set_ood` (+ `thresholds_at_floor`, brak pól = `unknown`); karta modelu C w assetach uzupełniona ręcznie; `tests/test_bias_provenance.py`. CV modelu C nadal otwarta.)*

### Trening i eksport
- [x] `ml/train_cnn.py:833,837`: domyślne `--target-val-fpr 0.09 --min-bias-recordings 15`, a validate ma 7 nagrań `normal` → komenda z AGENTS.md trenuje wszystkie epoki i pada na kroku 5.5/6. Sprawdzać liczbę nagrań przed epoką 1 albo domyślnie `--target-val-fpr 0`. *(2026-12-21: `check_bias_calibration_feasible` przed epoką 1 (7 < 15 → błąd z podpowiedzią).)*
- [x] `normal_logit_bias` działa tylko przy `use_open_set` (`ml/model_cnn.py:342-382`): asercja spójności albo bias poza bramką. *(2026-12-21: błąd przy bias ≠ 0 bez open-set (konstrukcja, `load_state_dict`, forward w eval).)*
- [x] Komitet (`model_cnn.py:509-515`) uśrednia prawdopodobieństwa po biasie członków; dla cross-fit biasu komitetu zapisywać surowe logity członków. *(2026-12-21: `FusedEnsemblePyTorch.member_raw_logits` (bias 0) i opcjonalny `committee_normal_bias`, zgodny 1:1 z `cv_analyze.probs_with_bias`; domyślnie zachowanie bez zmian; `tests/test_ensemble_committee_bias.py`. CV i tak zapisuje surowe logity per seed.)*
- [x] Eksport INT8 (`ml/export_model.py:613-631`): bramka tylko na argmax; dodać bramkę na zmianę werdyktu P(fault) ≥ 0.70 FP32 vs INT8 i `--max-int8-prob-diff` ~0.1 (pomiar: 1/200 okien zmienia werdykt). *(2026-12-21: bramki `--max-verdict-flip-rate 0.01` i `--max-int8-prob-diff 0.1` na P(fault).)*
- [x] Eksport nie sprawdza `split_manifest_sha256` katalogów `--calibration-dir`/`--eval-dir` względem checkpointu; zapisywać pełne ścieżki. *(2026-12-21: sprawdzanie `split_manifest_sha256`, pełne ścieżki w metadanych.)*
- [x] Android ignoruje `classes.json`/`model_card.json` (kolejność klas na sztywno w 3 klasach); czytać i asertować przy ładowaniu, ujawniać, który model (INT8/FP32) faktycznie działa (`LegacyCnnDetector.java:96-100` cichy fallback). *(2026-12-21: `ClassOrderValidator` + asercja w `LegacyCnnDetector`, `getLoadedModelName()`/`isFp32Fallback()`; `model_card.json` nadal nieczytany, gettery nieużyte w UI.)*
- [x] Niski: determinizm ROCm (`use_deterministic_algorithms`), `hparams` puste przy wywołaniu z kodu, brak hasha commita w proweniencji; weight decay na BatchNorm; brakująca podgrupa w `normal_composition` po cichu zerowana (`dataset_pytorch.py:349`). *(2026-12-21: hash commita i `git_dirty`, `hparams` z argumentów, `--deterministic`, `--no-decay-norm-bias` (domyślnie wył.), brakująca podgrupa → `ValueError`.)*

### Aplikacja Android: logika i potok
- [x] **Wczesne zatrzymanie** (`MainViewModel.java` ~336-349): reguła „okno sprawne + rotacja + pewność ≥ 0.80” i „3 kolejne sprawne” działają także po oknie awarii, więc pojedyncze okno awarii nigdy nie dostanie potwierdzenia. Warunek `faultWindowCount == 0` (lub pozwolić dokończyć 5 okien), wydzielić regułę do metody statycznej i przetestować. *(2026-12-21: `evaluateEarlyStop` statyczne + test tabelaryczny.)*
- [x] **UI zawiesza się po anulowaniu** (`MainViewModel.java:253,416,447,715`): spóźniony `postValue(RECORDING/PROCESSING)` nadpisuje `setValue(idle)`; potem start jest blokowany. Stan z `sessionId` i ignorowanie starych, IDLE przez `postValue`. *(2026-12-21: `SessionGate` + `postIfCurrent`, IDLE zawsze przez `postValue`.)* *(2026-12-29: poprawka uzupełniona, zob. audyt 2026-12-29 (M2, anulowanie przed RECORDING).)*
- [x] **Obrót ekranu przerywa skan** (`MainActivity.java:676-681`): nie anulować przy `isChangingConfigurations()` / zablokować orientację. *(2026-12-21: bez anulowania przy `isChangingConfigurations()` (orientacja i tak zablokowana na portret).)*
- [x] „Pomiar skrócony” wnioskowany z `numWindows == 1` (`MainViewModel.java:596-598`): okna utracone przez wyjątek, błąd HAL albo timeout dają werdykt awarii z 1 okna; early stop po oknie 0 też dostaje adnotację. Jawna flaga `userStoppedEarly`, liczyć okna z błędem. *(2026-12-21: flaga `userStoppedEarly`, liczone okna z wyjątkiem (utraty w HAL dalej niewidoczne).)* *(2026-12-29: poprawka uzupełniona, zob. audyt 2026-12-29 (M2, anulowanie przed RECORDING).)*
- [x] Flagi strażnika (`isCoilWhine`, metronom, ruch uliczny, wentylator) liczone jako OOD nawet bez weta (`MainViewModel.java:296-301`, `DspPhysicalGuard.java:334-359`): czysty ton stall beep oznaczony jako coil whine → werdykt „ambient”. Liczyć tylko okna, w których weto przesunęło masę, i odwzorować to w Pythonie. *(2026-12-21: `isAmbientOodWindow` / `ambient_ood_window`: flaga liczy się tylko, gdy weto przesunęło masę.)*
- [ ] Inferencja na wątku nagrywania, bufor AudioRecord 2 s, czekanie na `modelLock` przy ładowaniu/przełączaniu modelu → przepełnienie bez wykrycia, sklejki wyglądające jak kliki (`AudioRecorder.java:636,796`). Osobny executor albo detekcja luk przez `getTimestamp()`. *(2026-12-21: kod gotowy, NIEZWERYFIKOWANY na telefonie: `WindowInferencePipeline` (jeden wątek inferencji, nagrywanie nie czeka na model, wczesne zatrzymanie pomija kolejne okna), `AudioGapEstimator` (framePosition z `getTimestamp()` vs ramki odczytane, tolerancja 100 ms) → `onAudioGap` → adnotacja w werdykcie i wyłączenie reguły 1 okna; 9 nowych testów. Do sprawdzenia na telefonie: czy luki znikają, czy szacunek nie daje fałszywych alarmów.)*
- [x] Brak odrzucenia rozbiegu HAL (pierwsze 300–500 ms) w oknie 0 (`AudioRecorder.java:559-632`). *(2026-12-21: odrzucanie 400 ms przed oknem 0.)*
- [x] Brak kontroli trasy/formatu wejścia (`AudioRecorder.java:788-804`): słuchawki BT → SCO 8/16 kHz, brak pasma > 4–8 kHz. Preferować `TYPE_BUILTIN_MIC`, logować `getRoutedDevice()`/`getSampleRate()`. *(2026-12-21: logowanie trasy i `getSampleRate()`; preferencja `TYPE_BUILTIN_MIC` gotowa, ale nieaktywna do czasu `new AudioRecorder(application)` w `MainViewModel` (decyzja: zmienia ścieżkę demo).)*
- [x] Kolejność źródeł niezgodna z dokumentacją: w trybie RAW najpierw VOICE_RECOGNITION@22050 (pasmo gwarantowane przez CDD ~100–4000 Hz), UNPROCESSED praktycznie nieosiągane. UNPROCESSED pierwsze, gdy `PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED`. *(2026-12-21: kod gotowy (UNPROCESSED pierwsze przy `PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED`), nieaktywny jak wyżej; UNPROCESSED = pre-gain ×8 → sprawdzić na telefonie.)*
- [x] Ścieżka 44.1 kHz: Butterworth 4. rzędu fc 9.5 kHz daje tylko −13 dB przy 12.05 kHz (alias na 10 kHz) i −4.5 dB przy 10 kHz, inaczej niż `soxr_hq` w treningu. Ostrzejszy filtr (FIR/polifaza) albo 48 kHz i resampling w aplikacji. *(2026-12-21: FIR 79 tapów (remez): 10 kHz 0 dB, 12.05 kHz −65.8 dB.)*
- [ ] Bramka ciszy na `rawRms` sprzed pre-gain (×4/×8): 4–8× ostrzejsza niż na danych i zależna od źródła. Skalibrować na zmierzonym rawRms telefonów przy prawdziwych dyskach, per źródło. *(2026-12-29: zmierzone na 122 dyskach i 92 źródłach tła, model C, poziom w skali Android CDD, szum własny 34 dB SPL (`cv_runs/gate_and_ambient_2026-12-29/`). 0.002 na surowym sygnale = ok. 58 dB SPL przy mikrofonie dla VOICE_RECOGNITION (czułość w CDD to SHOULD) i ok. 76 dB dla UNPROCESSED (MUST). Zdrowe dyski z wynikiem „sprawny”: 55 dB 2%, 60 dB 61%, 70 dB 79%; poniżej 55 dB zawsze „brak wyniku”. Bramka liczona po pre-gain (0.002/4): 50 dB 71%, 55 dB 76%, awarie wykryte przy 50 dB 44% zamiast 0%, fałszywe alarmy na tle ≤ 6%. Zmiana wymaga decyzji i nagrań z telefonu: rzeczywisty poziom dysków przy telefonie nieznany.)*
- [ ] Zapis WAV (`MainViewModel.java:472`) zapisuje przetworzone 3 s (gain, boost) zamiast surowego audio i całej sesji; etykieta = werdykt modelu. Do zbierania holdoutu z telefonu: surowe 9 s + etykieta użytkownika, `drive_id`, model telefonu, `mic_type`. *(2026-12-21 częściowo: obok reprezentatywnego WAV zapisywane jest surowe audio całej sesji (22050 Hz po decymacji, przed pre-gain/boostem, `*.session_raw.wav`) i metadane `*.session_raw.json` (urządzenie, źródło, pre-gain, model, werdykt modelu osobno od etykiety, luka audio, przesterowanie; `user_label`/`drive_id`/`mic_type` = null); usuwane razem z wpisem historii. UI (2026-12-21): przycisk „Etykieta” w rozwiniętej karcie historii (stan dysku wg użytkownika, `drive_id`, typ mikrofonu → JSON sesji) i „Eksport nagrań sesji” w menu (ZIP przez arkusz udostępniania, FileProvider tylko na cache/session_exports); testy logiki w JVM, UI NIESPRAWDZONE na telefonie. Import (2026-12-22): `scripts/import_phone_sessions.py <zip>`: podział po dysku (decyzja użytkownika), trwały przydział w `data/phone_drive_assignment.csv` (nowy dysk: sha256 < `--holdout-fraction`, domyślnie 0.5), holdout → `data/holdout_phone/<klasa>/` (poza `data/raw`, nigdy w datasecie), baza → `data/raw/phone_sessions/<klasa>/` + wiersz `drive_id=phone_<id>` w mapie dysków; etykieta = `user_label`, nigdy werdykt modelu; `prepare_audio_dataset.py` bierze klasę z katalogu. Po imporcie do bazy: regeneracja + nowa CV. Ocena: `scripts/evaluate_phone_holdout.py` (2026-12-29; ścieżka i werdykt aplikacji, wynik po dyskach z CI, poziomy rawRms per źródło), sprawdzony tylko na sztucznych nagraniach.)* *(2026-12-29: decyzja użytkownika przed wydaniem 1.0.0: zapis surowej sesji, etykieta i eksport usunięte z aplikacji; ostatni commit z nimi: `80d6cc2`. Skrypty importu i oceny zostają.)*
- [x] SQLite bez try/catch w zadaniach executora (`DiagnosticRepository.java:64-155`), `insert` = −1 niesprawdzane, pliki usuwane przed wierszem. *(2026-12-21: try/catch, `insert == -1` → błąd w UI, pliki usuwane po wierszu.)*
- [x] Przełączanie modelu w trakcie skanu dozwolone (`MainViewModel.java:130-160`), dziś nieosiągalne (brak assetu SMPC); blokować podczas RECORDING/PROCESSING. *(2026-12-21: blokada w `setModelType` i w `MainActivity`.)*
- [x] Niski: model niezaładowany → 9 s skanu i „Brak danych” zamiast błędu ładowania; NaN w `normal` niszczy masę weta (`DspPhysicalGuard.java:371`, zerować po `copyOf`); martwy kod `AudioPreprocessor.isAerodynamicFanNoise`, statyczne helpery ThreadLocal w strażniku; 1-argumentowe `processAudioChunkToFlatTensor` zwraca współdzielony bufor (usunąć); `model_card.json` „4.0.0”/model C vs AGENTS.md (v5, bias 2.00). *(2026-12-21 częściowo: NaN zerowane, `isAerodynamicFanNoise` i 1-argumentowe `processAudioChunkToFlatTensor` usunięte; ThreadLocal, brak modelu i `model_card` otwarte. 2026-12-21 później: model niegotowy/błąd ładowania blokuje start skanu z komunikatem (`modelNotReadyMessage`, stan bez blokowania wątku UI); po nieudanym przełączeniu poprzedni model jest ładowany ponownie (wcześniej zostawał zamknięty); `model_card` z proweniencją, AGENTS.md opisuje model C. ThreadLocal: helpery statyczne były używane tylko przez martwe przeciążenia (`isAerodynamicFanOrPurifier` 3/4-arg, `isMicrophoneClipped` 3-arg, `computeBandEnergy`, `computeHighFrequencyEnergyFraction`, `computeStatic*`); usunięte razem z buforami ThreadLocal, `./gradlew test` zielony.)*

### DSP: zasadność reguł strażnika (Python + Java razem)
Front-end (log-mel 50–10 kHz, hop 256, delty, z-score) uzasadniony; parytet Java↔Python potwierdzony. Reguły weta oceniane na `dataset_categorized` (odsetek okien, w których reguła odpala):
- [x] Ablacja leave-one-out reguł na logitach sesji CV (Δczułość przy tym samym cross-fit FPR, ta sama siatka biasu); zostawić tylko reguły, których CI wyklucza szkodę. *(2026-12-29: wszystkie 6 reguł × A/B/C, zob. sekcja ablacji niżej. Decyzja, które reguły usunąć, otwarta.)*
- [x] Usunąć **metronom** (odpala ~0% normal, 0.7–0.9% awarii: działa tylko na prawdziwe awarie; kliki retry są regularne z natury). *(2026-12-21: usunięty (Python + Java; pole `isPeriodicMetronome` zawsze false).)*
- [ ] Usunąć/ograniczyć **„ruch uliczny”** (pasmo 50–300 Hz = brum wrzeciona; 24% normal, 11.4% beeping, weto beeping bez stall tone) i **windage enterprise** jako weto scratching (dysk 10k/15k drapie, kręcąc się).
- [ ] **Coil whine** przebudować na cechach surowego widma (Welch: prominencja piku, flatness) zamiast z-score log-mel (progi 0.22/0.93/0.012 na arbitralnej skali; weto 7.1% test/scratching; źródło expectedFailure 7200 RPM).
- [x] **Weto clicking „brak impulsu”** odpala na 17.7% okien clicking: ograniczyć (np. tylko przy małym marginesie CNN) albo uczyć progów na foldach po dyskach. *(2026-12-21: ablacja na wszystkich powtórzeniach (`cv_analyze.py --with-dsp --no-impulse-veto-off`, A×3, B×1): A łącznie FPR 6.3→6.4%, czułość 35.1→34.4%; czułość per powtórzenie +1.8 / +0.4 / −4.0 pp (bias cross-fit się przesuwa); B +1.7 pp przy tym samym FPR. Zysk z rep0 się nie powtórzył, a bez weta przechodzi stacjonarny szum (wentylator GPU, ton, szum Gaussa). Decyzja: weto zostaje; przełącznik ablacji zostaje w kodzie.)*
- [ ] Grzebień RPM zależny od f0 w paśmie spadku mikrofonu telefonu (wykrywa rotację w 26% zdrowych okien): wynik sumy harmonicznych 2–12×f0 (brakujący fundament).
- [x] Clipping + „smart bypass” praktycznie martwe (0% na danych, 0/15 na sztucznie przesterowanych klikach); zwalidować na przesterowaniu z telefonu albo uprościć.
- [ ] Ewaluacja zgodna z aplikacją (pre-gain, boost, clipping sprzed boosta) dla bramki ciszy i clippingu; ablacja CV tego nie obejmuje (zob. „Python ≠ aplikacja” niżej). *(2026-12-29: bramka ciszy zmierzona jak wyżej; clipping otwarty.)*

### Testy: czy badają to, co deklarują (testy mutacyjne)
- [x] `test_computer_sound_rejection`: zdjąć `@expectedFailure` z seized spindle (suite exit 1) i przenieść testy na realnym modelu do osobnej „regresji modelu” z SHA modelu i plikami z test/holdoutu (TOSHIBA_HDWR480, Aesonlabs, Seized Spindle są w train). Nie używać `expectedFailure` do zachowania modelu. *(2026-12-21: testy na modelu przeniesione do `tests/regression_model_behavior.py` (raport z SHA modelu); suite bez `expectedFailure`.)*
- [x] Te same 5 testów „produktowych” przechodzi z **wyłączonym strażnikiem** (testują model, nie weto; prawdziwy wentylator łapany jako „ruch uliczny”). Dodać warianty ze stałymi prawdopodobieństwami per klip i per klasa i asertować oczekiwane weto + `guard_reason`. *(2026-12-21: `TestGuardWithStubbedModel` ze stałymi prawdopodobieństwami i `guard_reason`; 4 błędy strażnika jako `skip("BUG")`, zob. ustalenia niżej.)*
- [x] Ścieżkę beeping chroni tylko test `expectedFailure`: zamiana indeksów beeping/clicking i P(fault) bez beeping zostawiają suite zielony. Test stub `[.8,.05,.1,.05]` na tonie bez rotacji → fault/beeping. *(2026-12-21: stub [.8,.05,.1,.05] na tonie bez rotacji → fault/beeping.)*
- [x] Brak zabijającego testu dla: coil whine, metronom, ruch uliczny, smart bypass, weto beeping przy rotacji, brum sieci, 10k/15k RPM, ścieżka sharpness, auto-gain/pre-gain, renormalizacja. Po jednym przypadku pozytywnym i negatywnym na detektor. *(2026-12-21: `tests/test_guard_detectors.py` (29) i `DspPhysicalGuardDetectorsTest` (17), `RpmHarmonicsAnalyzerDetectorsTest`.)*
- [x] Wczesne zatrzymanie nie ma testów (Python: kopie w `simulate_full_pipeline_dataset.py:137-165` i `demo_session_eval.py:107-116`; Java: `onWindowReady`). Jedna funkcja w `ml/app_parity.py` + testy tabelaryczne; w Javie metoda statyczna + testy. *(2026-12-21: jedna funkcja w `ml/app_parity.py` + `MainViewModel.evaluateEarlyStop`, testy w obu językach.)*
- [x] `verify_dsp_parity_python_java.py`: strażnik porównywany tylko w pasmach/crest/transjentach/wentylatorze/wecie clicking/windage, Java dostaje `rpmRes=null` i `preBoost=null`. Porównać pełny wektor prawdopodobieństw i wszystkie flagi z tym samym RPM; dodać max-hold stall beep, 60 Hz, 15k RPM, sharpness. *(2026-12-21: pełny wektor P + 10 flag z tym samym RPM i preBoost; parytet OK.)*
- [x] Android: 133 testy zabijają 9/43 mutantów. Żaden nie łapie zepsucia ekstrakcji cech (bez okna Hanna, zły znak delty, `fmax` 8000, brak normy Slaneya, `top_db` 60). Test złotego tensora: `.npy` z enkodera Pythona dla stałego WAV vs `flatTensor` Javy (tol. 1e-3 per kanał). *(2026-12-21: `AudioPreprocessorGoldenTensorTest` (różnica ~2e-5, łapie 5/5 mutacji), generator `scripts/make_golden_tensor.py`.)*
- [x] Android: brak testów `onWindowReady`, `ButterworthDecimator.decimateInto` (używanej w produkcji; testowana jest `process()`), `LegacyCnnDetector` z prawdziwym ONNX i fallbackiem; brak testów granic progu 0.70 (0.69/0.71), większości OOD, ciszy przy RPM. *(2026-12-21: `decimateInto` (10 testów), granice 0.69/0.70/0.71; `LegacyCnnDetector` z ONNX nadal bez testu.)*
- [x] `DatasetAudioPipelineTest` (Android): pliki „unseen/test” są w train, FP32 zamiast INT8, próg 0.65 zamiast 0.70, argmax zamiast P(fault), strażnik dostaje log-mel w dB zamiast z-score. Przepisać na split test i ścieżkę aplikacji. *(2026-12-21: split test, INT8, P(fault) ≥ 0.70, tensor jak w aplikacji.)*
- [x] `MainViewModelVerdictTest.testHighEntropyWithoutRpmProducesAmbient`: kombinacja niemożliwa w produkcji (P(fault) 0.72 i `bestAnomaly=null`); testy pojedynczego okna utrwalają błędną adnotację „pomiar skrócony”. *(2026-12-21: test przepisany, jawna flaga przerwania.)*
- [x] Python, drobne: `test_smpc_option_a_mathematical_equivalence` liczy Option A w teście zamiast wołać kod produkcyjny; `SubCenterArcMarginLoss` sprawdzana tylko na skończoność/znak; `assertGreaterEqual(acc, 0.0)`; asercja `trace` w `test_computer_sound_rejection.py:181` nie może zawieść; `test_export_and_calibration_safety.py:250` `min_argmax_agreement=0.0` wyłącza parytet INT8; `test_gpu_resident_loader` nie sprawdza, że augmentacja w ogóle działa; pusty warunek `test_rpm_harmonics_analyzer.py:199`; ogólne `assertRaises` zamiast `assertRaisesRegex`; liczba testów `test_dsp_guard_and_pipeline` 15, nie 13 (AGENTS.md). *(2026-12-21: Option A woła kod produkcyjny, ArcFace liczona ręcznie, `assertRaisesRegex`, `trace`, `min_argmax_agreement`, pusty warunek RPM.)*
- [x] **Kod CV bez testów** (`scripts/cross_validate.py`, `cv_analyze.py`, `evaluate_acceptance.py`): 6/6 mutantów przeżyło (fold po nazwie pliku zamiast dysku, reguła 1 okna, bias dopasowany na ocenianym foldzie, zły rozmiar bootstrapu, akceptacja ≥1 okno, bramka ciszy pominięta). Testy minimum: brak dysku w dwóch foldach; 1/5 okien → nie awaria, 2/5 → awaria; `biases[k]` tylko z pozostałych foldów; długość resamplingu = liczba dysków; 9 s → 5 okien co 1.5 s. *(2026-12-21: `tests/test_cv_scripts.py` (17) + `tests/test_cv_analyze.py` (11, w tym cross-fit).)*
- [x] Split: `test_adding_group_in_one_class_keeps_other_class_split` pusty (wszystkie `clicking_*` zwijają się do jednej grupy; wspólny RNG dla klas przeżywa). Mapa dysków per plik + `len(set(groups)) == 10`. Brak testu kilku plików jednego dysku w tej samej klasie i `github_hdds_*` → zawsze train. *(2026-12-21: mapa per plik, 10 grup, test wspólnego RNG, `github_hdds_*` → train.)*
- [x] Sampler w `create_pytorch_dataloaders(balance_by_recording=True)` nietestowany (ignorowanie `normal_target_share`, waga bez ÷n_okien, mapa dysków nieużyta: przeżywają). Asercja udziału masy `normal` i równej masy na nagranie. *(2026-12-21: `TestRecordingBalancedSampler` (udział `normal`, równa masa nagrania).)*
- [x] `test_gpu_resident_loader`: stałe tensory (i+1) przepuszczają transpozycję/odbicie; zakres startu maski bez ostatniego wiersza/kolumny i kolejność szum↔maska przeżywają. Losowe tensory + `torch.equal`, częstość maski per pozycja, szum po masce. Testy GPU dają pokrycie tylko na maszynie z GPU. *(2026-12-21: losowe tensory, `torch.equal`, częstość maski na brzegach, szum po masce.)*
- [x] `test_low_priority_ml.test_zscore_axes_consistent_and_4d` reimplementuje wzór przy std≈4 (progi min_std nie działają); użyć std≈0.03 dla kanału 2. `TestAppPipelineReports`: biały szum i tak wetowany, bramka rawRms nie jest sprawdzana; porównanie skryptu z `app_parity` samym sobą. Granica VAD (5%) nietestowana. *(2026-12-21: std≈0.03 i produkcyjny `normalize_tensor_zscore`; bramka rawRms 0.0019/0.0021 przy pre-gain 1 i 4; VAD 5%.)*
- [x] **Model/trening/eksport** (`test_smpc_architecture`, `test_project_logic`, `test_training_provenance`, `test_export_and_calibration_safety`): 25/50 mutantów przeżyło. Poprawki: *(2026-12-21 częściowo: `tests/test_model_mutation_gaps.py` (channel-last, Option A, bramka OOD, spherical_kmeans, kalibracja biasu), `test_logits_csv_bias_zero.py`, parytet INT8 w eksporcie; otwarte: kary ortho/inter, `train_augment`, fixture eksportu z open-set. 2026-12-21 później: `tests/test_training_loop_mutation_gaps.py`: kary z wagami (brak kary, zamiana lambd), cosinusy zamiast logitów do ArcFace, SpecAugment niewołany w kalibracji OOD; 4/4 ręczne mutanty zabite. 2026-12-21: fixture eksportu z open-set (`TestExportOpenSet`: karta modelu, bramka i bias w grafie ONNX, wykluczenia MatMul OOD z INT8); ręczny mutant (wyłączenie bramki w eksporcie) zabity.)*
  - ArcFace: przeżywa odwrócony znak marginesu, brak marginesu, margines na wszystkich klasach, brak skali. Policzyć oczekiwaną stratę ręcznie (`phi=cos(acos(0.85)+0.25)`, CE ze skalą 16 i label smoothing) + `loss(m=0.25) > loss(m=0)` + przypadek cos −0.99 (gałąź `th`/`mm`).
  - Option A: test liczy wzór sam; ustawić znane prototypy i porównać `compute_smpc_class_similarities`/`compute_smpc_cosine_similarities` z pętlą (przeżywa max→mean i transpozycja view).
  - Channel-last: `dummy_cl = dummy_cf.permute(0,2,3,1)` i `allclose(out_cf, out_cl)` (przeżywa reshape zamiast permute).
  - Bramka OOD i `smpc_scale`: znany z, przesunięcie logitu ≈0 / ≈log(1e-4); bez open-set `logits == cos*scale` (przeżywa odwrócony znak sigmoidy i brak skali).
  - Pętla treningu: przeżywa brak kar ortho/inter i podanie logitów zamiast cosinusów do ArcFace.
  - `spherical_kmeans`: przeżywa zwrot inicjalizacji i argmin; asercja cos > 0.9 do obu centrów.
  - `calibrate_normal_logit_bias`: przeżywa wybór największego biasu i FPR na oknach awarii; asercja najmniejszego biasu z FPR ≤ cel na oknach `normal`.
  - `train_augment: False` w `calibrate_open_set_prototypes` to stała (`dataset_pytorch.py:892`); sprawdzać, że `SpecAugmentPyTorch.__call__` nie jest wołany.
  - `test_project_logic` to kontrola integralności danych, nie testuje `split_files`/`resolve_group_key` (mutanty mapy dysków przeżywają); dodać test jednostkowy splitu na katalogu tymczasowym.
  - Proweniencja: zapis logitów testu z biasem zamiast zerowego przeżywa; porównać wartości CSV z modelem przy biasie 0.
  - Kalibracja/eksport: fixture ma `use_open_set=False`, więc bramka OOD i bias nigdy nie są eksportowane ani sprawdzane; brak bramki parytetu FP32 przeżywa (wstrzyknąć `max_fp32_prob_diff=0` → `RuntimeError`); zapis nieskalibrowanego `state_dict` przeżywa (progi = `threshold_max`).

### Ustalenia z pracy równoległej 2026-12-21 (do decyzji)
- [ ] Strażnik, testy ze stubem modelu (`test_computer_sound_rejection`, `skip("BUG")`): brak weta dla symulowanego wentylatora GPU przy beeping 0.80 i scratching 0.90; prawdziwy wentylator PC przy scratching 0.90 nie wetowany (weto scratching tylko przy P < 0.40, `is_fan` nie odpala); coil whine wetuje drapanie przy 7200 RPM; szum brązowy przy clicking 0.90 przechodzi jako awaria.
- [x] Ablacja leave-one-out reguł (wariant A rep0, skrypt `ablate.py` poza repo): usunięcie weta clicking „brak impulsu” daje +2.3 pp czułości (CI +0.6…+4.6) bez wzrostu FPR → ograniczyć (l. 51); usunięcie coil whine obniża czułość o 2.4 pp (CI −5.0…−0.3) → nie usuwać przed przebudową (l. 50); ruch uliczny: +2.3 pp FPR bez niego (CI 0…+6.8); wentylator, windage, bramka ciszy, clipping bez efektu. Tylko 1 powtórzenie. *(2026-12-29: zastąpiona pełną ablacją 2026-12-29; efekt coil whine z rep0 (−2.4 pp) nie powtórzył się w pozostałych powtórzeniach.)*
- [x] Clipping + „smart bypass” martwe na ścieżce aplikacji (0% przy każdym przesterowaniu, filtr + decymacja zaokrągla wierzchołki; `flatness_high < 0.08` przeczy fizyce). Propozycja: usunąć z obu języków; przesterowanie liczyć przed decymacją (|s| ≥ 32700) jako ostrzeżenie jakości, nie weto (l. 53). *(2026-12-21: weto clippingu usunięte z wszystkich trzech wet w Pythonie i Javie; detektor i `smartClippingBypass` zostają jako flagi diagnostyczne; parytet Python↔Java OK. Liczby CNN+DSP w AGENTS.md §5 bez zmian (clipping odpalał na 0% okien). Ostrzeżenie jakości: `InputClippingMeter` liczy próbki |s| ≥ 32700 na surowym PCM przed filtrem/decymacją (po rozbiegu HAL); udział ≥ 0.1% → `onInputClipping` → adnotacja w werdykcie bez zmiany werdyktu; próg 0.1% arbitralny, niezweryfikowany na telefonie.)*
- [ ] Python ≈ aplikacja na split test (INT8, max 4 okna/plik): okna awarii beeping 64%, clicking 47%, scratching 38%, normal 25% — zgodne z wnioskiem CV.
- [ ] Prototypy coil whine (Welch) i sumy harmonicznych RPM przerwane limitem; częściowe cechy poza repo.
- [ ] Do decyzji: domyślny `min_bias=-4.0` w `calibrate_normal_logit_bias` (zmiana przepisu `train_cnn`); podłączenie Context do `AudioRecorder` (UNPROCESSED ×8 zmienia poziomy względem buildu demo).
- [ ] Ścieżka aplikacji zmieniona względem buildu demo (FIR, odrzucanie 400 ms, wczesne zatrzymanie, reguła OOD, „pomiar skrócony”): liczby demo z 2026-12-20/21 dotyczą APK sprzed `f0c155f`. Przed pokazem nowego buildu przeliczyć `scripts/demo_session_eval.py` i sprawdzić na telefonie.
- [x] `MainViewModel`: błąd `insert` przychodzi po `success`, więc nieudany zapis do historii zastępuje kartę werdyktu ekranem błędu; pokazać jako komunikat, nie stan błędu. *(2026-12-21: jednorazowy `userNotice` (Toast w `MainActivity`); tak samo błąd przełączenia modelu; `MainViewModelReadinessTest`.)*
- [ ] Zaktualizować AGENTS.md §4–5 (reguła sesji, liczby testów: Android 205, nowe pliki testów Pythona) i `docx/TECHNICAL_DOCUMENTATION.pdf` (stary opis filtra). *(2026-12-21: AGENTS.md zrobione (reguła sesji, model C, macierz testów wg grep: Android 209/30 klas); PDF otwarty.)*

### Ablacja leave-one-out reguł strażnika (2026-12-22, PRZERWANA na 5/7)
- [x] Dokończyć `coil_whine` i `rotation_beep` (komenda z `cv_runs/guard_loo/run.sh`, tylko te dwie reguły, ok. 1 h każda), potem `python scripts/compare_guard_ablation.py cv_runs/guard_loo/full.json cv_runs/guard_loo/*.json`. Wyniki częściowe w `cv_runs/guard_loo/compare_partial.txt` (A×3 powt., B×1; różnica parowana po dyskach, wyłączenie reguły − pełny strażnik): *(2026-12-29: cała ablacja przeliczona od nowa (stare pliki mają starą regułę sesji): `cv_runs/guard_loo_2026-12-29/` (`run.sh` ok. 1 min, bo cechy strażnika liczone są raz na okno; zgodność ze starym kodem: 42 245 porównań, 0 różnic). Wyniki: tabela niżej.)*
  - `no_impulse`: A ΔFPR +0.0 pp, Δczułość −0.6 pp (CI −2.3…+1.4; powt. +1.8 / +0.3 / −4.0); B +1.7 pp → weto zostaje (decyzja 2026-12-21);
  - `fan`: ablacja daje dokładnie 0 w A i B, ale reguła odpala w 176/2509 oknach (audyt 2026-12-29): nie zmienia werdyktów sesji, a nie „nie odpala”; ochrony przed wentylatorem PC CV nie mierzy;
  - `city` (ruch uliczny): bez reguły czułość +0.5 pp (CI 0…+1.2), FPR bez zmian → reguła lekko szkodzi na dyskach; kandydat do usunięcia/ograniczenia (l. 49), ale sprawdzić wpływ na dźwięki otoczenia;
  - `windage`: dokładnie 0 → martwa na danych.
  - Ograniczenie: FPR w CV liczony tylko na sprawnych dyskach, nie na hałasie komputera/biura.

Wyniki z 2026-12-29 (nowa reguła sesji; „bez reguły” − pełny strażnik, 95% CI po dyskach; A i C × 3 powt., B × 1):

| Reguła | A: Δczułość [pp] | B: Δczułość [pp] | C: Δczułość [pp] | ΔFPR |
| :--- | :--- | :--- | :--- | :--- |
| `no_impulse` | +0.6 (−0.9…+2.5) | +1.7 (0…+4.2) | −0.5 (−1.6…+0.7) | A −0.1, B 0, C +0.6 (0…+1.8) |
| `fan` | 0 | 0 | +0.2 (0…+0.7) | 0 |
| `city` | **+1.0 (+0.1…+2.3)** | +0.1 (0…+0.4) | 0.0 (−0.9…+0.8) | 0 |
| `windage` | 0 | 0 | 0 | 0 |
| `coil_whine` | −0.4 (−1.4…+0.5) | −1.5 (−3.7…+0.3) | −0.3 (−1.0…+0.2) | A 0, B −0.3, C 0 |
| `rotation_beep` | 0.0 (−0.7…+0.7) | +0.3 (0…+0.7) | +0.2 (−0.4…+1.0) | A 0, B +0.3, C −0.2 |

- [ ] Decyzja: reguła `city` jako jedyna ma CI > 0 po stronie szkody (tylko wariant A; 18 porównań bez korekty na wielokrotność). CV nie zawiera hałasu otoczenia, więc nie mierzy, przed czym ta reguła chroni; przed usunięciem sprawdzić na nagraniach ulicy i biura. *(2026-12-29: ablacja na tle spoza treningu (97 plików, 289 sesji, model C): fałszywe alarmy 14 z regułą, 16 bez niej; flaga odpala w 48 sesjach. Rekomendacja: zostawić (koszt w CV ≤ 1 pp tylko w A). `no_impulse` chroni najmocniej: 21 alarmów bez niego. `fan`, `windage`, `coil_whine`, `rotation_beep`: bez wpływu na tle. Prawdziwy ruch uliczny to tylko 1 nagranie.)*

### Ustalenia z przeglądu potoku DSP aplikacji (2026-12-22)
- [x] Okna w aplikacji nachodzą na siebie (3 s, krok 1.5 s, 5 okien z 9 s), a tensory validate/test są bez nakładania (OVERLAP 0.0); sesje CV używają okien z krokiem 1.5 s jak aplikacja (sprostowanie 2026-12-29). Reguła sesji „≥ 2 okna awarii” działa więc na oknach dzielących połowę dźwięku: jeden zdarzeniowy klik może dać 2 okna awarii. Sprawdzić: CV z oknami nakładanymi jak w aplikacji albo aplikacja z krokiem 3 s (wtedy 3 okna na 9 s); decyzja po pomiarze. *(2026-12-29: zmierzone na logitach CV, tylko CNN, bias dobierany osobno; tabela niżej. Różnice sparowane po dyskach: żaden 95% CI nie wyklucza zera, więc brak podstaw do zmiany reguły.)*

Pomiar nakładania się okien (2026-12-29, CNN, FPR / czułość w %):

| Reguła sesji | A | B | C |
| :--- | :--- | :--- | :--- |
| obecna: ≥ 2 z 5 okien | 7.1 / 32.0 | 4.9 / 35.2 | 6.9 / 26.0 |
| tylko okna rozłączne 0, 2, 4 | 5.6 / 32.3 | 5.6 / 31.4 | 6.9 / 27.5 |
| ≥ 2 okna awarii bez wspólnego dźwięku | 5.7 / 34.2 | 4.6 / 32.9 | 6.4 / 26.6 |

Różnica względem obecnej reguły (te same dyski, 95% CI, pp): okna 0/2/4: ΔFPR A −1.6 (−3.6…+0.1), B +0.7 (−1.0…+3.4), C 0.0 (−1.6…+1.7); Δczułość A +0.3 (−3.1…+3.6), B −3.8 (−9.4…+1.8), C +1.4 (−1.2…+4.2). Rozłączne: ΔFPR A −1.4 (−3.6…+0.5), B −0.4 (−1.0…0), C −0.5 (−2.0…+0.9); Δczułość A +2.2 (−1.1…+5.6), B −2.2 (−7.3…+2.6), C +0.6 (−1.9…+3.2). Skrypty: `cv_runs/overlap_2026-12-29/`.

### Drogi rozwoju (ocena)
- Wąskim gardłem są dane i etykiety, nie przepis: 44 zdrowe dyski = rozdzielczość FPR ~2.3 pp; brak holdoutu z telefonu.
- Kolejność: (1) integracja zebranych nagrań i nowa CV; (2) sonda liniowa na zamrożonych embeddingach (AST/BEATs/PANNs) na tych samych foldach, żeby oddzielić limit reprezentacji od limitu etykiet; (3) krzywa czułości vs długość sesji (9/30/60 s); (4) tryb nagrywania z etykietą w aplikacji (surowe WAV, `drive_id`, telefon, `mic_type`, opcjonalnie SMART) jako jedyne źródło danych z domeny; (5) wynik trójstanowy sprawny/uszkodzony/niepewny z limitem abstencji; (6) decyzja o strażniku DSP po ablacji; dłużej: odcisk dysku i wykrywanie zmian w czasie, aplikacja desktopowa smartctl + mikrofon.

## [P0] Nowe nagrania i audyt obecnych (2026-12-18/19)

Kandydaci i skrypty audytu: `~/hdd_harvest_2026-12-19/` (`harvest/<agent>/`, `audit/`; kopia scratchpadu sesji z 2026-12-19, 6.8 GB, 16 402 pliki).

### Zrobione (niezatwierdzone w git)
- [x] `ml/prepare_audio_dataset.py`: `SPEECH_CUTS` + `apply_segment_cuts` wycinają mowę z 4 nagrań (odsłuch użytkownika; 3 fałszywe alarmy Silero to dźwięk dysku i zostają). Test `TestSpeechCuts` w `tests/test_dsp_guard_and_pipeline.py`.
- [x] Usunięte do `data/rejected/2026-12-18/` (README z powodami) i dopisane do `known_ood_non_acoustic`: `archive_slowly_degenerating_hdd` (muzyka, 597 z 1293 tensorów train/scratching), `freesound_250214`, `freesound_250217` (cewka indukcyjna). `dataset_categorized/` i `dataset_encoded/` jeszcze je zawierają: regeneracja dopiero przy integracji.
- [x] Zebrano 1276 fragmentów (5 subagentów): YouTube 932 (~771 dysków), datasety 124 (49), Freesound 114 (~102), tropy Gemini 58 (53, w tym rlab.ru z etykietami laboratoryjnymi), archiwa 48 (~38).
- [x] Deduplikacja 4 warstwy (MD5, korelacja przebiegu, obwiednia, log-mel odporny na zmianę prędkości 0.90–1.10). Reguła: duplikat = warstwa 2 ≥ 0.5 LUB warstwa 4 ≥ 0.7; 0.55–0.7 = do sprawdzenia.

### Tabela kandydatów i sprawdzenie danych (2026-12-19)
Ścieżki względem `~/hdd_harvest_2026-12-19/`.
- Skrypty: `audit/build_candidate_table.py`, `audit/verify_l2_edges.py`, `audit/verify_lag_consistency.py`.
- Wyniki w `audit/table/`:
  - `candidates.csv`: 1285 wierszy = 1276 + 9 z `manifest_known_drive_extra`; kolumny `group_strict`, `group_conservative`, flagi, `action`, `binary_hint`, `binary_source`, `ast_flag`;
  - `edges.tsv`, `rejected_copies.tsv`, `components.tsv`, `l2_verify.tsv`, `l2_lagcons.tsv`, `unknown_binary.tsv`, `ast_screen.tsv`, `REPORT.md`.

- **L2 (korelacja przebiegu ≥ 0.5) nie dowodzi kopii.**
  - Wrzeciono 7200 RPM ma kwarcowo stabilizowane 120 Hz. Harmoniczne 240/360/480/960 Hz i brum sieci dają r = 0.5–0.93 między różnymi dyskami (np. 13 filmów TheDragonFire123 z różnymi modelami).
  - Test rozstrzygający to spójność przesunięcia: krótszy plik w oknach 2.5 s, dla każdego okna `lag − offset`, odsetek okien w ±20 ms od mediany.
    - 4 jednoznaczne kopie: 1.00 (samsung mp3/wav, `wd_loud_clicking`, `seagate_laptop_clicking`↔`utj`, Tri-State).
    - 70 par różnych dysków: ≤ 0.20.
  - Z 51 krawędzi L2 potwierdzone są tylko 4 (86box ×2, `seagate_laptop`↔`utj`, deervo teac 0.5). 47 ma status „niepotwierdzone”: łączy tylko `group_conservative`.
  - Wspólnego intra kanału nie ma: okna 0–2 s ze 150 par filmów mają medianę r = 0.10.
- **Para M6 z projektu** `acs_seagate_seized_spindle_motor_m4a` ↔ `seagate_barracuda_seized_stiction`:
  - test jej nie potwierdza: okna z r 0.84–0.90 mają rozrzucone przesunięcia;
  - to sygnał stacjonarny, więc test nie rozstrzyga, czy to kopia, czy ten sam ton;
  - wspólny `drive_id` zostaje (bezpieczne).
- **Kopie do odrzucenia: 4** (wcześniej podawałem 11; 5 z tamtych to inne nagrania tych samych dysków, a nie kopie):
  - odrzucamy: `freesound_116033` i `466711` (identyczne z `data/raw`), `tristate_beep_0` (L4 0.79), `yt_utj_qIJBAJA_0` (L4 0.74, przesunięcie spójne);
  - druga próbka Tri-State była odrzucona już przy zbieraniu;
  - `325704/5/6`, `637061`, `829469` dziedziczą `drive_id` z projektu.
- **Nierozstrzygnięte:** `yt_yOe3dqp_JwM_0` (vs `oe_pc_fan_turbulent_09`), `yt_zNIp2ME5TZU_1` i `yt_29R3bcb6y1I_0` (vs `freesound_718351`).
  - Przesunięcie jest niespójne (0.00), więc to nie kopia próbka w próbkę.
  - Nie da się jednak wykluczyć kopii sygnału stacjonarnego.
  - Do czasu odsłuchu: wspólna grupa z nagraniem projektu (`group_conservative`), nie odrzucać i nie rozdzielać.
- **Integracja: grupować po `group_conservative`** (977 grup; bezpieczne dla przecieku, kosztuje tylko balans foldów).
  - Zawiera huby, które po odsłuchu można rozbić:
    - 13 dysków TheDragonFire123 + `cjpQURxNsSI` + `freesound_704852` (15 plików);
    - `mMFEn9ydykg_2` (4 s) z 7 nagraniami różnych dysków (13);
    - toshiba/„Beeping Sound” przez L4 0.55–0.7 (21).
  - `group_strict` (1018 grup) uwzględnia tylko potwierdzone kopie.
- **Odsłuch (przygotowane):**
  - `audit/listen/zone055/`: 17 par L4 0.55–0.6, środek plików; dla prędkości ≠ 1 dodatkowo warianty `_Bx<f>` i `_Bdiv<f>` z przeskalowanym B;
  - `audit/listen/l2_aligned/`: 12 par wyrównanych według przesunięcia, w tym `x10`–`x12` dla nierozstrzygniętych;
  - `audit/listen/ast_flags/`: 21 okien z mową lub muzyką według AST spoza YouTube (Silero nie wykrył tam mowy): rlab ×7, `elektroda_54`, `freesound_411735`, `commons_danielw_8gb_amigaone_copy`, `ia_nintariman_death_of_a_hard_drive` (muzyka 0.59; konto muzyka, możliwy sound design). YouTube przeszedł AST (Music ≥ 0.2, Speech ≥ 0.25) już przy zbieraniu.
- **Muzyka w opisach (do odsłuchu):**
  - `yt_1nzUMAbAudw_0/1`: „Muzyka: własna i bank muzyki Front Music”;
  - `yt_OBt2s0zVwV4_0`: TheDragonFire123, „the music in this video”;
  - `yt_b-LBsvN1jCs_0`: soundtrack Lotus III;
  - nieznany „わかる人にはわかる、HDDの恐怖の音” (PCテクニカ): „BGM”.
- **`unknown` → `binary_hint`** (Qwen 3.8 extract z tytułu, opisu i dowodu etykiety, kontrola regułą słów kluczowych; `class_hint` bez zmian):
  - 387 plików: FAULTY 251 (185 zgodne z regułą), HEALTHY 31, UNCLEAR 105;
  - wyrywkowo 8 sporów: LLM miał rację w 7.
  - Podział FAULTY z opisu: objaw słyszalny 146 plików / 117 grup; bez opisu objawu 88 / 73; bez objawu dźwiękowego (dead from the box, failing bez szczegółów) 17 / 11.
  - Uwaga: awaria bez słyszalnego objawu w ewaluacji CV liczy się jako pominięcie i zaniża czułość.
- **Przyrost** (bez 4 kopii; grupy strict ≈ dyski, górna granica):

  | | Projekt | Kandydaci |
  |---|---:|---:|
  | Zdrowe | 44 dyski | ~471 grup, 6.2 h (TheDragonFire123 ~150; 124 pętle emulatorów z `datasets/` = 49 grup) |
  | Awarie z typem (clicking/scratching/beeping) | 135 dysków | 262 grupy (305 plików) |
  | Awarie tylko z opisu, objaw słyszalny | — | 117 grup |
  | Awarie tylko z opisu, objaw nieopisany / bez objawu | — | 73 / 11 grup |
  | Niejasne | — | 94 grupy, 0.6 h |

- **Pasmo a klasa** (po scaleniu, bez `unknown`): pasmo < 8 kHz ma 9% zdrowych (60/634) i 15% awarii (68/455); bez TheDragonFire123: 12% vs 15%. Wśród awarii: beeping 24%, scratching 20%.
- **TheDragonFire123:**
  - 177 segmentów (175 normal), 168 filmów, około 1/3 zdrowych dysków po scaleniu;
  - `hf_share` niższy niż u innych zdrowych (mediana 0.0008 vs 0.0032);
  - opcje: (a) limit wagi kanału w samplerze; (b) kanał jako jedna grupa, co psuje stratyfikację foldów.

### Do zrobienia
- [ ] Odsłuch: `audit/listen/zone055/` (17), `l2_aligned/` (12), `ast_flags/` (21), 4 filmy z muzyką w opisie; decyzja o hubach (TheDragonFire123/`cjpQ`, `mMFEn9ydykg_2`, toshiba/„Beeping Sound”) oraz `yOe3dqp_JwM_0`/`zNIp2ME5TZU_1`/`29R3bcb6y1I_0`.
- [ ] Decyzja: czy awarie tylko z opisu z objawem słyszalnym (117 grup) wchodzą do ewaluacji binarnej CV; do treningu 4-klasowego potrzebny typ.
- [x] Decyzja: 124 pętle emulatorów z `datasets/` (86box, deervo, hddsynth); obecnie HDDSynth tylko w train. *(Decyzja użytkownika 2026-12-21: tylko `train`, nigdy w ewaluacji; wdrożyć przy regeneracji „Integracja”.)*
- [ ] Decyzja: bias kanału TheDragonFire123 (opcja a lub b wyżej).
- [x] Decyzja: pasmo (filtr 8 kHz dla wszystkich nagrań albo ablacja w CV). *(Decyzja użytkownika 2026-12-21: ablacja w CV, bez zmian enkodera do tego czasu; wdrożyć przy regeneracji „Integracja”.)*
- [ ] Odsłuch: `unknown` z `binary_hint` UNCLEAR (105) i sporne LLM/reguła (`binary_source` `*_kw_disagree`, 145), qT5PxfwpOTE, t_aFzI0kwKQ, WAR8kMPrZJs, AB89cJ0jHI4.
- [ ] *(2026-12-29 częściowo: usunięcia i zmiany etykiet wdrożone razem z nową CV; 1276 zebranych nagrań NIE jest jeszcze włączonych.)* Integracja (za zgodą użytkownika): jedna regeneracja datasetu (cięcia + usunięcia + nowe dane), aktualizacja `data/recording_drive_map.csv`, `scripts/check_near_duplicates.py`, testy, nowa CV po dyskach.
- [ ] Przed treningiem z nagraniami kontaktowymi: balans `mic_type` między klasami i ablacja z/bez kontaktowych w CV.

### Decyzje użytkownika
- [x] 9 plików z emulatorów SSD ma fałszywe etykiety awarii (to zdrowe dyski: `github_clicker_loop_1..3` = Toshiba MG04A, deervo `fujitsu_mpg3204at`, `ibm_deskstar_75gxp`, `quantum_bigfoot` ×2 każdy; 7 z 9 w validate/test): przenieść do `normal` czy usunąć? *(Decyzja użytkownika 2026-12-21: przenieść do `normal`; wdrożyć przy regeneracji „Integracja”.)*
- [x] `freesound_137209` (prawdopodobnie zakłócenia EM, Akai MPC): usunąć? *(Decyzja użytkownika 2026-12-21: usunąć; wdrożyć przy regeneracji „Integracja”.)*
- [ ] `freesound_825619` („seamless loop”): zostawić?
- [ ] `freesound_272341` (Ghostcodex, pakiet może zawierać kopie Northwind): sprawdzić z Northwind. *(2026-12-19: brak dopasowania do żadnego nagrania projektu, w tym Northwind: nie ma go wśród par L2 > 0.5 (M6) ani wśród 80 najlepszych par L4 (próg listy 0.34, `audit/speed_calib.tsv`). Zostaje pytanie o obróbkę artystyczną.)*
- [x] Commit bieżących zmian na `audit/v6-prep`. *(2026-12-21: drzewo czyste poza `docx.zip`.)*

---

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
- [x] (2026-12-17) `docx/diagrams/fig6_evaluation_metrics.png`: nowy wykres generuje `scripts/plot_cv_metrics.py` z `cv_runs/cv_report_dsp_v2.json`. `docx/TECHNICAL_DOCUMENTATION.md` i PDF: przepisano rozdziały o zbiorze danych i ewaluacji (CV po dyskach, stare liczby wycofane), NFR-01/NFR-05 i baner stanu. Reszta dokumentu (architektura, trening) pochodzi z 25.11. PDF zbudowany pandoc + xelatex; brakujący szablon kolorów `PrimaryNavy`/`AccentBlue` zastąpiono nagłówkiem `-H` z własnymi definicjami, więc odcienie mogą się różnić od oryginału. Przebudowa: `cd docx && pandoc TECHNICAL_DOCUMENTATION.md -H pandoc_colors.tex -o TECHNICAL_DOCUMENTATION.pdf --pdf-engine=xelatex`. Nadal nieaktualne: `fig1_system_architecture.png` (388 plików, 6 840 tensorów; poza tym rysunek jest o ~24 pt za wysoki na stronę, tak jak w starym PDF) i FR-01 (6-etapowa kaskada fuzji, której aplikacja nie używa).
- [x] (2026-12-17) `AGENTS.md` §5: wyniki CV po dyskach, macierz testów z bieżącego uruchomienia; mapa plików §3 poprawiona (usunięte `fineTuning.md`/`NOTES.md`, dodane nowe testy i skrypty CV).
- [x] `fineTuning.md`: nieaktualne. Plik usunięto w `9987fb6` (2026-11-25); wycofanie 84.63% jest w README, AGENTS.md §5 i TECHNICAL_DOCUMENTATION.
- [ ] Rozważyć usunięcie `synth_*` z klasy `normal` także w `train` (dziś 17% masy klasy przez `--normal-composition`), bo to sygnał „syntetyk = zdrowy”, którego nie ma w terenie. Decyzja użytkownika; sprawdzić w CV, nie na `test`.

---

## [P0] Trening, kalibracja i weryfikacja modelu `smpc_v6` na oczyszczonym datasecie

### Kontekst
Po audycie i czyszczeniu nagrań (`ml/prepare_audio_dataset.py` + `ml/hdd_audio_encoder.py`):
- usunięto **11** nagrań nie-HDD / foley / syntetyków / mikrofonów kontaktowych / duplikatów (w tym przeciek `train <-> test`: `freesound_272347` <-> `hitachi_laptop_60gb_nospin_buzzing`),
- poprawiono klasyfikację **4** plików (`wd_5000gb_slowclicking_spindown` -> `clicking`; `freesound_71929`, `freesound_637063`, `freesound_825619` -> `normal`),
- odizolowano pliki `github_hdds_*` (oryginalne nagrania `HDDSynth`, liczone jako `real`) wyłącznie do `train`.

*(Historyczne, sprzed regeneracji 2026-12-16; obecnie 4 248 = 3 788 / 170 / 290.)* Nowy `dataset_encoded/` liczy **4 300 tensorów `.npy`** (`train = 3 908` / 248 plików, `validate = 167` / 25 plików, `test = 225` / 40 plików: 142 awarie, 83 sprawne). Obecny model produkcyjny `smpc_v5_calibrated` był trenowany przed czyszczeniem (inne przetasowanie grup), więc na nowym `dataset_encoded/test` osiąga `Recall = 61.27%`, `Precision = 89.69%`, ale `FPR = 12.05%` (`> 10.0%`). Konieczne jest czyste przetrenowanie `smpc_v6` od zera.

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
- [ ] **Ablacja na v6:** CNN-only vs pełna fuzja `hybrid_acoustic_sentinel.py`. *(2026-12-17: v6 odrzucony; do decyzji, czy robić ablację na logitach CV, `cv_runs/*/session_logits.csv`.)* Fuzję przenosimy do Javy tylko przy realnym zysku FPR/czułości; inaczej Python upraszczamy do progu z aplikacji.
- [ ] **Niezależny holdout** nagrany docelowym telefonem (liczba dysków: do ustalenia z użytkownikiem). Nieużywany przy żadnej decyzji. *(2026-12-22: ścieżka zbierania gotowa: zapis sesji + etykieta w aplikacji → eksport ZIP → `scripts/import_phone_sessions.py`; dyski dzielone między holdout a bazę.)* *(2026-12-29: eksport usunięty z aplikacji, więc zbieranie wymaga osobnego builda z `80d6cc2` albo innej metody nagrywania.)*
- [ ] **Kalibracja progu RMS** (`0.0015–0.002`) na nagraniach z telefonu.
- [ ] **Android na telefonie:** potwierdzić 5 okien na sesję. Osobny wątek inferencji tylko jeśli `AudioRecord` nadal gubi próbki. Zero GC Churn i decymator po v6.

**Kryteria akceptacji v6 (decyzja 2026-12-16):** poziom nagrania (5 okien), bootstrap 95% CI po fizycznych dyskach/nagraniach. Minima robocze: **FPR ≤ 5%** i **czułość wykrycia awarii ≥ 85%**.

### Lista kontrolna wykonania

*(2026-12-29: lista NIEAKTUALNA, `smpc_v6` odrzucony 2026-12-17; zostaje jako wzór kroków dla następnego modelu.)*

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
- [x] **M4 – mapa dysków:** kod gotowy (2026-12-16): `load_drive_map` rzuca przy braku pliku/kolumn `plik`, `drive_id`; RNG per klasa (`random.Random(f"{seed}:{cls}")`); testy z `drive_map={}`. Mapa zacommitowana w `5fcec0f`.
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
- [x] **`model_cnn.py`** (`ba3dca6`; L5 do decyzji, zob. wyżej):
  - `_load_from_state_dict` obchodzi `strict=True` i tworzy `zeros_like` na urządzeniu checkpointu (L5);
  - walidacja H/W = (128, 259) (L10);
  - ostrzeżenie, gdy `normal_logit_bias` jest kalibrowany przy wyłączonym `use_open_set` (L6).
- [x] **`train_cnn` / `dataset_pytorch`** (`ba3dca6`):
  - `drop_last`, gdy `len % batch_size == 1` (L11);
  - `try/finally` od `train_ds.augment = False` (L13);
  - `worker_init_fn` oparty na `torch.initial_seed()`;
  - `normal_weight_cap` tylko dla klasy normal;
  - walidacja kształtu i NaN w `HddNpyDataset`;
  - błąd, gdy val/test ma klasę spoza train (L15).
- [x] **`hdd_audio_encoder.py`** (`ba3dca6`: wszystko poza L14; 2026-12-21: L14 jako `--quota-mode largest_remainder` (domyślnie `floor`, podział bit w bit jak manifest 313/313); włączyć przy regeneracji „Integracja”, tryb zapisywany w manifeście):
  - kwoty grup przez `round` lub największą resztę; klasa z mniej niż 3 grupami → train z ostrzeżeniem (L14);
  - `sr != TARGET_SR` → `ValueError`;
  - `normalize_tensor_zscore`: `moveaxis` i `nan_to_num` jak w Javie;
  - wykrywanie kolizji nazw `{stem}_chunkNNN`;
  - regexy kluczy grup (L16).
- [x] **`prepare_audio_dataset.py`** (`ba3dca6`):
  - licznik błędów i `sys.exit(1)` zamiast cichych `except` (L17); błąd parsowania `speech_vad_results.json` ma być fatalny;
  - walidacja `category_hint`;
  - blokada odrzuconych ID Freesound we wszystkich katalogach;
  - usunąć `check_and_boost_audio` (martwy kod, łamie zasadę „gate before gain”).
- [x] **Ensemble** (`ba3dca6`):
  - `train_ensemble` i `compare_ensembles` ujednolicić z `train_cnn`;
  - ranking na validate, nie na test;
  - sprawdzanie, czy `fused_ensemble_model.pt` pasuje do członków;
  - `seeds=[]` → `ValueError`;
  - przekazywać `use_smpc`.
- [x] **`dsp_adversarial_guard.py`** (`ba3dca6`):
  - `np.asarray` zamiast `np.array(copy=False)`;
  - opcjonalny parametr `classes=`;
  - `nan_to_num` na wejściu `probs`.
- [x] **Dokumentacja** (2026-12-17):
  - liczby tensorów: według `dataset_encoded/split_manifest.json` i plików na dysku jest 4 248 (3 788 / 170 / 290, 313 nagrań). AGENTS.md i README były poprawne. Wcześniejsza notka „4 318: 3 938 / 133 / 247” opisywała split, z którego trenowano v6, a nie obecny `dataset_encoded/`;
  - `github_hdds_*` to oryginalne nagrania HDDSynth, nie syntetyki. Poprawić opis w enkoderze i w kontekście wyżej; sampler i test liczą je poprawnie jako `real`.

---

## [Ustalenie 2026-12-17] Trening GPU-resident jako domyślny

- **Kary SMPC `sum` vs `mean`:** sprawdzono na jednym foldzie (fold 0, powt. 0, seed 777; `cv_runs/exp_weak_smpc/`). Kary 12× i 54× słabsze (= `mean` z lambdami v5) podnoszą `inter_cos` z 0.101 do 0.221. Pole pod krzywą FPR–czułość bez zmian (0.794 vs 0.790). Czułość przy FPR ≤ 10%: −3.3 pp (CI −21.5…+14.8). Bez pełnej CV; zostaje `sum`.
- **Wąskie gardło treningu było na CPU:** SpecAugment per próbka i składanie batchy w głównym wątku (`num_workers=0`), ok. 8.5 rdzenia, karta słabo obciążona.
- **Rozwiązanie:** `GpuResidentLoader` + `spec_augment_batch` w `ml/dataset_pytorch.py`. Cały train/validate foldu trafia do VRAM raz, SpecAugment działa wektorowo na GPU. Kolejność próbek jest z tego samego samplera, więc identyczna jak w DataLoaderze. **Domyślnie włączone** w `train_cnn.py`; `--no-gpu-resident` wraca do starej ścieżki. Fallback na CPU, gdy zbiór > 50% wolnej VRAM albo urządzenie to CPU.
- **Pomiar** (fold 0, przepis CV): 8.5 s zamiast 20.8 s na epokę (2.4×). Test: `tests/test_gpu_resident_loader.py` (11/11): kolejność próbek, `drop_last`, geometria i rozkład masek vs `SpecAugmentPyTorch`, szum/gain, determinizm.
- **Uwaga o porównywalności:** strumień losowy augmentacji jest inny niż w ścieżce CPU, więc wyniki nie są bit w bit takie same jak w CV z 2026-12-17 (A/B/C, v5, v6). Przy porównaniu nowego wariantu z A trzeba albo przeliczyć A domyślną ścieżką, albo trenować oba z `--no-gpu-resident`.
- [ ] Teraz CPU przestało być wąskim gardłem, więc warto sprawdzić 2–3 foldy równolegle w `scripts/cross_validate.py`.

---

## [P1 / Backlog] Dalsze usprawnienia po wdrożeniu `smpc_v6`
- [ ] **Selektywna kuracja `data/raw/harvested_freesound/` (32 pliki):** przegląd ręczny i włączenie wartościowych nagrań realnych dysków (np. `7200_RPM_20TB_server_disk_under_heavy_load`, `4-Disk_Storage_Server_Running`, `NAS_drive_running`, `Harddrive_2tb_failure`, `Old_crashed_hard_drive`) z jednoczesnym odfiltrowaniem SFX (`typewriter_sfx`, `CD_Sounds_2`, `long_chain_falling_on_hard_drive_and_fork`).
- [x] (2026-12-17) **Determinizm testów Android** (`RpmHarmonicsAnalyzerTest`, `DspEdgeCasesTest`): `Math.random()` → `java.util.Random(NOISE_SEED = 42)` tworzony w `@Before`. 133/133; obie klasy przechodzą też dla seedów 1, 7, 1234 i 99991. Pierwotnie: zastąpić niezasiane `Math.random()` w `test5400RpmDetection` / `test7200RpmDetection` deterministycznym `new java.util.Random(42)` w celu eliminacji sporadycznego flake'a w `testReleaseUnitTest`.
- [ ] **Odświeżenie komitetu 3 modeli (`ml/train_ensemble.py`):** przetrenować `ensemble_model_{1..3}` na oczyszczonym datasecie (obecne checkpointy zespołu pochodzą sprzed zmian SMPC/czyszczenia).
- [ ] **Porządek w Git:** po pozytywnej weryfikacji `smpc_v6` usunąć zbędne tymczasowe artefakty (jeśli występują, np. `docx.zip`) i utworzyć czysty commit zmian kodu oraz modeli produkcyjnych.
