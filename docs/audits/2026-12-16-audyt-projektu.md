# Audyt projektu Acoustic HDD Sentinel — 2026-12-16

Zakres: założenia (ADR-001, ADR-002, AGENTS.md), pipeline ML w Pythonie, aplikacja Android (Java 17), testy oraz praca agenta Antigravity (AGY) zapisana w commicie `9007820`.
Poprawki z audytu: commit `f8e1b06`. Wdrożenie decyzji użytkownika: zmiany po tym commicie (gałąź `audit/v6-prep`).

## Podsumowanie

Kod potoku jest w większości spójny: parytet tensora Python↔Java (`max_abs_diff = 6e-5`), eksport ONNX i synchronizacja assets działają poprawnie. Słabe są natomiast **dane i sposób oceny**:
- klasa `normal` składała się głównie z dźwięków innych niż dyski;
- ten sam fizyczny dysk trafiał do różnych splitów;
- zbiór testowy i holdouty były używane przy wyborze wariantów;
- wielkość zbiorów nie pozwala rozstrzygnąć deklarowanych progów jakości.

Liczby w `AGENTS.md` §5 i `README.md` są nieaktualne.

## Ustalenia

### Krytyczne

1. **Skład klasy `normal`.** Prawdziwe dyski stanowiły tylko 28% masy klasy w samplerze. Po 35% przypadało na syntetyki `synth_*` i tło `oe_*` (klawiatura, mlaskanie, gwizd, wentylator, buczenie). Train: 34 prawdziwe nagrania normal, 45 `synth_*`, 62 `oe_*`, 4 `github_hdds_*`. Validate i test: wyłącznie prawdziwe nagrania.
   *Stan:* **naprawione w kodzie** (decyzja 2026-12-16). Udziały: prawdziwe dyski 65%, `oe_*` 18%, `synth_*` 17%. Limit: 10% udziału na jeden fizyczny dysk. Wymaga nowego treningu.
2. **Kary SMPC zmienione z sumy na średnią** (swarm AGY 12:24). Separacja międzyklasowa osłabła 54×, ortogonalność 12× względem przepisu v5.
   *Stan:* **naprawione** (`f8e1b06`), test pilnuje domyślnego `reduction="sum"`.
3. **Zbiór test i holdouty wpływały na decyzje.** Bias `normal_logit_bias` dobrano pod bramkę „0/320 okien”. `test_computer_sound_rejection` wymusza decyzje na nagraniach ze splitu test.
   *Stan:* otwarte. Potrzebny niezależny holdout nagrany telefonem.
4. **Brak mocy statystycznej.**
   - Validate: 4/11/6/4 nagrań (beeping/clicking/normal/scratching). Test: 6/18/10/6.
   - FPR modelu produkcyjnego na nowym teście: 12% (10/83 okien), bootstrap po nagraniach [1%, 30%]. 9 z 10 fałszywych alarmów pochodzi z 2 nagrań.
   - Holdout „4-min study” to 4 dyski z jednej sesji, wszystkie 5400 rpm. Wynik 0/320 okien nie dowodzi FPR ≤ 1%.
   - Wszystkie progi OOD przycięte do 0.30.

   *Stan:* przyjęto nowe kryteria (niżej).

### Wysokie

5. **`dataset_encoded` jest starszy niż kod enkodera i generatora** (loop-pad, seeki, prefiks `oe_`). Model produkcyjny widział część obecnego validate/test: recall na validate 77.5%, na test 61.3%.
   *Stan:* regeneracja po zatwierdzeniu mapy dysków.
6. **`calibrate_and_evaluate.py` zerował `normal_logit_bias`**, po czym nadpisywał checkpoint.
   *Stan:* **naprawione** (`f8e1b06`), bias trafia też do `model_card.json`.
7. **Android: inferencja blokowała wątek `AudioRecord`.** Bufor był za mały, więc ginęły próbki, a piąte okno nie powstawało.
   *Stan:* **naprawione** (bufor ≥ 2 s, koniec sesji po zebraniu okien). Do potwierdzenia na telefonie.
8. **Ten sam fizyczny dysk w różnych splitach** pod różnymi nazwami. Według szkicu mapy dotyczy to 5 dysków w train i test:
   - Aesonlabs 1.5TB Seagate (Beeping i Clicking);
   - „Beeping Seagate”;
   - Freesound 829472/829473;
   - northwind `seagate_spindle_lock2`/`seagate_stuck_spindle`;
   - winchester 1993.

   *Stan:* szkic mapy `data/recording_drive_map.draft.csv` czeka na zatwierdzenie. Kod podziału obsługuje już grupowanie po `drive_id`.

### Średnie

- Piąte okno na Androidzie nie powstawało. **Naprawione.**
- Java nie odtwarza fuzji z `hybrid_acoustic_sentinel.py`. Używa progu `P(fault) ≥ 0.70` po strażniku i nie ma reguł crest/p_click, stall beep ani ambient_pc. *Decyzja:* ablacja na v6.
- Progi RMS. Python podbijał ciche pliki (RMS 0.0001–0.002) przed bramką ciszy, a Java bramkuje surowy sygnał. *Decyzja i stan:* bramka przed wzmocnieniem w obu potokach, wspólna stała 0.002. Kalibracja 0.0015–0.002 na nagraniach z telefonu.
- ADR-001 wymagał trimmingu `top_db=30`, którego nie wdrożono. *Decyzja i stan:* wykreślony z ADR.
- 5 skryptów w `tests/` zawsze kończyło się kodem 0. *Stan:* przeniesione do `scripts/` jako raporty.
- `DatasetAudioPipelineTest`:
  - test wentylatora przechodził na ciszy (plik 16 kHz stereo czytany jako 22050 mono). **Naprawione** fixture'em;
  - próg 0.65 zamiast 0.70;
  - strażnik dostaje log-Mel w dB;
  - test używa FP32, aplikacja INT8.
- Brak testu parytetu strażnika DSP Python↔Java.

### Niskie

- Brak Zero GC Churn w pętli nagrywania (~0.8 MB co 1.5 s).
- Model alternatywny bez pliku w assets. **Naprawione** (przycisk wyłączony).
- Słaby decymator 44.1→22.05 kHz: −4.4 dB przy 10 kHz.
- Granice pasm strażnika różnią się o 1 bin (Java `Math.round`).
- Nieaktualne `README.md`, `AGENTS.md` §5 i `model_card.json`. Rejestr źródeł **zaktualizowany** (358 plików w `data/raw`).
- Fałszywe ustalenie audytora AGY: `verify_cnn_model.py` świadomie testuje model bez SMPC.

## Działa poprawnie

- Parytet tensora Python↔Java (`max_abs_diff = 6e-5`, RPM 7/7).
- Eksport z `weights_only=True` i `strict=True`, zgodne SHA-256 assets.
- Rozłączność splitów po nazwach i MD5.
- Cykl życia `AudioRecord` i sesji ONNX.

## Lokalne modele Qwen

Cztery przeglądy Qwena (SMPC, numeryka, strażnik DSP, podział danych) nie wykryły żadnego z ustaleń krytycznych ani wysokich:
- zmianę kar SMPC z sumy na średnią Qwen uznał za zaletę;
- nie zauważył mieszania dysków między splitami ani składu klasy `normal`;
- pozostałe uwagi to propozycje `raise` na wartości niemożliwe z konstrukcji oraz fałszywa teza, że `.tolist()` psuje eksport ONNX.

Wniosek: Qwen nadaje się do prostych, weryfikowalnych zadań, nie do przeglądu matematyki modelu i danych. Zakaz pisania kodu przez agenta chmurowego zniesiono w `AGENTS.md` §7.1.

## Kryteria akceptacji v6 (decyzja 2026-12-16)

- Ocena na poziomie nagrania (sesja 5 okien), bootstrap 95% CI po fizycznych dyskach/nagraniach.
- Minima robocze: **FPR ≤ 5%**, **czułość wykrycia awarii ≥ 85%**.
- Holdout nagrany docelowym telefonem, nieużywany do żadnej decyzji.

## Kolejne kroki

Lista w `TODO.md`, sekcja „Blokery z audytu 2026-12-16”:
1. zatwierdzenie mapy dysków;
2. regeneracja zbioru;
3. trening `smpc_v6`;
4. ablacja fuzji;
5. holdout z telefonu;
6. kalibracja progu RMS;
7. weryfikacja 5 okien na telefonie.
