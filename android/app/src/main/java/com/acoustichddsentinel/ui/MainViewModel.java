package com.acoustichddsentinel.ui;

import android.app.Application;
import android.graphics.Bitmap;
import android.os.Looper;
import android.util.Log;

import androidx.annotation.NonNull;
import androidx.lifecycle.AndroidViewModel;
import androidx.lifecycle.LiveData;
import androidx.lifecycle.MutableLiveData;

import com.acoustichddsentinel.audio.AudioChunk;
import com.acoustichddsentinel.audio.AudioRecorder;
import com.acoustichddsentinel.audio.RawSessionAudio;
import com.acoustichddsentinel.audio.WavAudioSaver;
import com.acoustichddsentinel.data.DiagnosticModel;
import com.acoustichddsentinel.data.DiagnosticRepository;
import com.acoustichddsentinel.dsp.AudioPreprocessor;
import com.acoustichddsentinel.dsp.DspConstants;
import com.acoustichddsentinel.dsp.DspPhysicalGuard;
import com.acoustichddsentinel.dsp.RpmHarmonicsAnalyzer;
import com.acoustichddsentinel.dsp.SpectrogramImageSaver;
import com.acoustichddsentinel.ml.ClassificationResult;
import com.acoustichddsentinel.ml.ModelStrategyManager;
import com.acoustichddsentinel.ml.ModelType;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Główny ViewModel aplikacji w architekturze MVVM.
 * Koordynuje rejestrator AudioRecord, preprocesor DSP, silnik inferencyjny ONNX Runtime oraz bazę danych SQLite.
 */
public class MainViewModel extends AndroidViewModel {

    private static final String TAG = "MainViewModel";
    static final String SHORT_SCAN_ANNOTATION =
            " (Pomiar skrócony przez użytkownika — dla pełnej pewności zalecany pełny skan 9 s).";
    /** Adnotacja o oknach utraconych przez błąd analizy (wyjątek, HAL, timeout). */
    static final String INPUT_CLIPPING_ANNOTATION_FORMAT =
            " (Uwaga: przesterowanie mikrofonu (%.1f%% próbek) — odsuń telefon od dysku lub ścisz źródło i powtórz pomiar).";
    static final String AUDIO_GAP_ANNOTATION_FORMAT =
            " (Uwaga: utracono ok. %d ms nagrania (przepełnienie bufora mikrofonu); sklejka może udawać klik — zalecany ponowny pomiar).";
    static final String ERROR_WINDOWS_ANNOTATION_FORMAT =
            " (Uwaga: %d okn. pominięto z powodu błędu analizy — zalecany ponowny pomiar).";

    private static final String UNCONFIRMED_FAULT_MARKER = "wykryto oznaki awarii, bez potwierdzenia";
    /** Pojedyncze okno awarii bez potwierdzenia: werdykt się nie zmienia, ale użytkownik ma o nim wiedzieć. */
    static final String LONE_FAULT_ANNOTATION_FORMAT =
            " (Uwaga: w %d z %d okien " + UNCONFIRMED_FAULT_MARKER + " w pozostałych — zalecany ponowny pomiar).";
    /** Pełny skan: 5 okien (okna 0..4, 9 s). */
    static final int FULL_SCAN_WINDOWS = 5;

    private final MutableLiveData<DiagnosticUiState> uiState = new MutableLiveData<>(DiagnosticUiState.idle());
    private final MutableLiveData<List<DiagnosticModel>> historyList = new MutableLiveData<>(new ArrayList<>());
    /**
     * Jednorazowe komunikaty (Toast), które nie zmieniają stanu UI: np. nieudany zapis do historii
     * nie może zastąpić karty werdyktu ekranem błędu. Konsumowane przez {@link #consumeUserNotice()}.
     */
    private final MutableLiveData<String> userNotice = new MutableLiveData<>(null);

    private final AudioRecorder audioRecorder;
    private final AudioPreprocessor audioPreprocessor;
    private final RpmHarmonicsAnalyzer rpmHarmonicsAnalyzer;
    private final DspPhysicalGuard dspPhysicalGuard;
    private final DiagnosticRepository repository;
    private final ExecutorService backgroundExecutor;

    private final ModelStrategyManager modelStrategyManager;
    private final MutableLiveData<ModelType> selectedModelType;
    private final MutableLiveData<Boolean> rawAudioMode;

    private final AtomicBoolean isCleared = new AtomicBoolean(false);
    /** Bramka sesji: stare callbacki nie nadpisują stanu UI po anulowaniu (TODO: UI zawiesza się po anulowaniu). */
    private final SessionGate sessionGate = new SessionGate();
    /** Użytkownik ręcznie zatrzymał bieżącą sesję (stopRecording); jedyne źródło adnotacji „pomiar skrócony”. */
    private final AtomicBoolean userStoppedEarly = new AtomicBoolean(false);
    private final Object modelLock = new Object();
    /**
     * Stan aktywnego modelu bez blokowania wątku UI (metody ModelStrategyManager są synchronized,
     * a ładowanie ONNX trzyma ten zamek). null = gotowy, LOADING = w trakcie, inny tekst = błąd ładowania.
     */
    private volatile String modelLoadProblem = MODEL_LOADING;
    static final String MODEL_LOADING = "LOADING";

    public MainViewModel(@NonNull Application application) {
        super(application);
        this.audioRecorder = new AudioRecorder();
        boolean initialRawMode = com.acoustichddsentinel.audio.AudioPreferences.isRawAudioEnabled(application);
        this.audioRecorder.setRawAudioMode(initialRawMode);
        this.rawAudioMode = new MutableLiveData<>(initialRawMode);

        this.audioPreprocessor = new AudioPreprocessor();
        this.rpmHarmonicsAnalyzer = new RpmHarmonicsAnalyzer();
        this.dspPhysicalGuard = new DspPhysicalGuard();
        this.repository = new DiagnosticRepository(application);
        this.backgroundExecutor = Executors.newSingleThreadExecutor();
        this.modelStrategyManager = new ModelStrategyManager(application);
        this.selectedModelType = new MutableLiveData<>(modelStrategyManager.getActiveModelType());

        // Asynchroniczne załadowanie aktywnego modelu ONNX
        loadModelAsync();

        loadHistory();
    }

    /** Ładuje aktywny model w tle; po błędzie wołane ponownie przy próbie startu skanu. */
    private void loadModelAsync() {
        modelLoadProblem = MODEL_LOADING;
        submitBackgroundTask(() -> {
            synchronized (modelLock) {
                if (isCleared.get()) {
                    return;
                }
                try {
                    modelStrategyManager.loadActiveModel();
                    modelLoadProblem = null;
                    Log.i(TAG, "Aktywny model (" + modelStrategyManager.getActiveModelType() + ") zainicjalizowany pomyślnie.");
                } catch (Exception e) {
                    Log.e(TAG, "Błąd inicjalizacji modelu ONNX", e);
                    modelLoadProblem = "Błąd ładowania modelu ONNX: " + e.getMessage();
                    if (!isCleared.get()) {
                        uiState.postValue(DiagnosticUiState.error("Błąd ładowania modelu ONNX: " + e.getMessage()));
                    }
                }
            }
        });
    }

    private void submitBackgroundTask(Runnable task) {
        if (isCleared.get() || backgroundExecutor.isShutdown()) {
            return;
        }
        try {
            backgroundExecutor.execute(task);
        } catch (RejectedExecutionException ignored) {
            // ViewModel został już wyczyszczony
        }
    }

    private void updateUiState(DiagnosticUiState newState) {
        if (Looper.myLooper() != null && Looper.myLooper() == Looper.getMainLooper()) {
            uiState.setValue(newState);
        } else {
            uiState.postValue(newState);
        }
    }

    /** Publikuje stan UI tylko dla aktualnej sesji (sprawdzenie i postValue atomowo względem cancelRecording). */
    private void postIfCurrent(long sessionId, DiagnosticUiState state) {
        if (isCleared.get()) {
            return;
        }
        sessionGate.runIfCurrent(sessionId, () -> uiState.postValue(state));
    }

    public LiveData<ModelType> getSelectedModelType() {
        return selectedModelType;
    }

    public ModelType getActiveModelType() {
        synchronized (modelLock) {
            return modelStrategyManager.getActiveModelType();
        }
    }

    public void setModelType(ModelType modelType) {
        if (modelType == null || isCleared.get()) {
            return;
        }
        DiagnosticUiState currentState = uiState.getValue();
        if (currentState != null && (currentState.getStatus() == DiagnosticUiState.Status.RECORDING
                || currentState.getStatus() == DiagnosticUiState.Status.PROCESSING)) {
            Log.w(TAG, "Zignorowano przełączenie modelu na " + modelType + " w trakcie skanu (" + currentState.getStatus() + ")");
            return;
        }
        submitBackgroundTask(() -> {
            synchronized (modelLock) {
                if (isCleared.get()) {
                    return;
                }
                ModelType previousType = modelStrategyManager.getActiveModelType();
                if (modelType == previousType) {
                    return;
                }
                modelLoadProblem = MODEL_LOADING;
                try {
                    modelStrategyManager.setModelType(modelType);
                    modelStrategyManager.loadActiveModel();
                    modelLoadProblem = null;
                    selectedModelType.postValue(modelType);
                    Log.i(TAG, "Załadowano nowy model po przełączeniu: " + modelType);
                } catch (Exception e) {
                    Log.e(TAG, "Błąd ładowania modelu po przełączeniu: " + modelType, e);
                    // setModelType zamknął poprzedni detektor: po powrocie trzeba go załadować ponownie,
                    // inaczej kolejny skan klasyfikowałby niezaładowanym modelem.
                    String revertProblem = null;
                    try {
                        modelStrategyManager.setModelType(previousType);
                        modelStrategyManager.loadActiveModel();
                    } catch (Exception revertError) {
                        Log.e(TAG, "Nie udało się przywrócić modelu: " + previousType, revertError);
                        revertProblem = "Błąd ładowania modelu ONNX: " + revertError.getMessage();
                    }
                    modelLoadProblem = revertProblem;
                    if (!isCleared.get()) {
                        selectedModelType.postValue(previousType);
                        // Komunikat, nie stan ERROR: nie zastępuje karty ostatniego werdyktu.
                        userNotice.postValue("Błąd ładowania wybranego modelu: " + e.getMessage());
                    }
                }
            }
        });
    }

    public ModelStrategyManager getModelStrategyManager() {
        return modelStrategyManager;
    }

    public LiveData<Boolean> getRawAudioMode() {
        return rawAudioMode;
    }

    public boolean isRawAudioMode() {
        return Boolean.TRUE.equals(rawAudioMode.getValue());
    }

    public void setRawAudioMode(boolean enabled) {
        audioRecorder.setRawAudioMode(enabled);
        com.acoustichddsentinel.audio.AudioPreferences.setRawAudioEnabled(getApplication(), enabled);
        rawAudioMode.postValue(enabled);
        Log.i(TAG, "Zmieniono tryb czystego toru RAW: " + enabled);
    }

    public LiveData<DiagnosticUiState> getUiState() {
        return uiState;
    }

    public LiveData<List<DiagnosticModel>> getHistoryList() {
        return historyList;
    }

    /** Jednorazowy komunikat dla użytkownika (Toast); null = brak. */
    public LiveData<String> getUserNotice() {
        return userNotice;
    }

    /** Wywoływane przez widok po wyświetleniu komunikatu, by nie pokazać go ponownie po rekonfiguracji. */
    public void consumeUserNotice() {
        userNotice.setValue(null);
    }

    /**
     * Komunikat blokujący start skanu, gdy model nie jest gotowy (czysta funkcja).
     *
     * @param loadProblem null = model gotowy, {@link #MODEL_LOADING} = ładowanie w toku, inny tekst = błąd ładowania
     * @return null, gdy skan może wystartować; inaczej komunikat błędu
     */
    static String modelNotReadyMessage(String loadProblem) {
        if (loadProblem == null) {
            return null;
        }
        if (MODEL_LOADING.equals(loadProblem)) {
            return "Model AI (ONNX) jest jeszcze ładowany. Spróbuj ponownie za chwilę.";
        }
        return loadProblem;
    }

    /** Komunikat po nieudanym zapisie diagnozy do historii (czysta funkcja). */
    static String historySaveFailedMessage(String dominantClass) {
        return "Diagnoza (" + dominantClass + ") nie została zapisana w historii: błąd bazy danych.";
    }

    /**
     * Uruchamia adaptacyjną procedurę diagnozy strumieniowej:
     * - Strumieniowa rejestracja audio mikrofonem sprzętowym
     * - Wnioskowanie w locie co 1.5 sekundy (od t = 3.0s)
     * - Paradygmat binarny: P(fault) = P(beeping) + P(clicking) + P(scratching) >= 0.70
     * - Werdykt USZKODZONY po >= 2 oknach z P(fault) >= 0.70 (lub z 1 okna przy ręcznym skróceniu 3.0-4.4s)
     * - Do 5 okien weryfikacyjnych (max ~9.0s) z głosowaniem konsensusowym
     *
     * @param hddName nazwa lub model badanego dysku HDD
     */
    public void startDiagnosis(String hddName) {
        startDiagnosis(hddName, 9);
    }

    /**
     * Uruchamia procedurę diagnozy z określonym maksymalnym czasem nasłuchu.
     *
     * @param hddName    nazwa lub model badanego dysku HDD
     * @param maxSeconds maksymalny czas nasłuchu (np. 9 sekund dla 5 okien)
     */
    public void startDiagnosis(String hddName, int maxSeconds) {
        if (isCleared.get() || audioRecorder.isRecording()) {
            return;
        }
        DiagnosticUiState currentState = uiState.getValue();
        if (currentState != null && (currentState.getStatus() == DiagnosticUiState.Status.RECORDING
                || currentState.getStatus() == DiagnosticUiState.Status.PROCESSING)) {
            return;
        }

        final String effectiveHddName = (hddName == null || hddName.trim().isEmpty())
                ? "HDD Generic"
                : hddName.trim();

        // Bez tego skan trwałby 9 s i kończył się „Brak danych” (każde okno rzuca wyjątek w classifyChunk).
        String notReady = modelNotReadyMessage(modelLoadProblem);
        if (notReady != null) {
            updateUiState(DiagnosticUiState.error(notReady));
            if (!MODEL_LOADING.equals(modelLoadProblem)) {
                loadModelAsync(); // ponów ładowanie; kolejne stuknięcie wystartuje skan
            }
            return;
        }

        final long sessionId = sessionGate.begin();
        userStoppedEarly.set(false);
        // Bufor tensora na sesję: okna jednej sesji przetwarzane są sekwencyjnie na jednym wątku inferencji
        // (WindowInferencePipeline),
        // a tensor nie jest przechowywany po classifyChunk/sanitizeProbabilities. Osobny bufor na sesję
        // chroni przed nakładaniem się spóźnionego callbacku anulowanej sesji z nową.
        final float[] sessionFlatTensor = new float[DspConstants.TENSOR_FLAT_SIZE];
        final int[] errorWindowCountContainer = new int[1];
        final int[] lostAudioMsContainer = new int[1];
        final float[] inputClippingContainer = new float[1];
        final RawSessionAudio[] rawSessionContainer = new RawSessionAudio[1];
        // postValue (jak IDLE w cancelRecording): niedostarczony IDLE poprzedniej sesji zostaje zastąpiony, a nie odwrotnie.
        postIfCurrent(sessionId, DiagnosticUiState.recording(0, maxSeconds * 1000, 0.0f, "Słucham dźwięków dysku... Zbliż telefon do HDD"));

        // synchronizedList: po timeoucie finish() spóźniony wątek inferencji może jeszcze dopisywać
        List<ClassificationResult> windowResults = java.util.Collections.synchronizedList(new ArrayList<>());
        List<AudioChunk> windowChunks = java.util.Collections.synchronizedList(new ArrayList<>());
        final List<Boolean> silentWindows = new ArrayList<>();
        final String[] detectedRpmContainer = new String[1];
        final boolean[] hasAnomalyContainer = new boolean[1];
        final ClassificationResult[] bestAnomalyContainer = new ClassificationResult[1];
        final AudioChunk[] repChunkContainer = new AudioChunk[1];
        final int[] faultWindowCountContainer = new int[1];
        final int[] ambientOodWindowCountContainer = new int[1];
        final int[] silenceWindowCountContainer = new int[1];
        final float[] maxRawRmsContainer = new float[]{-1.0f};
        final String[] activeStatusMessage = new String[]{"Rejestracja wycinka bazowego (min. 3.0s)..."};

        audioRecorder.startAdaptiveListening(maxSeconds, new AudioRecorder.AdaptiveStreamCallback() {
            @Override
            public void onProgress(int elapsedMs, int maxMs, float currentRms) {
                if (isCleared.get() || !sessionGate.isCurrent(sessionId)) {
                    return;
                }
                if (elapsedMs < 3000) {
                    activeStatusMessage[0] = "Rejestracja wycinka bazowego (min. 3.0s)...";
                }
                postIfCurrent(sessionId, DiagnosticUiState.recording(elapsedMs, maxMs, currentRms, activeStatusMessage[0]));
            }

            @Override
            public boolean onWindowReady(int windowIndex, AudioChunk chunk) {
                if (isCleared.get() || !sessionGate.isCurrent(sessionId)) {
                    return true;
                }
                try {
                    float[] samples = chunk.getSamples();
                    RpmHarmonicsAnalyzer.RpmResult rpmRes = rpmHarmonicsAnalyzer.analyzeChunk(samples);
                    if (rpmRes.hasRotation && rpmRes.detectedRpm != null) {
                        detectedRpmContainer[0] = rpmRes.nominalRpm + " RPM";
                    }

                    // M1: usunięto zbędne extractLogMelForVisualization(samples) - parametr zNormLogMel jest nieużywany
                    float[] flatTensor = sessionFlatTensor;
                    audioPreprocessor.processAudioChunkToFlatTensor(samples, flatTensor);
                    ClassificationResult res;
                    synchronized (modelLock) {
                        if (isCleared.get() || !sessionGate.isCurrent(sessionId)) {
                            return true;
                        }
                        res = modelStrategyManager.classifyChunk(flatTensor);
                    }

                    // Pobranie surowych prawdopodobieństw z modelu ONNX
                    float[] rawProbs = new float[]{
                            res.getProbabilities().getOrDefault("beeping", 0f),
                            res.getProbabilities().getOrDefault("clicking", 0f),
                            res.getProbabilities().getOrDefault("normal", 0f),
                            res.getProbabilities().getOrDefault("scratching", 0f)
                    };

                    // Zastosowanie fizycznego strażnika DSP (twarde weta dla szumów wentylatorów, clippingu, OOD itp.)
                    DspPhysicalGuard.SanitizationResult guardResult = dspPhysicalGuard.sanitizeProbabilities(
                            rawProbs, samples, flatTensor, rpmRes, chunk.getRawRms(), chunk.getRawSamples()
                    );
                    if (guardResult.rawRms > maxRawRmsContainer[0]) {
                        maxRawRmsContainer[0] = guardResult.rawRms;
                    }
                    if (guardResult.isSilenceGate) {
                        silenceWindowCountContainer[0]++;
                    }
                    if (isAmbientOodWindow(
                            guardResult.isAerodynamicFanOrPurifier
                                    || guardResult.isCityTrafficNoise
                                    || guardResult.isCoilWhine
                                    || guardResult.isPeriodicMetronome,
                            guardResult.isSilenceGate, rawProbs, guardResult.sanitizedProbs)) {
                        ambientOodWindowCountContainer[0]++;
                    }
                    float[] sanProbs = guardResult.sanitizedProbs;
                    Map<String, Float> sanProbsMap = new HashMap<>();
                    sanProbsMap.put("beeping", sanProbs[0]);
                    sanProbsMap.put("clicking", sanProbs[1]);
                    sanProbsMap.put("normal", sanProbs[2]);
                    sanProbsMap.put("scratching", sanProbs[3]);

                    // Agregacja prawdopodobieństwa awarii mechanicznej: P(fault) = P(beeping) + P(clicking) + P(scratching)
                    float faultProbability = sanProbs[0] + sanProbs[1] + sanProbs[3];
                    boolean isFaultWindow = (faultProbability >= 0.70f);

                    String dominantClass = "normal";
                    float confidence = sanProbs[2];

                    if (isFaultWindow) {
                        faultWindowCountContainer[0]++;
                        if (sanProbs[0] >= sanProbs[1] && sanProbs[0] >= sanProbs[3]) {
                            dominantClass = "beeping";
                            confidence = sanProbs[0];
                        } else if (sanProbs[1] >= sanProbs[0] && sanProbs[1] >= sanProbs[3]) {
                            dominantClass = "clicking";
                            confidence = sanProbs[1];
                        } else {
                            dominantClass = "scratching";
                            confidence = sanProbs[3];
                        }
                    }

                    ClassificationResult sanitizedRes = new ClassificationResult(
                            dominantClass, confidence, sanProbsMap, isFaultWindow,
                            res.getInferenceTimeMs(), detectedRpmContainer[0], null
                    );

                    windowResults.add(sanitizedRes);
                    silentWindows.add(guardResult.isSilenceGate); // ten sam indeks co windowResults
                    windowChunks.add(chunk);

                    if (repChunkContainer[0] == null) {
                        repChunkContainer[0] = chunk;
                    }

                    if (isFaultWindow) {
                        hasAnomalyContainer[0] = true;
                        if (bestAnomalyContainer[0] == null || confidence > bestAnomalyContainer[0].getConfidence()) {
                            bestAnomalyContainer[0] = sanitizedRes;
                            repChunkContainer[0] = chunk;
                        }
                    }

                    int nRes = windowResults.size();
                    // Okno odrzucone bramką ciszy (P(normal) = 1.0 z definicji) nie jest dowodem sprawności.
                    boolean prev1Blocks = nRes >= 2 && (windowResults.get(nRes - 2).isAnomaly() || silentWindows.get(nRes - 2));
                    boolean prev2Blocks = nRes >= 3 && (windowResults.get(nRes - 3).isAnomaly() || silentWindows.get(nRes - 3));
                    EarlyStopReason stopReason = evaluateEarlyStop(
                            faultWindowCountContainer[0], isFaultWindow, rpmRes.hasRotation,
                            // Masa przeniesiona przez weto do normal nie jest dowodem sprawności (nie kończy skanu).
                            isFaultWindow ? confidence : Math.min(confidence, rawProbs[2]),
                            nRes, prev1Blocks, prev2Blocks, guardResult.isSilenceGate
                    );
                    switch (stopReason) {
                        case FAULT_CONFIRMED:
                            Log.i(TAG, "Early Stopping: Potwierdzono awarię w co najmniej 2 oknach (okno " + windowIndex + ", faultProb=" + (faultProbability * 100) + "%)");
                            return true;
                        case HEALTHY_WITH_ROTATION:
                            Log.i(TAG, "Early Stopping: Jednoznaczny stan sprawny z potwierdzoną rotacją RPM (" + (confidence * 100) + "%) w oknie " + windowIndex);
                            return true;
                        case HEALTHY_CONSENSUS:
                            Log.i(TAG, "Early Stopping: Konsensus 3 kolejnych okien sprawnych w oknie " + windowIndex);
                            return true;
                        case NONE:
                        default:
                            break;
                    }

                    if (windowIndex < 4 && !isCleared.get() && sessionGate.isCurrent(sessionId)) {
                        int nextWindow = windowIndex + 2;
                        activeStatusMessage[0] = "Słucham dalej dla potwierdzenia... (okno " + nextWindow + "/5)";
                        int elapsedMs = (windowIndex + 1) * 1500 + 1500;
                        postIfCurrent(sessionId, DiagnosticUiState.recording(
                                elapsedMs, maxSeconds * 1000, chunk.getRms(),
                                activeStatusMessage[0]
                        ));
                    }

                    return false; // Słuchamy dalej
                } catch (Exception e) {
                    Log.e(TAG, "Błąd analizy okna " + windowIndex, e);
                    errorWindowCountContainer[0]++;
                    return false;
                }
            }

            @Override
            public void onWindowsLost(int count) {
                errorWindowCountContainer[0] += count;
            }

            @Override
            public void onAudioGap(int lostMs) {
                lostAudioMsContainer[0] = lostMs;
            }

            @Override
            public void onInputClipping(float clippedFraction) {
                inputClippingContainer[0] = clippedFraction;
            }

            @Override
            public void onRawSessionAudio(RawSessionAudio audio) {
                rawSessionContainer[0] = audio;
            }

            @Override
            public void onStreamComplete(List<AudioChunk> evaluatedChunks, float overallRms, boolean stoppedEarly) {
                if (isCleared.get() || !sessionGate.isCurrent(sessionId)) {
                    return;
                }
                if (evaluatedChunks == null || evaluatedChunks.isEmpty()) {
                    postIfCurrent(sessionId, DiagnosticUiState.error("Nie zarejestrowano wystarczającej ilości danych audio."));
                    return;
                }

                // Odrzucenie bezwzględnej ciszy cyfrowej / braku kontaktu z mikrofonem
                if (overallRms < DspConstants.RMS_MIN_BOOSTABLE_THRESHOLD) {
                    postIfCurrent(sessionId, DiagnosticUiState.error(
                            String.format(java.util.Locale.US,
                                    "Brak sygnału mikrofonu (RMS: %.5f < %.4f). Upewnij się, że mikrofon nie jest zasłonięty i przyłóż telefon do obudowy HDD.",
                                    overallRms, DspConstants.RMS_MIN_BOOSTABLE_THRESHOLD)
                    ));
                    return;
                }

                // Adnotacja „pomiar skrócony” tylko przy ręcznym zatrzymaniu przez użytkownika
                // (nie przy early stop algorytmu ani przy oknach utraconych przez błąd).
                // Stop wciśnięty, gdy komplet okien jest już nagrany, niczego nie skraca.
                final boolean manualStop = isManuallyShortened(userStoppedEarly.get(), stoppedEarly,
                        windowResults.size() + errorWindowCountContainer[0]);
                String procMsg = stoppedEarly
                        ? "Potwierdzono stan dysku (Early Stopping) • Finalizowanie raportu..."
                        : (manualStop
                        ? "Zakończono pomiar skrócony (" + windowResults.size() + " okn.) • Finalizowanie raportu..."
                        : (errorWindowCountContainer[0] > 0
                        ? "Pomiar niepełny (" + windowResults.size() + " okn.) • Generowanie raportu..."
                        : "Zakończono pełny nasłuch 9.0s • Generowanie raportu..."));
                postIfCurrent(sessionId, DiagnosticUiState.processing(procMsg));
                finalizeDiagnostic(sessionId, effectiveHddName, new ArrayList<>(windowResults), new ArrayList<>(windowChunks), repChunkContainer[0],
                        hasAnomalyContainer[0], bestAnomalyContainer[0], detectedRpmContainer[0],
                        ambientOodWindowCountContainer[0], silenceWindowCountContainer[0], maxRawRmsContainer[0],
                        manualStop, errorWindowCountContainer[0], lostAudioMsContainer[0],
                        inputClippingContainer[0], rawSessionContainer[0]);
            }

            @Override
            public void onError(String message) {
                if (isCleared.get() || !sessionGate.isCurrent(sessionId)) {
                    return;
                }
                postIfCurrent(sessionId, DiagnosticUiState.error(message));
            }
        });
    }

    /**
     * Finalizuje badanie: agreguje prawdopodobieństwa, zapisuje prywatny spektrogram oraz wynik do bazy SQLite.
     */
    private void finalizeDiagnostic(long sessionId,
                                    String hddName,
                                    List<ClassificationResult> windowResults,
                                    List<AudioChunk> windowChunks,
                                    AudioChunk representativeChunk,
                                    boolean hasMechanicalAnomaly,
                                    ClassificationResult bestAnomalyResult,
                                    String detectedRpmOverall,
                                    int ambientOodWindowsCount,
                                    int silenceWindowsCount,
                                    float maxRawRms,
                                    boolean userStoppedEarlyFlag,
                                    int errorWindowCount,
                                    int lostAudioMs,
                                    float inputClippedFraction,
                                    RawSessionAudio rawSession) {
        submitBackgroundTask(() -> {
            if (isCleared.get() || !sessionGate.isCurrent(sessionId)) {
                return;
            }
            String specPath = null;
            String audioPath = null;
            boolean handedOver = false; // pliki przejęte przez wiersz historii
            try {
                if (windowResults.isEmpty() || representativeChunk == null) {
                    postIfCurrent(sessionId, DiagnosticUiState.error("Brak danych analitycznych do wystawienia diagnozy."));
                    return;
                }

                int numWindows = windowResults.size();
                FinalVerdict verdict = computeFinalVerdict(
                        windowResults, bestAnomalyResult, detectedRpmOverall,
                        ambientOodWindowsCount, silenceWindowsCount, maxRawRms,
                        userStoppedEarlyFlag, errorWindowCount, lostAudioMs, inputClippedFraction
                );

                if (isCleared.get() || !sessionGate.isCurrent(sessionId)) {
                    return;
                }

                // Generowanie spektrogramu Mel dla reprezentatywnego okna (zapis WYŁĄCZNIE prywatny - H10)
                float[][] logMel = audioPreprocessor.extractLogMelForVisualization(representativeChunk.getSamples());
                Bitmap specBitmap = SpectrogramImageSaver.createSpectrogramBitmap(logMel);
                specPath = SpectrogramImageSaver.saveSpectrogramPng(getApplication(), specBitmap, "spec_" + verdict.finalDominantClass);

                // Zapis reprezentatywnego wycinka audio do pliku WAV (prywatny katalog recordings - H9)
                audioPath = WavAudioSaver.saveAudioChunkToWav(getApplication(), representativeChunk, verdict.finalDominantClass);
                // Surowe audio całej sesji + metadane (holdout z telefonu); etykietę użytkownika uzupełnia się poza aplikacją.
                if (audioPath != null && rawSession != null) {
                    String meta = rawSession.toMetadataJson(verdict.finalDominantClass, verdict.isFinalFault,
                            String.valueOf(getActiveModelType()), android.os.Build.MANUFACTURER + " " + android.os.Build.MODEL,
                            lostAudioMs, inputClippedFraction, System.currentTimeMillis());
                    if (WavAudioSaver.saveRawSessionSibling(audioPath, rawSession, meta) == null) {
                        android.util.Log.e("MainViewModel", "Surowa sesja nie została zapisana (nie będzie jej w eksporcie)");
                    }
                }

                Map<String, Float> avgProbs = verdict.avgProbs;
                float probBeeping = avgProbs.getOrDefault("beeping", 0.0f);
                float probClicking = avgProbs.getOrDefault("clicking", 0.0f);
                float probNormal = avgProbs.getOrDefault("normal", 0.0f);
                float probScratching = avgProbs.getOrDefault("scratching", 0.0f);

                float[] repSamples = representativeChunk.getSamples();
                float peak = 0.0f;
                if (repSamples != null) {
                    for (float s : repSamples) {
                        float abs = Math.abs(s);
                        if (abs > peak) peak = abs;
                    }
                }
                float repRms = representativeChunk.getRms();
                float crestFactor = (repRms > 1e-6f) ? (peak / repRms) : 0.0f;

                float peakRms = repRms;
                if (windowChunks != null) {
                    for (AudioChunk c : windowChunks) {
                        if (c != null && c.getRms() > peakRms) {
                            peakRms = c.getRms();
                        }
                    }
                }

                float scanDurationS = (numWindows > 1)
                        ? (3.0f + (numWindows - 1) * 1.5f)
                        : representativeChunk.getDurationSeconds();

                ClassificationResult overallResult = new ClassificationResult(
                        verdict.finalDominantClass,
                        verdict.finalConfidence,
                        avgProbs,
                        verdict.isFinalFault,
                        verdict.avgInferenceTimeMs,
                        detectedRpmOverall,
                        verdict.customRecommendation
                );

                DiagnosticModel diagnosticModel = new DiagnosticModel(
                        hddName,
                        System.currentTimeMillis(),
                        verdict.isFinalFault,
                        specPath,
                        verdict.finalDominantClass,
                        verdict.finalConfidence,
                        audioPath,
                        probBeeping,
                        probClicking,
                        probNormal,
                        probScratching,
                        crestFactor,
                        peakRms,
                        scanDurationS,
                        verdict.customRecommendation
                );

                if (isCleared.get() || !sessionGate.isCurrent(sessionId)) {
                    return;
                }

                // Zapis do relacyjnej bazy SQLite
                handedOver = true;
                repository.insert(diagnosticModel, id -> {
                    if (id == null || id < 0) {
                        discardFiles(diagnosticModel.getSpectrogramPath(), diagnosticModel.getAudioPath());
                        Log.e(TAG, "Zapis diagnozy do bazy SQLite nie powiódł się (insert zwrócił " + id + ")");
                        // Callback przychodzi po success(): komunikat zamiast stanu ERROR, karta werdyktu zostaje.
                        if (!isCleared.get()) {
                            userNotice.postValue(historySaveFailedMessage(verdict.finalDominantClass));
                        }
                        return;
                    }
                    diagnosticModel.setId(id);
                    loadHistory();
                });

                postIfCurrent(sessionId, DiagnosticUiState.success(diagnosticModel, overallResult, specBitmap));

            } catch (Exception e) {
                Log.e(TAG, "Błąd podczas finalizowania diagnozy", e);
                postIfCurrent(sessionId, DiagnosticUiState.error("Błąd diagnozy: " + e.getMessage()));
            } finally {
                if (!handedOver) {
                    discardFiles(specPath, audioPath);
                }
            }
        });
    }

    /** Usuwa pliki diagnozy, która nie trafiła do historii (WAV razem z surową sesją i JSON). */
    private static void discardFiles(String specPath, String audioPath) {
        WavAudioSaver.deleteAudioFile(audioPath);
        if (specPath != null) {
            //noinspection ResultOfMethodCallIgnored
            new java.io.File(specPath).delete();
        }
    }

    /** Minimalna masa prawdopodobieństwa przesunięta do klasy normal, by uznać weto strażnika za zastosowane. */
    static final float OOD_VETO_MASS_EPS = 1e-6f;

    /**
     * Czy okno liczy się jako ambient/OOD (czysta funkcja, lustro: ml/app_parity.py ambient_ood_window).
     * Bramka ciszy liczy się zawsze. Flagi strażnika (wentylator, ruch uliczny, coil whine, metronom)
     * liczą się tylko wtedy, gdy weto faktycznie przesunęło masę do klasy normal
     * (P_san(normal) - P_raw(normal) > {@link #OOD_VETO_MASS_EPS}); sama flaga bez weta
     * (np. czysty ton stall beep oznaczony jako coil whine) nie czyni okna OOD.
     *
     * @param guardOodFlag  dowolna z flag strażnika: wentylator, ruch uliczny, coil whine, metronom
     * @param silenceGate   bramka ciszy strażnika
     * @param rawProbs      prawdopodobieństwa modelu [beeping, clicking, normal, scratching]
     * @param sanitizedProbs prawdopodobieństwa po strażniku, ta sama kolejność
     */
    static boolean isAmbientOodWindow(boolean guardOodFlag, boolean silenceGate,
                                      float[] rawProbs, float[] sanitizedProbs) {
        if (silenceGate) {
            return true;
        }
        if (!guardOodFlag || rawProbs == null || sanitizedProbs == null
                || rawProbs.length < 3 || sanitizedProbs.length < 3) {
            return false;
        }
        float moved = sanitizedProbs[2] - rawProbs[2];
        return moved > OOD_VETO_MASS_EPS;
    }

    /** Czy ręczne zatrzymanie faktycznie skróciło skan ({@code windowCount} = okna ocenione + utracone przez błąd). */
    static boolean isManuallyShortened(boolean userStopped, boolean algorithmStopped, int windowCount) {
        return userStopped && !algorithmStopped && windowCount < FULL_SCAN_WINDOWS;
    }

    /** Powód wczesnego zatrzymania skanu (wynik {@link #evaluateEarlyStop}). */
    enum EarlyStopReason {
        NONE,
        FAULT_CONFIRMED,
        HEALTHY_WITH_ROTATION,
        HEALTHY_CONSENSUS
    }

    /**
     * Reguła wczesnego zatrzymania po bieżącym oknie (czysta funkcja).
     * 1. faultWindowCount >= 2: awaria potwierdzona.
     * 2. Reguły „sprawny” (okno sprawne + rotacja + pewność >= 0.80; 3 kolejne sprawne okna z pewnością >= 0.70)
     *    działają tylko gdy faultWindowCount == 0, żeby pojedyncze okno awarii mogło zostać potwierdzone
     *    w kolejnych oknach.
     *
     * @param faultWindowCount liczba okien awarii łącznie z bieżącym
     * @param windowCount      liczba okien łącznie z bieżącym
     * @param prev1Anomaly     czy okno poprzednie było awarią
     * @param prev2Anomaly     czy okno sprzed dwóch było awarią
     */
    static EarlyStopReason evaluateEarlyStop(int faultWindowCount, boolean isFaultWindow, boolean hasRotation,
                                             float confidence, int windowCount,
                                             boolean prev1Anomaly, boolean prev2Anomaly, boolean silenceGate) {
        EarlyStopReason r = evaluateEarlyStop(faultWindowCount, isFaultWindow, hasRotation, confidence, windowCount,
                prev1Anomaly, prev2Anomaly);
        return (silenceGate && r != EarlyStopReason.FAULT_CONFIRMED) ? EarlyStopReason.NONE : r;
    }

    static EarlyStopReason evaluateEarlyStop(int faultWindowCount, boolean isFaultWindow, boolean hasRotation,
                                             float confidence, int windowCount,
                                             boolean prev1Anomaly, boolean prev2Anomaly) {
        if (faultWindowCount >= 2) {
            return EarlyStopReason.FAULT_CONFIRMED;
        }
        if (faultWindowCount != 0 || isFaultWindow) {
            return EarlyStopReason.NONE;
        }
        if (hasRotation && confidence >= 0.80f) {
            return EarlyStopReason.HEALTHY_WITH_ROTATION;
        }
        if (windowCount >= 3 && !prev1Anomaly && !prev2Anomaly && confidence >= 0.70f) {
            return EarlyStopReason.HEALTHY_CONSENSUS;
        }
        return EarlyStopReason.NONE;
    }

    /**
     * Przeciążenie zgodności wstecznej (testy): zakłada, że pojedyncze okno oznacza ręczne zatrzymanie
     * przez użytkownika ({@code userStoppedEarly = numWindows == 1}) i brak okien utraconych przez błąd.
     * Kod produkcyjny woła wersję z jawną flagą {@code userStoppedEarly}.
     */
    static FinalVerdict computeFinalVerdict(List<ClassificationResult> windowResults,
                                            ClassificationResult bestAnomalyResult,
                                            String detectedRpmOverall) {
        return computeFinalVerdict(
                windowResults, bestAnomalyResult, detectedRpmOverall,
                0, 0, DspConstants.RMS_SILENCE_THRESHOLD
        );
    }

    /** Przeciążenie zgodności wstecznej (testy): jak wyżej, {@code userStoppedEarly = numWindows == 1}. */
    static FinalVerdict computeFinalVerdict(List<ClassificationResult> windowResults,
                                            ClassificationResult bestAnomalyResult,
                                            String detectedRpmOverall,
                                            int ambientOodWindowsCount,
                                            int silenceWindowsCount,
                                            float maxRawRms) {
        return computeFinalVerdict(
                windowResults, bestAnomalyResult, detectedRpmOverall,
                ambientOodWindowsCount, silenceWindowsCount, maxRawRms,
                windowResults.size() == 1, 0
        );
    }

    /**
     * Rozszerzona logika werdyktu końcowego (C8 + H4):
     * Nie wymusza "ambient" wyłącznie z powodu detectedRpmOverall == null;
     * rozróżnia "normal" vs "ambient" po sygnałach OOD strażnika, bramce rawRms, pewności probNormal i entropii.
     * Awaria wymaga >= 2 okien z P(fault) >= 0.70. Wyjątek: użytkownik ręcznie zatrzymał pomiar
     * ({@code userStoppedEarly}) po 1 oknie i żadne okno nie zostało utracone przez błąd — wtedy 1 okno
     * wystarcza. Adnotacja {@link #SHORT_SCAN_ANNOTATION} pojawia się wyłącznie przy ręcznym zatrzymaniu
     * (nie przy early stop algorytmu); okna utracone przez błąd są zgłaszane osobną adnotacją.
     */
    static FinalVerdict computeFinalVerdict(List<ClassificationResult> windowResults,
                                            ClassificationResult bestAnomalyResult,
                                            String detectedRpmOverall,
                                            int ambientOodWindowsCount,
                                            int silenceWindowsCount,
                                            float maxRawRms,
                                            boolean userStoppedEarly,
                                            int errorWindowCount) {
        return computeFinalVerdict(windowResults, bestAnomalyResult, detectedRpmOverall, ambientOodWindowsCount,
                silenceWindowsCount, maxRawRms, userStoppedEarly, errorWindowCount, 0);
    }

    /**
     * Jak wyżej; {@code lostAudioMs} > 0 (luka w nagraniu z {@code AudioGapEstimator}) dodaje adnotację
     * {@link #AUDIO_GAP_ANNOTATION_FORMAT} i wyłącza regułę 1 okna przy ręcznym zatrzymaniu (sklejka może udawać klik).
     */
    static FinalVerdict computeFinalVerdict(List<ClassificationResult> windowResults,
                                            ClassificationResult bestAnomalyResult,
                                            String detectedRpmOverall,
                                            int ambientOodWindowsCount,
                                            int silenceWindowsCount,
                                            float maxRawRms,
                                            boolean userStoppedEarly,
                                            int errorWindowCount,
                                            int lostAudioMs) {
        return computeFinalVerdict(windowResults, bestAnomalyResult, detectedRpmOverall, ambientOodWindowsCount,
                silenceWindowsCount, maxRawRms, userStoppedEarly, errorWindowCount, lostAudioMs, 0.0f);
    }

    /**
     * Jak wyżej; {@code inputClippedFraction} > 0 (przesterowanie przed decymacją z {@code InputClippingMeter})
     * dodaje wyłącznie adnotację {@link #INPUT_CLIPPING_ANNOTATION_FORMAT}; nie zmienia werdyktu.
     */
    static FinalVerdict computeFinalVerdict(List<ClassificationResult> windowResults,
                                            ClassificationResult bestAnomalyResult,
                                            String detectedRpmOverall,
                                            int ambientOodWindowsCount,
                                            int silenceWindowsCount,
                                            float maxRawRms,
                                            boolean userStoppedEarly,
                                            int errorWindowCount,
                                            int lostAudioMs,
                                            float inputClippedFraction) {
        int numWindows = windowResults.size();
        Map<String, Float> avgProbs = new HashMap<>();
        long totalInfTime = 0L;
        int faultWindowsCount = 0;

        for (ClassificationResult wr : windowResults) {
            totalInfTime += wr.getInferenceTimeMs();
            float faultP = wr.getProbabilities().getOrDefault("beeping", 0f)
                    + wr.getProbabilities().getOrDefault("clicking", 0f)
                    + wr.getProbabilities().getOrDefault("scratching", 0f);
            if (faultP >= 0.70f) {
                faultWindowsCount++;
            }
            for (Map.Entry<String, Float> e : wr.getProbabilities().entrySet()) {
                avgProbs.put(e.getKey(), avgProbs.getOrDefault(e.getKey(), 0.0f) + e.getValue() / numWindows);
            }
        }

        boolean isSingleWindowShortScan = userStoppedEarly && numWindows == 1 && errorWindowCount == 0
                && lostAudioMs <= 0;
        boolean isFinalFault = (bestAnomalyResult != null)
                && (faultWindowsCount >= 2 || (isSingleWindowShortScan && faultWindowsCount >= 1));

        String finalDominantClass;
        float finalConfidence;
        String customRecommendation;

        if (isFinalFault) {
            finalDominantClass = bestAnomalyResult.getDominantClass();
            float avgFaultProb = avgProbs.getOrDefault("beeping", 0f)
                    + avgProbs.getOrDefault("clicking", 0f)
                    + avgProbs.getOrDefault("scratching", 0f);
            finalConfidence = Math.max(bestAnomalyResult.getConfidence(), avgFaultProb);
            customRecommendation = "Wykryto wyraźne uszkodzenie mechaniczne dysku twardego (pewność: "
                    + (int) (finalConfidence * 100) + "%). Zalecana natychmiastowa kopia zapasowa.";
        } else {
            float probNormal = avgProbs.getOrDefault("normal", 0.0f);
            double normEntropy = computeNormalizedEntropy(avgProbs);
            boolean allSilence = (silenceWindowsCount >= numWindows)
                    || (maxRawRms >= 0.0f && maxRawRms < DspConstants.RMS_SILENCE_THRESHOLD);
            boolean majorityAmbientOod = (ambientOodWindowsCount > 0 && ambientOodWindowsCount * 2 >= numWindows);
            boolean lowConfOrHighEntropy = (probNormal < 0.55f) || (normEntropy > 0.78);
            String faultPhrase = faultWindowsCount > 0
                    ? "bez potwierdzonych oznak awarii" : "brak sygnatur uszkodzeń mechanicznych";

            if (detectedRpmOverall != null && !allSilence && !majorityAmbientOod && !lowConfOrHighEntropy) {
                finalDominantClass = "normal";
                finalConfidence = probNormal;
                customRecommendation = "Dysk sprawny (wykryto stabilną rotację " + detectedRpmOverall
                        + ", " + faultPhrase + ").";
            } else if (allSilence || majorityAmbientOod || lowConfOrHighEntropy) {
                finalDominantClass = "ambient";
                finalConfidence = allSilence ? 1.0f : probNormal;
                customRecommendation = allSilence
                        ? "Brak wyraźnego sygnału dysku HDD (cisza lub zbyt niski poziom dźwięku < 0.002 RMS)."
                        : "Nie wiadomo — " + (faultWindowsCount > 0 ? "bez potwierdzonych" : "brak wyraźnych")
                        + " oznak awarii HDD (zarejestrowano szum tła, wentylatory lub inne urządzenie).";
            } else {
                finalDominantClass = "normal";
                finalConfidence = probNormal;
                customRecommendation = "Dysk sprawny (cichy napęd bez wyraźnego piku RPM, " + faultPhrase + ").";
            }
        }

        if (userStoppedEarly) {
            customRecommendation = customRecommendation + SHORT_SCAN_ANNOTATION;
        }
        // Po adnotacji o skróceniu: qualityWarnings() pokazuje wszystko od pierwszego „(Uwaga:”.
        if (!isFinalFault && faultWindowsCount > 0) {
            customRecommendation = customRecommendation + String.format(java.util.Locale.US,
                    LONE_FAULT_ANNOTATION_FORMAT, faultWindowsCount, numWindows);
        }
        if (errorWindowCount > 0) {
            customRecommendation = customRecommendation + String.format(java.util.Locale.US,
                    ERROR_WINDOWS_ANNOTATION_FORMAT, errorWindowCount);
        }
        if (lostAudioMs > 0) {
            customRecommendation = customRecommendation + String.format(java.util.Locale.US,
                    AUDIO_GAP_ANNOTATION_FORMAT, lostAudioMs);
        }
        if (inputClippedFraction > 0.0f) {
            customRecommendation = customRecommendation + String.format(java.util.Locale.US,
                    INPUT_CLIPPING_ANNOTATION_FORMAT, inputClippedFraction * 100.0f);
        }

        long avgInfTimeMs = numWindows > 0 ? (totalInfTime / numWindows) : 0L;
        return new FinalVerdict(finalDominantClass, finalConfidence, isFinalFault, customRecommendation, avgProbs, avgInfTimeMs);
    }

    /** Ostrzeżenia jakości pomiaru („(Uwaga: ...)”) dopisane na końcu zalecenia, do pokazania na karcie wyniku. */
    static String qualityWarnings(String recommendation) {
        int i = recommendation == null ? -1 : recommendation.indexOf(" (Uwaga:");
        return i < 0 ? "" : "\n" + recommendation.substring(i + 1);
    }

    /** Czy zalecenie zawiera ostrzeżenie o niepotwierdzonym oknie awarii (karta nie może wtedy pisać „nie wykryto oznak”). */
    static boolean hasUnconfirmedFault(String recommendation) {
        return recommendation != null && recommendation.contains(UNCONFIRMED_FAULT_MARKER);
    }

    private static double computeNormalizedEntropy(Map<String, Float> avgProbs) {
        float p0 = Math.max(0f, avgProbs.getOrDefault("beeping", 0f));
        float p1 = Math.max(0f, avgProbs.getOrDefault("clicking", 0f));
        float p2 = Math.max(0f, avgProbs.getOrDefault("normal", 0f));
        float p3 = Math.max(0f, avgProbs.getOrDefault("scratching", 0f));
        float sum = p0 + p1 + p2 + p3;
        if (sum <= 1e-6f) {
            return 1.0;
        }
        double entropy = 0.0;
        float[] probs = new float[]{p0, p1, p2, p3};
        for (float p : probs) {
            double pn = p / sum;
            if (pn > 1e-9) {
                entropy -= pn * Math.log(pn);
            }
        }
        return entropy / Math.log(4.0);
    }

    static final class FinalVerdict {
        final String finalDominantClass;
        final float finalConfidence;
        final boolean isFinalFault;
        final String customRecommendation;
        final Map<String, Float> avgProbs;
        final long avgInferenceTimeMs;

        FinalVerdict(String finalDominantClass,
                     float finalConfidence,
                     boolean isFinalFault,
                     String customRecommendation,
                     Map<String, Float> avgProbs,
                     long avgInferenceTimeMs) {
            this.finalDominantClass = finalDominantClass;
            this.finalConfidence = finalConfidence;
            this.isFinalFault = isFinalFault;
            this.customRecommendation = customRecommendation;
            this.avgProbs = avgProbs;
            this.avgInferenceTimeMs = avgInferenceTimeMs;
        }
    }

    public void stopRecording() {
        if (audioRecorder.isRecording()) {
            userStoppedEarly.set(true);
            audioRecorder.stopRecording();
        }
    }

    /**
     * Anuluje aktywną sesję diagnostyczną (np. przy onStop() aktywności) bez wywoływania
     * finalizeDiagnostic() i bez przechodzenia w stan ERROR (C8).
     */
    public void cancelRecording() {
        if (isCleared.get()) {
            return;
        }
        DiagnosticUiState currentState = uiState.getValue();
        boolean isUiActive = currentState != null
                && (currentState.getStatus() == DiagnosticUiState.Status.RECORDING
                || currentState.getStatus() == DiagnosticUiState.Status.PROCESSING);

        if (!audioRecorder.isRecording() && !isUiActive) {
            return;
        }

        // Unieważnienie sesji i postValue(IDLE) pod zamkiem bramki: spóźnione postIfCurrent starej sesji
        // nie mogą już nadpisać IDLE. IDLE zawsze przez postValue (ta sama kolejka co callbacki tła),
        // więc wcześniej wysłany, jeszcze nie dostarczony RECORDING zostaje zastąpiony.
        // Także gdy RECORDING tej sesji jest wysłany, ale jeszcze nie dostarczony (getValue() pokazuje stary stan).
        sessionGate.invalidate(() -> uiState.postValue(DiagnosticUiState.idle()));
        audioRecorder.stopRecording();
    }

    public void loadHistory() {
        if (isCleared.get()) {
            return;
        }
        repository.getAll(historyList::postValue);
    }

    public void deleteHistoryItem(DiagnosticModel item) {
        deleteHistoryItem(item, null);
    }

    public void deleteHistoryItem(DiagnosticModel item, Runnable onDeletedCallback) {
        if (isCleared.get() || item == null) {
            return;
        }
        repository.deleteById(item.getId(), success -> {
            if (isCleared.get()) {
                return;
            }
            loadHistory();
            if (Boolean.TRUE.equals(success) && onDeletedCallback != null) {
                onDeletedCallback.run();
            }
        });
    }

    public void clearAllHistory() {
        if (isCleared.get()) {
            return;
        }
        repository.clearAll(success -> {
            if (!isCleared.get()) {
                loadHistory();
            }
        });
    }

    @Override
    protected void onCleared() {
        super.onCleared();
        isCleared.set(true);
        sessionGate.invalidate(null);

        if (audioRecorder != null) {
            audioRecorder.stopRecording();
        }
        if (repository != null) {
            repository.close();
        }
        try {
            backgroundExecutor.execute(() -> {
                synchronized (modelLock) {
                    if (modelStrategyManager != null) {
                        modelStrategyManager.close();
                    }
                }
            });
        } catch (RejectedExecutionException e) {
            synchronized (modelLock) {
                if (modelStrategyManager != null) {
                    modelStrategyManager.close();
                }
            }
        }
        backgroundExecutor.shutdown();
    }
}
