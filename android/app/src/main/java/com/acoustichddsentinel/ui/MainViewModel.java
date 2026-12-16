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
import java.util.concurrent.atomic.AtomicLong;

/**
 * Główny ViewModel aplikacji w architekturze MVVM.
 * Koordynuje rejestrator AudioRecord, preprocesor DSP, silnik inferencyjny ONNX Runtime oraz bazę danych SQLite.
 */
public class MainViewModel extends AndroidViewModel {

    private static final String TAG = "MainViewModel";
    static final String SHORT_SCAN_ANNOTATION =
            " (Pomiar skrócony: ocena na podstawie 1 okna 3.0s — dla pełnej pewności zalecany pełny skan).";

    private final MutableLiveData<DiagnosticUiState> uiState = new MutableLiveData<>(DiagnosticUiState.idle());
    private final MutableLiveData<List<DiagnosticModel>> historyList = new MutableLiveData<>(new ArrayList<>());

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
    private final AtomicLong activeSessionId = new AtomicLong(0);
    private final Object modelLock = new Object();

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
        submitBackgroundTask(() -> {
            synchronized (modelLock) {
                if (isCleared.get()) {
                    return;
                }
                try {
                    modelStrategyManager.loadActiveModel();
                    Log.i(TAG, "Aktywny model (" + modelStrategyManager.getActiveModelType() + ") zainicjalizowany pomyślnie.");
                } catch (Exception e) {
                    Log.e(TAG, "Błąd inicjalizacji modelu ONNX", e);
                    if (!isCleared.get()) {
                        uiState.postValue(DiagnosticUiState.error("Błąd ładowania modelu ONNX: " + e.getMessage()));
                    }
                }
            }
        });

        loadHistory();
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
        submitBackgroundTask(() -> {
            synchronized (modelLock) {
                if (isCleared.get()) {
                    return;
                }
                ModelType previousType = modelStrategyManager.getActiveModelType();
                if (modelType == previousType) {
                    return;
                }
                try {
                    modelStrategyManager.setModelType(modelType);
                    modelStrategyManager.loadActiveModel();
                    selectedModelType.postValue(modelType);
                    Log.i(TAG, "Załadowano nowy model po przełączeniu: " + modelType);
                } catch (Exception e) {
                    Log.e(TAG, "Błąd ładowania modelu po przełączeniu: " + modelType, e);
                    try {
                        modelStrategyManager.setModelType(previousType);
                    } catch (Exception ignored) {
                    }
                    if (!isCleared.get()) {
                        selectedModelType.postValue(previousType);
                        uiState.postValue(DiagnosticUiState.error("Błąd ładowania wybranego modelu: " + e.getMessage()));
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

        if (modelStrategyManager == null) {
            updateUiState(DiagnosticUiState.error("Silnik AI (ONNX) nie jest jeszcze gotowy."));
            return;
        }

        final long sessionId = activeSessionId.incrementAndGet();
        updateUiState(DiagnosticUiState.recording(0, maxSeconds * 1000, 0.0f, "Słucham dźwięków dysku... Zbliż telefon do HDD"));

        List<ClassificationResult> windowResults = new ArrayList<>();
        List<AudioChunk> windowChunks = new ArrayList<>();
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
                if (isCleared.get() || activeSessionId.get() != sessionId) {
                    return;
                }
                if (elapsedMs < 3000) {
                    activeStatusMessage[0] = "Rejestracja wycinka bazowego (min. 3.0s)...";
                }
                uiState.postValue(DiagnosticUiState.recording(elapsedMs, maxMs, currentRms, activeStatusMessage[0]));
            }

            @Override
            public boolean onWindowReady(int windowIndex, AudioChunk chunk) {
                if (isCleared.get() || activeSessionId.get() != sessionId) {
                    return true;
                }
                try {
                    float[] samples = chunk.getSamples();
                    RpmHarmonicsAnalyzer.RpmResult rpmRes = rpmHarmonicsAnalyzer.analyzeChunk(samples);
                    if (rpmRes.hasRotation && rpmRes.detectedRpm != null) {
                        detectedRpmContainer[0] = rpmRes.nominalRpm + " RPM";
                    }

                    // M1: usunięto zbędne extractLogMelForVisualization(samples) - parametr zNormLogMel jest nieużywany
                    float[] flatTensor = audioPreprocessor.processAudioChunkToFlatTensor(samples);
                    ClassificationResult res;
                    synchronized (modelLock) {
                        if (isCleared.get() || activeSessionId.get() != sessionId) {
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
                    if (guardResult.isAerodynamicFanOrPurifier
                            || guardResult.isCityTrafficNoise
                            || guardResult.isCoilWhine
                            || guardResult.isPeriodicMetronome
                            || guardResult.isSilenceGate) {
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

                    // 1. Zatrzymanie przy awarii po potwierdzeniu w co najmniej 2 oknach
                    if (faultWindowCountContainer[0] >= 2) {
                        Log.i(TAG, "Early Stopping: Potwierdzono awarię w co najmniej 2 oknach (okno " + windowIndex + ", faultProb=" + (faultProbability * 100) + "%)");
                        return true;
                    }

                    // 2. Potwierdzony dysk sprawny z wykrytą rotacją (5400/7200 RPM) i wysoką pewnością (>= 80%)
                    if (!isFaultWindow && rpmRes.hasRotation && confidence >= 0.80f) {
                        Log.i(TAG, "Early Stopping: Jednoznaczny stan sprawny z potwierdzoną rotacją RPM (" + (confidence * 100) + "%) w oknie " + windowIndex);
                        return true;
                    }

                    // 3. Spójność trzech kolejnych okien sprawnych (Consensus Voting)
                    int nRes = windowResults.size();
                    if (nRes >= 3 && !isFaultWindow) {
                        ClassificationResult prev1 = windowResults.get(nRes - 2);
                        ClassificationResult prev2 = windowResults.get(nRes - 3);
                        if (!prev1.isAnomaly() && !prev2.isAnomaly() && confidence >= 0.70f) {
                            Log.i(TAG, "Early Stopping: Konsensus 3 kolejnych okien sprawnych w oknie " + windowIndex);
                            return true;
                        }
                    }

                    if (windowIndex < 4 && !isCleared.get() && activeSessionId.get() == sessionId) {
                        int nextWindow = windowIndex + 2;
                        activeStatusMessage[0] = "Słucham dalej dla potwierdzenia... (okno " + nextWindow + "/5)";
                        int elapsedMs = (windowIndex + 1) * 1500 + 1500;
                        uiState.postValue(DiagnosticUiState.recording(
                                elapsedMs, maxSeconds * 1000, chunk.getRms(),
                                activeStatusMessage[0]
                        ));
                    }

                    return false; // Słuchamy dalej
                } catch (Exception e) {
                    Log.e(TAG, "Błąd analizy okna " + windowIndex, e);
                    return false;
                }
            }

            @Override
            public void onStreamComplete(List<AudioChunk> evaluatedChunks, float overallRms, boolean stoppedEarly) {
                if (isCleared.get() || activeSessionId.get() != sessionId) {
                    return;
                }
                if (evaluatedChunks == null || evaluatedChunks.isEmpty()) {
                    uiState.postValue(DiagnosticUiState.error("Nie zarejestrowano wystarczającej ilości danych audio."));
                    return;
                }

                // Odrzucenie bezwzględnej ciszy cyfrowej / braku kontaktu z mikrofonem
                if (overallRms < DspConstants.RMS_MIN_BOOSTABLE_THRESHOLD) {
                    uiState.postValue(DiagnosticUiState.error(
                            String.format(java.util.Locale.US,
                                    "Brak sygnału mikrofonu (RMS: %.5f < %.4f). Upewnij się, że mikrofon nie jest zasłonięty i przyłóż telefon do obudowy HDD.",
                                    overallRms, DspConstants.RMS_MIN_BOOSTABLE_THRESHOLD)
                    ));
                    return;
                }

                String procMsg = stoppedEarly
                        ? "Potwierdzono stan dysku (Early Stopping) • Finalizowanie raportu..."
                        : (windowResults.size() == 1
                        ? "Zakończono pomiar skrócony (1 okno 3.0s) • Finalizowanie raportu..."
                        : "Zakończono pełny nasłuch 9.0s • Generowanie raportu...");
                uiState.postValue(DiagnosticUiState.processing(procMsg));
                finalizeDiagnostic(sessionId, effectiveHddName, windowResults, windowChunks, repChunkContainer[0],
                        hasAnomalyContainer[0], bestAnomalyContainer[0], detectedRpmContainer[0],
                        ambientOodWindowCountContainer[0], silenceWindowCountContainer[0], maxRawRmsContainer[0]);
            }

            @Override
            public void onError(String message) {
                if (isCleared.get() || activeSessionId.get() != sessionId) {
                    return;
                }
                uiState.postValue(DiagnosticUiState.error(message));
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
                                    float maxRawRms) {
        submitBackgroundTask(() -> {
            if (isCleared.get() || activeSessionId.get() != sessionId) {
                return;
            }
            try {
                if (windowResults.isEmpty() || representativeChunk == null) {
                    uiState.postValue(DiagnosticUiState.error("Brak danych analitycznych do wystawienia diagnozy."));
                    return;
                }

                int numWindows = windowResults.size();
                FinalVerdict verdict = computeFinalVerdict(
                        windowResults, bestAnomalyResult, detectedRpmOverall,
                        ambientOodWindowsCount, silenceWindowsCount, maxRawRms
                );

                if (isCleared.get() || activeSessionId.get() != sessionId) {
                    return;
                }

                // Generowanie spektrogramu Mel dla reprezentatywnego okna (zapis WYŁĄCZNIE prywatny - H10)
                float[][] logMel = audioPreprocessor.extractLogMelForVisualization(representativeChunk.getSamples());
                Bitmap specBitmap = SpectrogramImageSaver.createSpectrogramBitmap(logMel);
                String specPath = SpectrogramImageSaver.saveSpectrogramPng(getApplication(), specBitmap, "spec_" + verdict.finalDominantClass);

                // Zapis reprezentatywnego wycinka audio do pliku WAV (prywatny katalog recordings - H9)
                String audioPath = WavAudioSaver.saveAudioChunkToWav(getApplication(), representativeChunk, verdict.finalDominantClass);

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

                if (isCleared.get() || activeSessionId.get() != sessionId) {
                    return;
                }

                // Zapis do relacyjnej bazy SQLite
                repository.insert(diagnosticModel, id -> {
                    diagnosticModel.setId(id);
                    loadHistory();
                });

                uiState.postValue(DiagnosticUiState.success(diagnosticModel, overallResult, specBitmap));

            } catch (Exception e) {
                Log.e(TAG, "Błąd podczas finalizowania diagnozy", e);
                if (!isCleared.get() && activeSessionId.get() == sessionId) {
                    uiState.postValue(DiagnosticUiState.error("Błąd diagnozy: " + e.getMessage()));
                }
            }
        });
    }

    /**
     * Oblicza końcowy werdykt diagnostyczny na podstawie zebranych okien (C8).
     * Dla numWindows >= 2 wymaga potwierdzenia awarii w co najmniej 2 oknach;
     * dla ręcznie skróconego pomiaru (numWindows == 1, 3.0-4.4s) dopuszcza werdykt z 1 okna z adnotacją.
     */
    static FinalVerdict computeFinalVerdict(List<ClassificationResult> windowResults,
                                            ClassificationResult bestAnomalyResult,
                                            String detectedRpmOverall) {
        return computeFinalVerdict(
                windowResults, bestAnomalyResult, detectedRpmOverall,
                0, 0, DspConstants.RMS_SILENCE_THRESHOLD
        );
    }

    /**
     * Rozszerzona logika werdyktu końcowego (C8 + H4):
     * Nie wymusza "ambient" wyłącznie z powodu detectedRpmOverall == null;
     * rozróżnia "normal" vs "ambient" po sygnałach OOD strażnika, bramce rawRms, pewności probNormal i entropii.
     */
    static FinalVerdict computeFinalVerdict(List<ClassificationResult> windowResults,
                                            ClassificationResult bestAnomalyResult,
                                            String detectedRpmOverall,
                                            int ambientOodWindowsCount,
                                            int silenceWindowsCount,
                                            float maxRawRms) {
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

        boolean isSingleWindowShortScan = (numWindows == 1);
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

            if (detectedRpmOverall != null && !allSilence) {
                finalDominantClass = "normal";
                finalConfidence = probNormal;
                customRecommendation = "Dysk sprawny (wykryto stabilną rotację " + detectedRpmOverall
                        + ", brak sygnatur uszkodzeń mechanicznych).";
            } else if (allSilence || majorityAmbientOod || lowConfOrHighEntropy) {
                finalDominantClass = "ambient";
                finalConfidence = allSilence ? 1.0f : probNormal;
                customRecommendation = allSilence
                        ? "Brak wyraźnego sygnału dysku HDD (cisza lub zbyt niski poziom dźwięku < 0.002 RMS)."
                        : "Nie wiadomo — brak wyraźnych oznak awarii HDD (zarejestrowano szum tła, wentylatory lub inne urządzenie).";
            } else {
                finalDominantClass = "normal";
                finalConfidence = probNormal;
                customRecommendation = "Dysk sprawny (cichy napęd bez wyraźnego piku RPM, brak sygnatur uszkodzeń mechanicznych).";
            }
        }

        if (isSingleWindowShortScan) {
            customRecommendation = customRecommendation + SHORT_SCAN_ANNOTATION;
        }

        long avgInfTimeMs = numWindows > 0 ? (totalInfTime / numWindows) : 0L;
        return new FinalVerdict(finalDominantClass, finalConfidence, isFinalFault, customRecommendation, avgProbs, avgInfTimeMs);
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

        activeSessionId.incrementAndGet();
        audioRecorder.stopRecording();
        if (isUiActive) {
            updateUiState(DiagnosticUiState.idle());
        }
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
        activeSessionId.incrementAndGet();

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
