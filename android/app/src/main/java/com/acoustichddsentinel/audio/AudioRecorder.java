package com.acoustichddsentinel.audio;

import android.annotation.SuppressLint;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.media.audiofx.AcousticEchoCanceler;
import android.media.audiofx.AutomaticGainControl;
import android.media.audiofx.NoiseSuppressor;
import android.util.Log;

import com.acoustichddsentinel.dsp.AudioPreprocessor;
import com.acoustichddsentinel.dsp.DspConstants;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Rejestrator sygnału audio z mikrofonu sprzętowego smartfona (android.media.AudioRecord).
 * Obsługuje:
 * 1. Adaptacyjny nasłuch strumieniowy (Early Stopping & Multi-Window Voting).
 * 2. Próbkowanie 22050 Hz z antyaliasingową decymacją 2:1 w czasie rzeczywistym przy fallbacku 44100 Hz.
 * 3. Opcjonalny tryb czystego toru RAW (AudioSource.UNPROCESSED + decymacja) omijający systemowe DSP.
 * 4. Odpinanie i wyłączanie sprzętowych filtrów systemowych (NoiseSuppressor, AcousticEchoCanceler, AGC)
 *    dla zachowania niskich harmonicznych rotacji silnika wrzeciona (5400/7200 RPM) oraz transjentów stukania.
 * 5. Bezpieczny cykl życia poza wątkiem UI (inicjalizacja, ponawianie oraz wyłączne zwalnianie
 *    AudioRecord/AudioFx w bloku finally wątku roboczego; brak blokującego join() w stopRecording()).
 *
 * Zgodność z ADR-001 i ADR-002 (Czysta Java 17, Zero Kotlin).
 */
public class AudioRecorder {

    private static final String TAG = "AudioRecorder";
    private static final int MAX_INIT_RETRIES = 3;
    private static final long HAL_COOLDOWN_MS = 150L;

    // Współczynniki 2-sekcyjnego kaskadowego filtru Butterwortha 4. rzędu (fc = 9500 Hz przy fs = 44100 Hz)
    // Sekcja 1
    public static final float B0_1 = 0.058872744f;
    public static final float B1_1 = 0.11774549f;
    public static final float B2_1 = 0.058872744f;
    public static final float A1_1 = -0.22665857f;
    public static final float A2_1 = 0.051437586f;

    // Sekcja 2
    public static final float B0_2 = 1.0f;
    public static final float B1_2 = 2.0f;
    public static final float B2_2 = 1.0f;
    public static final float A1_2 = -0.31385655f;
    public static final float A2_2 = 0.4559369f;

    /**
     * Kaskadowy filtr Butterwortha 4. rzędu (Direct Form II Transposed) z decymacją 2:1
     * z 44100 Hz do 22050 Hz.
     */
    public static class ButterworthDecimator {
        private float s1_1 = 0.0f, s2_1 = 0.0f;
        private float s1_2 = 0.0f, s2_2 = 0.0f;
        private boolean decimateToggle = false;

        public void reset() {
            s1_1 = 0.0f;
            s2_1 = 0.0f;
            s1_2 = 0.0f;
            s2_2 = 0.0f;
            decimateToggle = false;
        }

        public int decimateInto(
                short[] inputShorts44k,
                int length,
                float preGain,
                float[] outputBuffer22k,
                int outOffset,
                int maxCapacity
        ) {
            if (inputShorts44k == null || length <= 0) {
                return outOffset;
            }
            int idx = outOffset;
            for (int i = 0; i < length; i++) {
                // Nie przycinamy programowo po preGain: prawdziwy hardware clip ADC (±32767)
                // zachowa płaskie wierzchołki, a głośny zdrowy pik nie dostanie sztucznego flat-topu.
                float s = (inputShorts44k[i] / 32768.0f) * preGain;

                float y1 = B0_1 * s + s1_1;
                s1_1 = B1_1 * s - A1_1 * y1 + s2_1;
                s2_1 = B2_1 * s - A2_1 * y1;

                float y2 = B0_2 * y1 + s1_2;
                s1_2 = B1_2 * y1 - A1_2 * y2 + s2_2;
                s2_2 = B2_2 * y1 - A2_2 * y2;

                decimateToggle = !decimateToggle;
                if (decimateToggle && idx < maxCapacity) {
                    outputBuffer22k[idx++] = y2;
                }
            }
            return idx;
        }

        public float[] process(float[] input44k) {
            if (input44k == null || input44k.length == 0) {
                return new float[0];
            }
            float[] output22k = new float[input44k.length / 2];
            int outIdx = 0;
            for (float s : input44k) {
                // Kaskada Biquad Sekcja 1
                float y1 = B0_1 * s + s1_1;
                s1_1 = B1_1 * s - A1_1 * y1 + s2_1;
                s2_1 = B2_1 * s - A2_1 * y1;

                // Kaskada Biquad Sekcja 2
                float y2 = B0_2 * y1 + s1_2;
                s1_2 = B1_2 * y1 - A1_2 * y2 + s2_2;
                s2_2 = B2_2 * y1 - A2_2 * y2;

                decimateToggle = !decimateToggle;
                if (decimateToggle && outIdx < output22k.length) {
                    output22k[outIdx++] = y2;
                }
            }
            return output22k;
        }

        public float[] process(short[] inputShorts44k, int offset, int length) {
            if (inputShorts44k == null || length <= 0) {
                return new float[0];
            }
            float[] output22k = new float[length / 2];
            int outIdx = 0;
            for (int i = 0; i < length; i++) {
                float s = inputShorts44k[offset + i] / 32768.0f;

                // Kaskada Biquad Sekcja 1
                float y1 = B0_1 * s + s1_1;
                s1_1 = B1_1 * s - A1_1 * y1 + s2_1;
                s2_1 = B2_1 * s - A2_1 * y1;

                // Kaskada Biquad Sekcja 2
                float y2 = B0_2 * y1 + s1_2;
                s1_2 = B1_2 * y1 - A1_2 * y2 + s2_2;
                s2_2 = B2_2 * y1 - A2_2 * y2;

                decimateToggle = !decimateToggle;
                if (decimateToggle && outIdx < output22k.length) {
                    output22k[outIdx++] = y2;
                }
            }
            return output22k;
        }
    }

    public static float[] filterAndDecimate(float[] input44k) {
        return new ButterworthDecimator().process(input44k);
    }

    public static float[] filterAndDecimate(short[] inputShorts44k) {
        if (inputShorts44k == null) return new float[0];
        return new ButterworthDecimator().process(inputShorts44k, 0, inputShorts44k.length);
    }

    public interface RecordCallback {
        void onProgress(int elapsedMs, int totalMs, float currentRms);
        void onRecordingComplete(List<AudioChunk> chunks, float overallRms);
        void onError(String message);
    }

    public interface AdaptiveStreamCallback {
        void onProgress(int elapsedMs, int maxMs, float currentRms);
        boolean onWindowReady(int windowIndex, AudioChunk chunk);
        void onStreamComplete(List<AudioChunk> evaluatedChunks, float overallRms, boolean stoppedEarly);
        void onError(String message);
    }

    interface RecordInitializer {
        InitResult initialize(int targetSr, int channelConfig, int audioFormat, boolean rawAudioMode) throws SecurityException;
    }

    /**
     * Kontroler efektów sprzętowych audiofx (odpinanie filtrów mowy i AGC w trybie RAW).
     */
    private static class AudioFxController {
        private NoiseSuppressor noiseSuppressor;
        private AutomaticGainControl automaticGainControl;
        private AcousticEchoCanceler acousticEchoCanceler;

        void attachAndDisable(int audioSessionId) {
            try {
                if (NoiseSuppressor.isAvailable()) {
                    noiseSuppressor = NoiseSuppressor.create(audioSessionId);
                    if (noiseSuppressor != null) {
                        noiseSuppressor.setEnabled(false);
                        Log.i(TAG, "AudioFx: NoiseSuppressor wyłączony dla sesji " + audioSessionId);
                    }
                }
            } catch (Throwable t) {
                Log.w(TAG, "AudioFx: Pominięto NoiseSuppressor: " + t.getMessage());
            }

            try {
                if (AutomaticGainControl.isAvailable()) {
                    automaticGainControl = AutomaticGainControl.create(audioSessionId);
                    if (automaticGainControl != null) {
                        automaticGainControl.setEnabled(false);
                        Log.i(TAG, "AudioFx: AutomaticGainControl wyłączony dla sesji " + audioSessionId);
                    }
                }
            } catch (Throwable t) {
                Log.w(TAG, "AudioFx: Pominięto AutomaticGainControl: " + t.getMessage());
            }

            try {
                if (AcousticEchoCanceler.isAvailable()) {
                    acousticEchoCanceler = AcousticEchoCanceler.create(audioSessionId);
                    if (acousticEchoCanceler != null) {
                        acousticEchoCanceler.setEnabled(false);
                        Log.i(TAG, "AudioFx: AcousticEchoCanceler wyłączony dla sesji " + audioSessionId);
                    }
                }
            } catch (Throwable t) {
                Log.w(TAG, "AudioFx: Pominięto AcousticEchoCanceler: " + t.getMessage());
            }
        }

        void release() {
            if (noiseSuppressor != null) {
                try { noiseSuppressor.release(); } catch (Throwable ignored) {}
                noiseSuppressor = null;
            }
            if (automaticGainControl != null) {
                try { automaticGainControl.release(); } catch (Throwable ignored) {}
                automaticGainControl = null;
            }
            if (acousticEchoCanceler != null) {
                try { acousticEchoCanceler.release(); } catch (Throwable ignored) {}
                acousticEchoCanceler = null;
            }
        }
    }

    private final AtomicBoolean isRecording = new AtomicBoolean(false);
    // Serializuje kolejne sesje sprzętowe wyłącznie w wątkach tła (nigdy nie blokuje wątku UI)
    private final ReentrantLock recorderLock = new ReentrantLock();
    // Lekki monitor wyłącznie do bezpiecznego wywołania stop() na aktywnym AudioRecord przed jego release()
    private final Object stopLock = new Object();
    private final AudioFxController audioFxController = new AudioFxController();
    private final RecordInitializer recordInitializer;

    private final AtomicLong sessionCounter = new AtomicLong(0);
    private volatile long activeSessionId = 0L;
    private volatile long stoppedSessionId = 0L;
    private volatile boolean rawAudioMode = AudioPreferences.DEFAULT_RAW_AUDIO_MODE;

    private AudioRecord activeAudioRecord;
    private boolean activeRecordReleased = true;
    private boolean needsHalCooldown = false;

    public AudioRecorder() {
        this(AudioRecorder::tryInitializeAudioRecord);
    }

    AudioRecorder(RecordInitializer recordInitializer) {
        this.recordInitializer = recordInitializer != null ? recordInitializer : AudioRecorder::tryInitializeAudioRecord;
    }

    public boolean isRecording() {
        return isRecording.get();
    }

    public boolean isRawAudioMode() {
        return rawAudioMode;
    }

    /**
     * Włącza lub wyłącza opcjonalny tryb czystego toru audio RAW.
     *
     * @param rawAudioMode true: priorytet UNPROCESSED + decymacja i wyłączanie filtrów mowy/AGC
     *                     false: tryb standardowy zgodności
     */
    public void setRawAudioMode(boolean rawAudioMode) {
        this.rawAudioMode = rawAudioMode;
        Log.i(TAG, "Zmieniono tryb toru audio: rawAudioMode = " + rawAudioMode);
    }

    /**
     * Uruchamia adaptacyjny nasłuch wielookienkowy (od 3.0s do maxSeconds z krokiem 1.5s).
     * Nie blokuje wątku wywołującego (UI) — cała inicjalizacja, ponawianie oraz zwalnianie
     * zasobów AudioRecord/AudioFx odbywają się w wątku tła.
     *
     * @param maxSeconds maksymalny czas nasłuchu (np. 9 sekund)
     * @param callback   interfejs zdarzeń dla kolejnych okien i zakończenia strumienia
     */
    @SuppressLint("MissingPermission")
    public void startAdaptiveListening(int maxSeconds, AdaptiveStreamCallback callback) {
        if (callback == null) {
            return;
        }
        long mySessionId = sessionCounter.incrementAndGet();
        activeSessionId = mySessionId;
        isRecording.set(true);

        // Nieblokujące przerwanie ewentualnej poprzedniej sesji, aby zwolniła recorderLock w tle
        safeStopActiveRecord();

        Thread worker = new Thread(
                new AdaptiveAudioRecorderThread(maxSeconds, callback, mySessionId),
                "AdaptiveAudioRecorderThread-" + mySessionId
        );
        worker.start();
    }

    /**
     * Zatrzymuje bieżącą rejestrację audio bez blokowania wątku UI (brak join() i brak release() na UI).
     * Zwolnienie AudioRecord i AudioFx następuje wyłącznie w bloku finally wątku roboczego.
     */
    public void stopRecording() {
        stoppedSessionId = activeSessionId;
        isRecording.set(false);
        safeStopActiveRecord();
    }

    private void safeStopActiveRecord() {
        synchronized (stopLock) {
            if (activeAudioRecord != null && !activeRecordReleased) {
                try {
                    if (activeAudioRecord.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) {
                        activeAudioRecord.stop();
                    }
                } catch (Exception e) {
                    Log.w(TAG, "Błąd podczas bezpiecznego zatrzymywania AudioRecord: " + e.getMessage());
                }
            }
        }
    }

    private boolean isSessionCancelled(long mySessionId) {
        return mySessionId != activeSessionId || stoppedSessionId >= mySessionId;
    }

    public void startRecording(int durationSeconds, RecordCallback callback) {
        startAdaptiveListening(durationSeconds, new AdaptiveStreamCallback() {
            @Override
            public void onProgress(int elapsedMs, int maxMs, float currentRms) {
                callback.onProgress(elapsedMs, maxMs, currentRms);
            }

            @Override
            public boolean onWindowReady(int windowIndex, AudioChunk chunk) {
                return false;
            }

            @Override
            public void onStreamComplete(List<AudioChunk> evaluatedChunks, float overallRms, boolean stoppedEarly) {
                callback.onRecordingComplete(evaluatedChunks, overallRms);
            }

            @Override
            public void onError(String message) {
                callback.onError(message);
            }
        });
    }

    private class AdaptiveAudioRecorderThread implements Runnable {
        private final int maxSeconds;
        private final AdaptiveStreamCallback callback;
        private final long mySessionId;

        AdaptiveAudioRecorderThread(int maxSeconds, AdaptiveStreamCallback callback, long mySessionId) {
            this.maxSeconds = maxSeconds;
            this.callback = callback;
            this.mySessionId = mySessionId;
        }

        @Override
        public void run() {
            SessionOutcome outcome = executeSession();
            // Callbacki wywoływane PO zwolnieniu recorderLock (brak ryzyka deadlocka przy restarcie)
            if (outcome.errorToReport != null) {
                callback.onError(outcome.errorToReport);
            } else if (outcome.shouldInvokeComplete) {
                callback.onStreamComplete(
                        outcome.evaluatedChunks.isEmpty() ? Collections.emptyList() : outcome.evaluatedChunks,
                        outcome.overallRms,
                        outcome.stoppedEarly
                );
            }
        }

        private SessionOutcome executeSession() {
            List<AudioChunk> evaluatedChunks = new ArrayList<>();
            float overallRms = 0.0f;
            boolean stoppedEarly = false;
            boolean shouldInvokeComplete = false;
            String errorToReport = null;

            AudioRecord localRecord = null;
            boolean lockHeld = false;

            recorderLock.lock();
            lockHeld = true;
            try {
                if (isSessionCancelled(mySessionId)) {
                    if (mySessionId == activeSessionId) {
                        isRecording.set(false);
                        shouldInvokeComplete = true;
                    }
                    return new SessionOutcome(evaluatedChunks, overallRms, stoppedEarly, shouldInvokeComplete, errorToReport);
                }

                // Jeśli poprzednia sesja dopiero zwolniła HAL, odczekaj w tle na AudioFlinger
                if (needsHalCooldown) {
                    try {
                        Thread.sleep(HAL_COOLDOWN_MS);
                    } catch (InterruptedException ignored) {
                        Thread.currentThread().interrupt();
                    }
                    if (isSessionCancelled(mySessionId)) {
                        if (mySessionId == activeSessionId) {
                            isRecording.set(false);
                            shouldInvokeComplete = true;
                        }
                        return new SessionOutcome(evaluatedChunks, overallRms, stoppedEarly, shouldInvokeComplete, errorToReport);
                    }
                }

                final int targetSr = DspConstants.SAMPLE_RATE; // 22050 Hz
                final int channelConfig = AudioFormat.CHANNEL_IN_MONO;
                final int audioFormat = AudioFormat.ENCODING_PCM_16BIT;
                final boolean sessionRawMode = rawAudioMode;

                InitResult initResult = null;
                for (int attempt = 1; attempt <= MAX_INIT_RETRIES; attempt++) {
                    if (isSessionCancelled(mySessionId)) {
                        if (mySessionId == activeSessionId) {
                            isRecording.set(false);
                            shouldInvokeComplete = true;
                        }
                        return new SessionOutcome(evaluatedChunks, overallRms, stoppedEarly, shouldInvokeComplete, errorToReport);
                    }

                    try {
                        initResult = recordInitializer.initialize(targetSr, channelConfig, audioFormat, sessionRawMode);
                        if (initResult != null && initResult.record != null) {
                            break;
                        }
                    } catch (SecurityException se) {
                        Log.e(TAG, "Brak uprawnień RECORD_AUDIO podczas inicjalizacji: " + se.getMessage(), se);
                        if (mySessionId == activeSessionId) {
                            isRecording.set(false);
                            errorToReport = "Brak uprawnienia do mikrofonu (RECORD_AUDIO): " + se.getMessage();
                        }
                        return new SessionOutcome(evaluatedChunks, overallRms, stoppedEarly, shouldInvokeComplete, errorToReport);
                    }

                    // Jeśli sesja została zatrzymana w trakcie trwania próby inicjalizacji, przerwij natychmiast bez retry
                    if (isSessionCancelled(mySessionId)) {
                        if (mySessionId == activeSessionId) {
                            isRecording.set(false);
                            shouldInvokeComplete = true;
                        }
                        return new SessionOutcome(evaluatedChunks, overallRms, stoppedEarly, shouldInvokeComplete, errorToReport);
                    }

                    Log.w(TAG, "Próba inicjalizacji AudioRecord #" + attempt + " nie powiodła się. Ponawianie po pauzie...");
                    if (attempt < MAX_INIT_RETRIES) {
                        try {
                            Thread.sleep(120L * attempt);
                        } catch (InterruptedException ignored) {
                            Thread.currentThread().interrupt();
                            break;
                        }
                    }
                }

                if (initResult == null || initResult.record == null) {
                    if (mySessionId == activeSessionId) {
                        isRecording.set(false);
                        if (isSessionCancelled(mySessionId)) {
                            shouldInvokeComplete = true;
                        } else {
                            errorToReport = "Nie udało się uzyskać dostępu do mikrofonu po wielokrotnych próbach (błąd AudioFlinger HAL).";
                        }
                    }
                    return new SessionOutcome(evaluatedChunks, overallRms, stoppedEarly, shouldInvokeComplete, errorToReport);
                }

                localRecord = initResult.record;

                // Sprawdzenie, czy sesja nie została zatrzymana podczas inicjalizacji
                if (isSessionCancelled(mySessionId)) {
                    if (mySessionId == activeSessionId) {
                        isRecording.set(false);
                        shouldInvokeComplete = true;
                    }
                    return new SessionOutcome(evaluatedChunks, overallRms, stoppedEarly, shouldInvokeComplete, errorToReport);
                }

                final int finalHardwareSr = initResult.sampleRate;
                final int bufferSize = initResult.bufferSize;
                final int actualSource = initResult.audioSource;

                final float sourcePreGain;
                if (actualSource == MediaRecorder.AudioSource.UNPROCESSED) {
                    sourcePreGain = DspConstants.UNPROCESSED_HARDWARE_PREGAIN;
                } else if (sessionRawMode) {
                    sourcePreGain = DspConstants.RAW_MIC_HARDWARE_PREGAIN;
                } else {
                    sourcePreGain = 1.0f;
                }

                if (sessionRawMode) {
                    audioFxController.attachAndDisable(localRecord.getAudioSessionId());
                }

                synchronized (stopLock) {
                    activeAudioRecord = localRecord;
                    activeRecordReleased = false;
                }

                try {
                    localRecord.startRecording();
                    if (localRecord.getRecordingState() != AudioRecord.RECORDSTATE_RECORDING) {
                        throw new IllegalStateException("AudioRecord nie przeszedł w stan RECORDSTATE_RECORDING");
                    }
                } catch (SecurityException se) {
                    Log.e(TAG, "Brak uprawnień RECORD_AUDIO przy starcie: " + se.getMessage(), se);
                    if (mySessionId == activeSessionId) {
                        isRecording.set(false);
                        errorToReport = "Brak uprawnienia do mikrofonu (RECORD_AUDIO): " + se.getMessage();
                    }
                    return new SessionOutcome(evaluatedChunks, overallRms, stoppedEarly, shouldInvokeComplete, errorToReport);
                } catch (Exception e) {
                    Log.e(TAG, "Błąd startu nagrywania: " + e.getMessage(), e);
                    if (mySessionId == activeSessionId) {
                        isRecording.set(false);
                        errorToReport = "Błąd startu mikrofonu sprzętowego: " + e.getMessage();
                    }
                    return new SessionOutcome(evaluatedChunks, overallRms, stoppedEarly, shouldInvokeComplete, errorToReport);
                }

                int windowSize = DspConstants.CHUNK_SAMPLES; // 66150 próbek (3.0s)
                int step = windowSize / 2;                   // 33075 próbek (1.5s - 50% overlap)
                int maxWindows = Math.max(1, (int) Math.floor((maxSeconds - DspConstants.CHUNK_DURATION_SEC) / 1.5f) + 1);
                int maxCapacity = maxSeconds * targetSr + 16384;

                float[] sampleBuffer = new float[maxCapacity];
                int sampleCount = 0;

                // Odczyt porcjami ~93 ms (2048 próbek @ 22.05 kHz) niezależnie od rozmiaru bufora wewnętrznego,
                // aby zachować płynne raportowanie poziomu sygnału.
                short[] readBuffer = new short[Math.max(1, Math.min(bufferSize / 2, 2048))];
                long startTime = System.currentTimeMillis();
                long maxDurationMs = maxSeconds * 1000L;
                // Sesja kończy się po zebraniu maxWindows okien; limit zegarowy jest tylko bezpiecznikiem
                // (opóźnienie startu HAL sprawia, że w maxSeconds czasu zegarowego nie zawsze przychodzi maxSeconds audio).
                long hardTimeoutMs = maxDurationMs + 4000L;

                int nextWindowIndex = 0;
                final ButterworthDecimator decimator = new ButterworthDecimator();

                while (isRecording.get() && !isSessionCancelled(mySessionId)) {
                    long elapsedMs = System.currentTimeMillis() - startTime;
                    if (elapsedMs >= hardTimeoutMs) {
                        Log.w(TAG, "Przekroczono limit bezpieczeństwa nagrywania (" + hardTimeoutMs
                                + " ms) przed zebraniem " + maxWindows + " okien (zebrano " + nextWindowIndex + ").");
                        break;
                    }

                    int readShorts = localRecord.read(readBuffer, 0, readBuffer.length);
                    if (readShorts <= 0) {
                        if (readShorts == AudioRecord.ERROR_INVALID_OPERATION || readShorts == AudioRecord.ERROR_DEAD_OBJECT) {
                            Log.e(TAG, "Krytyczny błąd odczytu z mikrofonu HAL: " + readShorts);
                            break;
                        }
                        if (!isRecording.get() || isSessionCancelled(mySessionId)) {
                            break;
                        }
                        try {
                            Thread.sleep(10);
                        } catch (InterruptedException e) {
                            Thread.currentThread().interrupt();
                            break;
                        }
                        continue;
                    }

                    if (finalHardwareSr == 22050) {
                        for (int i = 0; i < readShorts; i++) {
                            if (sampleCount < maxCapacity) {
                                sampleBuffer[sampleCount++] = readBuffer[i] / 32768.0f;
                            }
                        }
                    } else {
                        sampleCount = decimator.decimateInto(
                                readBuffer, readShorts, 1.0f, sampleBuffer, sampleCount, maxCapacity
                        );
                    }

                    // Raportowanie poziomu RMS (zero-mean na surowym sygnale z opcjonalnym podglądem preGain)
                    if (sampleCount > 0) {
                        int rmsWindow = Math.min(sampleCount, 2048);
                        int rmsStart = sampleCount - rmsWindow;
                        double sum = 0.0;
                        for (int i = rmsStart; i < sampleCount; i++) {
                            sum += sampleBuffer[i];
                        }
                        float mean = (float) (sum / rmsWindow);
                        double sumSq = 0.0;
                        for (int i = rmsStart; i < sampleCount; i++) {
                            float d = sampleBuffer[i] - mean;
                            sumSq += d * d;
                        }
                        float currentRms = (float) Math.sqrt(sumSq / rmsWindow);
                        int progressMs = (int) Math.min(maxDurationMs, (long) sampleCount * 1000L / targetSr);
                        callback.onProgress(progressMs, (int) maxDurationMs, currentRms);
                    }

                    // Wnioskowanie wielookienkowe (rawRms liczone po usunięciu DC i przed sourcePreGain/boostem - H3)
                    while (sampleCount >= (nextWindowIndex * step + windowSize) && nextWindowIndex < maxWindows) {
                        int windowOffset = nextWindowIndex * step;
                        float[] rawWindowSamples = new float[windowSize];
                        System.arraycopy(sampleBuffer, windowOffset, rawWindowSamples, 0, windowSize);

                        AudioChunk chunk = prepareAudioChunk(
                                nextWindowIndex, rawWindowSamples, targetSr, sourcePreGain, System.currentTimeMillis()
                        );
                        evaluatedChunks.add(chunk);

                        boolean shouldStop = callback.onWindowReady(nextWindowIndex, chunk);
                        nextWindowIndex++;

                        if (shouldStop) {
                            stoppedEarly = true;
                            if (mySessionId == activeSessionId) {
                                isRecording.set(false);
                            }
                            break;
                        }
                    }

                    if (stoppedEarly || nextWindowIndex >= maxWindows) {
                        break;
                    }
                }

                double totalSum = 0.0;
                for (int i = 0; i < sampleCount; i++) {
                    totalSum += sampleBuffer[i];
                }
                float totalMean = sampleCount > 0 ? (float) (totalSum / sampleCount) : 0.0f;
                double totalSumSq = 0.0;
                for (int i = 0; i < sampleCount; i++) {
                    float d = sampleBuffer[i] - totalMean;
                    totalSumSq += d * d;
                }
                float rawOverallRms = sampleCount > 0 ? (float) Math.sqrt(totalSumSq / sampleCount) : 0.0f;
                overallRms = rawOverallRms;
                if (!evaluatedChunks.isEmpty()) {
                    float sumRawChunkRms = 0.0f;
                    for (AudioChunk c : evaluatedChunks) {
                        sumRawChunkRms += c.getRawRms();
                    }
                    overallRms = Math.max(rawOverallRms, sumRawChunkRms / evaluatedChunks.size());
                }

                if (mySessionId == activeSessionId) {
                    isRecording.set(false);
                    shouldInvokeComplete = true;
                }
                return new SessionOutcome(evaluatedChunks, overallRms, stoppedEarly, shouldInvokeComplete, errorToReport);
            } finally {
                // Wyłączne miejsce zwalniania AudioRecord i AudioFx (eliminuje wyścig / use-after-free C7)
                releaseSessionResources(localRecord);
                if (localRecord != null) {
                    needsHalCooldown = true;
                }
                if (lockHeld) {
                    recorderLock.unlock();
                }
            }
        }
    }

    private static final class SessionOutcome {
        final List<AudioChunk> evaluatedChunks;
        final float overallRms;
        final boolean stoppedEarly;
        final boolean shouldInvokeComplete;
        final String errorToReport;

        SessionOutcome(List<AudioChunk> evaluatedChunks,
                       float overallRms,
                       boolean stoppedEarly,
                       boolean shouldInvokeComplete,
                       String errorToReport) {
            this.evaluatedChunks = evaluatedChunks;
            this.overallRms = overallRms;
            this.stoppedEarly = stoppedEarly;
            this.shouldInvokeComplete = shouldInvokeComplete;
            this.errorToReport = errorToReport;
        }
    }

    private void releaseSessionResources(AudioRecord localRecord) {
        synchronized (stopLock) {
            if (localRecord != null && activeAudioRecord == localRecord) {
                activeRecordReleased = true;
                activeAudioRecord = null;
            }
            if (localRecord != null) {
                try {
                    if (localRecord.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) {
                        localRecord.stop();
                    }
                } catch (Exception e) {
                    Log.w(TAG, "Błąd podczas zatrzymywania AudioRecord w finally: " + e.getMessage());
                }
            }
        }

        audioFxController.release();

        if (localRecord != null) {
            try {
                localRecord.release();
            } catch (Exception e) {
                Log.e(TAG, "Błąd podczas zwalniania AudioRecord w finally", e);
            }
        }
    }

    static class InitResult {
        final AudioRecord record;
        final int sampleRate;
        final int bufferSize;
        final int audioSource;

        InitResult(AudioRecord record, int sampleRate, int bufferSize, int audioSource) {
            this.record = record;
            this.sampleRate = sampleRate;
            this.bufferSize = bufferSize;
            this.audioSource = audioSource;
        }
    }

    private static class SourceSrPair {
        final int source;
        final int sampleRate;

        SourceSrPair(int source, int sampleRate) {
            this.source = source;
            this.sampleRate = sampleRate;
        }
    }

    /**
     * Próba utworzenia zainicjalizowanego obiektu AudioRecord z kaskadowym fallbackiem źródeł.
     * SecurityException jest natychmiast propagowany dalej bez ponawiania prób.
     */
    @SuppressLint("MissingPermission")
    private static InitResult tryInitializeAudioRecord(int targetSr, int channelConfig, int audioFormat, boolean rawAudioMode)
            throws SecurityException {
        List<SourceSrPair> candidates = new ArrayList<>();

        if (rawAudioMode) {
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.VOICE_RECOGNITION, targetSr));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.VOICE_RECOGNITION, DspConstants.FALLBACK_SAMPLE_RATE));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.UNPROCESSED, targetSr));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.UNPROCESSED, DspConstants.FALLBACK_SAMPLE_RATE));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.MIC, targetSr));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.MIC, DspConstants.FALLBACK_SAMPLE_RATE));
        } else {
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.MIC, targetSr));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.VOICE_RECOGNITION, targetSr));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.MIC, DspConstants.FALLBACK_SAMPLE_RATE));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.VOICE_RECOGNITION, DspConstants.FALLBACK_SAMPLE_RATE));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.UNPROCESSED, targetSr));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.UNPROCESSED, DspConstants.FALLBACK_SAMPLE_RATE));
        }

        for (SourceSrPair pair : candidates) {
            int minBuf = AudioRecord.getMinBufferSize(pair.sampleRate, channelConfig, audioFormat);
            if (minBuf <= 0) {
                continue;
            }
            // Bufor wewnętrzny AudioRecord mieści >= 2.0 s audio (PCM16 mono = 2 bajty/próbkę), aby
            // synchroniczna inferencja okna (RPM + STFT + strażnik DSP + ONNX) nie powodowała overrunu
            // i gubienia próbek między kolejnymi odczytami.
            int bufferSize = Math.max(Math.max(minBuf * 2, 4096), pair.sampleRate * 2 * 2);

            try {
                AudioRecord record = new AudioRecord(pair.source, pair.sampleRate, channelConfig, audioFormat, bufferSize);
                if (record.getState() == AudioRecord.STATE_INITIALIZED) {
                    Log.i(TAG, "AudioRecord pomyślnie zainicjalizowany ze źródłem: " +
                            getSourceName(pair.source) + " (" + pair.sampleRate + " Hz, rawMode=" + rawAudioMode + ")");
                    return new InitResult(record, pair.sampleRate, bufferSize, pair.source);
                }
                record.release();
            } catch (SecurityException se) {
                throw se;
            } catch (Exception e) {
                Log.w(TAG, "Inicjalizacja źródła " + getSourceName(pair.source) +
                        " (" + pair.sampleRate + " Hz) nie powiodła się: " + e.getMessage());
            }
        }

        return null;
    }

    /**
     * Przygotowuje AudioChunk z surowego okna 22050 Hz (H3):
     * 1. Usuwa DC offset i liczy rawRms PRZED sourcePreGain i Auto-Gain boostem.
     * 2. Zabezpiecza sourcePreGain przed sztucznym przesterowaniem (> 1.0f).
     * 3. Stosuje Auto-Gain boost wyłącznie w paśmie [RMS_MIN_BOOSTABLE_THRESHOLD, RMS_QUIET_BOOST_THRESHOLD).
     */
    public static AudioChunk prepareAudioChunk(
            int windowIndex,
            float[] rawWindowSamples,
            int sampleRate,
            float sourcePreGain,
            long timestamp
    ) {
        if (rawWindowSamples == null || rawWindowSamples.length == 0) {
            return new AudioChunk(windowIndex, new float[0], sampleRate, 0.0f, 0.0f, new float[0], timestamp);
        }

        int n = rawWindowSamples.length;
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            float s = rawWindowSamples[i];
            sum += Float.isFinite(s) ? s : 0.0f;
        }
        float mean = (float) (sum / n);

        float[] rawClean = new float[n];
        double sumSq = 0.0;
        float rawPeak = 0.0f;
        for (int i = 0; i < n; i++) {
            float s = rawWindowSamples[i];
            float clean = Float.isFinite(s) ? (s - mean) : 0.0f;
            rawClean[i] = clean;
            sumSq += (double) clean * clean;
            float abs = Math.abs(clean);
            if (abs > rawPeak) {
                rawPeak = abs;
            }
        }
        float rawRms = (float) Math.sqrt(sumSq / n);

        float effectivePreGain = Float.isFinite(sourcePreGain) ? sourcePreGain : 1.0f;
        if (effectivePreGain > 1.0f && rawPeak > 1e-6f && (rawPeak * effectivePreGain) > 1.0f) {
            effectivePreGain = Math.max(1.0f, 0.99f / rawPeak);
        }

        float[] windowSamples = new float[n];
        for (int i = 0; i < n; i++) {
            windowSamples[i] = rawClean[i] * effectivePreGain;
        }

        float windowRms = AudioPreprocessor.computeRms(windowSamples);
        if (windowRms >= DspConstants.RMS_MIN_BOOSTABLE_THRESHOLD && windowRms < DspConstants.RMS_QUIET_BOOST_THRESHOLD) {
            AudioPreprocessor.checkAndBoostAudioInPlace(windowSamples, DspConstants.TARGET_BOOST_RMS);
            windowRms = AudioPreprocessor.computeRms(windowSamples);
        }

        return new AudioChunk(windowIndex, windowSamples, sampleRate, windowRms, rawRms, rawClean, timestamp);
    }

    private static String getSourceName(int source) {
        switch (source) {
            case MediaRecorder.AudioSource.UNPROCESSED: return "UNPROCESSED";
            case MediaRecorder.AudioSource.VOICE_RECOGNITION: return "VOICE_RECOGNITION";
            case MediaRecorder.AudioSource.MIC: return "MIC";
            default: return String.valueOf(source);
        }
    }
}
