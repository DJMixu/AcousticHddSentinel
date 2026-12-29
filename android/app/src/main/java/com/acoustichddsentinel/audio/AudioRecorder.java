package com.acoustichddsentinel.audio;

import android.annotation.SuppressLint;
import android.content.Context;
import android.media.AudioDeviceInfo;
import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioRecord;
import android.media.AudioTimestamp;
import android.media.MediaRecorder;
import android.media.audiofx.AcousticEchoCanceler;
import android.media.audiofx.AutomaticGainControl;
import android.media.audiofx.NoiseSuppressor;
import android.util.Log;

import com.acoustichddsentinel.dsp.AudioPreprocessor;
import com.acoustichddsentinel.dsp.DspConstants;

import java.util.ArrayList;
import java.util.Arrays;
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

    /**
     * Rozbieg HAL: pierwsze ~300-500 ms po startRecording() zawiera rampę wzmocnienia / zera /
     * transjent włączenia mikrofonu. Odrzucamy stałe 400 ms przechwyconego audio (po decymacji,
     * w domenie 22050 Hz) przed oknem 0, aby okno 0 nie widziało artefaktów startu.
     */
    static final int HAL_WARMUP_DISCARD_MS = 400;
    static final int HAL_WARMUP_DISCARD_SAMPLES = DspConstants.SAMPLE_RATE * HAL_WARMUP_DISCARD_MS / 1000; // 8820

    /**
     * Antyaliasingowy FIR o fazie liniowej (79 tapów, equiripple / Parks-McClellan, scipy.signal.remez,
     * fs = 44100 Hz, pasmo 0-10000 Hz, zaporowe od 12050 Hz, suma tapów = 1). Zastępuje Butterwortha
     * 4. rzędu (fc 9.5 kHz), który dawał tylko -13 dB przy 12.05 kHz (alias na 10 kHz) i -4.5 dB przy 10 kHz.
     * Odpowiedź (float32): 1 kHz 0.00 dB, 10 kHz 0.00 dB (falistość pasma <= 0.009 dB),
     * 11.025 kHz -6.0 dB (nowe Nyquist, właściwość półpasmowa), >= 12.05 kHz <= -65.7 dB.
     * Opóźnienie grupowe stałe: 39 próbek 44.1 kHz (~0.88 ms). Koszt: 79 MAC na próbkę wyjściową.
     * Generator: remez(79, [0, 10000, 12050, 22050], [1, 0], fs=44100), normalizacja do sumy 1.
     */
    static final float[] AA_FIR_TAPS = {
            -0.00046281542745418847f, -4.354020006758219e-07f, 0.0005417359643615782f, -2.1064174404727964e-07f, -0.0008455458446405828f,
            -7.7864206105005e-07f, 0.0012527459766715765f, 1.4087231647863518e-07f, -0.0017816616455093026f, -9.170357770926785e-07f,
            0.0024596136063337326f, 5.712091137866082e-07f, -0.003310881555080414f, -1.2652719760808395e-06f, 0.004371530842036009f,
            1.1809235047621769e-06f, -0.005679375492036343f, -1.91527692550153e-06f, 0.007288629189133644f, 1.5631701444362989e-06f,
            -0.009266446344554424f, -2.454998366374639e-06f, 0.011714133433997631f, 2.0442653294594493e-06f, -0.014778221026062965f,
            -3.013604782609036e-06f, 0.018700310960412025f, 2.5232372991013108e-06f, -0.023891180753707886f, -3.3097478535637492e-06f,
            0.03113672509789467f, 2.8225524602021324e-06f, -0.04212106391787529f, -3.538897772159544e-06f, 0.06124624237418175f,
            2.9871700917283306e-06f, -0.10467267036437988f, -3.6009325867780717e-06f, 0.31797605752944946f, 0.500259518623352f,
            0.31797605752944946f, -3.6009325867780717e-06f, -0.10467267036437988f, 2.9871700917283306e-06f, 0.06124624237418175f,
            -3.538897772159544e-06f, -0.04212106391787529f, 2.8225524602021324e-06f, 0.03113672509789467f, -3.3097478535637492e-06f,
            -0.023891180753707886f, 2.5232372991013108e-06f, 0.018700310960412025f, -3.013604782609036e-06f, -0.014778221026062965f,
            2.0442653294594493e-06f, 0.011714133433997631f, -2.454998366374639e-06f, -0.009266446344554424f, 1.5631701444362989e-06f,
            0.007288629189133644f, -1.91527692550153e-06f, -0.005679375492036343f, 1.1809235047621769e-06f, 0.004371530842036009f,
            -1.2652719760808395e-06f, -0.003310881555080414f, 5.712091137866082e-07f, 0.0024596136063337326f, -9.170357770926785e-07f,
            -0.0017816616455093026f, 1.4087231647863518e-07f, 0.0012527459766715765f, -7.7864206105005e-07f, -0.0008455458446405828f,
            -2.1064174404727964e-07f, 0.0005417359643615782f, -4.354020006758219e-07f, -0.00046281542745418847f,
    };

    /**
     * Antyaliasingowy FIR (AA_FIR_TAPS) z decymacją 2:1 z 44100 Hz do 22050 Hz.
     * Nazwa klasy zachowana dla zgodności API. Stan (linia opóźniająca + faza decymacji)
     * jest zachowywany między wywołaniami, więc przetwarzanie porcjami == jedno wywołanie.
     * Zachowywana jest pierwsza próbka każdej pary (indeksy 0, 2, 4, ... strumienia wejściowego).
     */
    public static class ButterworthDecimator {
        private static final int NTAPS = AA_FIR_TAPS.length;
        // Podwójny bufor kołowy: hist[pos + k] == x[n - k] dla k in [0, NTAPS), bez modulo w pętli MAC.
        private final float[] hist = new float[2 * NTAPS];
        private int pos = 0;
        private boolean decimateToggle = false;

        public void reset() {
            java.util.Arrays.fill(hist, 0.0f);
            pos = 0;
            decimateToggle = false;
        }

        /** Wpycha próbkę do linii opóźniającej; zwraca true, gdy ta próbka daje próbkę wyjściową. */
        private boolean push(float s) {
            pos = (pos == 0) ? NTAPS - 1 : pos - 1;
            hist[pos] = s;
            hist[pos + NTAPS] = s;
            decimateToggle = !decimateToggle;
            return decimateToggle;
        }

        private float convolve() {
            final float[] h = AA_FIR_TAPS;
            final float[] x = hist;
            final int p = pos;
            float acc = 0.0f;
            for (int k = 0; k < NTAPS; k++) {
                acc += h[k] * x[p + k];
            }
            return acc;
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
                if (push(s) && idx < maxCapacity) {
                    outputBuffer22k[idx++] = convolve();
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
                if (push(s) && outIdx < output22k.length) {
                    output22k[outIdx++] = convolve();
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
                if (push(s) && outIdx < output22k.length) {
                    output22k[outIdx++] = convolve();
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

        /**
         * Szacowana utrata audio przez przepełnienie bufora AudioRecord (ms), wołana przed onStreamComplete,
         * gdy szacunek > 0. Domyślnie ignorowana.
         */
        default void onAudioGap(int lostMs) {
        }

        /** Okna, których nie nagrano (błąd HAL, limit czasu) albo nie oceniono (timeout); przed onStreamComplete. */
        default void onWindowsLost(int count) {
        }

        /**
         * Przesterowanie wejścia przed decymacją (udział próbek |s| >= 32700 po rozbiegu HAL), wołane przed
         * onStreamComplete, gdy udział >= {@link InputClippingMeter#WARNING_FRACTION}. Tylko ostrzeżenie jakości.
         */
        default void onInputClipping(float clippedFraction) {
        }

        /**
         * Surowe audio całej sesji (przed pre-gain/boostem) do zapisu holdoutu z telefonu; wołane przed
         * onStreamComplete. Domyślnie ignorowane.
         */
        default void onRawSessionAudio(RawSessionAudio audio) {
        }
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

    /** Limit oczekiwania na ocenę zaległych okien po zakończeniu nagrywania. */
    static final long INFERENCE_DRAIN_TIMEOUT_MS = 30_000L;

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
        this((Context) null);
    }

    /**
     * @param context dowolny Context (zapisywany jest tylko getApplicationContext()); umożliwia
     *                wybór wbudowanego mikrofonu (setPreferredDevice) oraz detekcję wsparcia
     *                UNPROCESSED przez AudioManager. Przy null obie funkcje są pomijane.
     */
    public AudioRecorder(Context context) {
        final AudioManager audioManager = resolveAudioManager(context);
        this.recordInitializer = (targetSr, channelConfig, audioFormat, rawAudioMode) ->
                tryInitializeAudioRecord(targetSr, channelConfig, audioFormat, rawAudioMode, audioManager);
    }

    private static AudioManager resolveAudioManager(Context context) {
        if (context == null) {
            return null;
        }
        try {
            Context app = context.getApplicationContext();
            Context ctx = app != null ? app : context;
            return (AudioManager) ctx.getSystemService(Context.AUDIO_SERVICE);
        } catch (Exception e) {
            Log.w(TAG, "Brak dostępu do AudioManager: " + e.getMessage());
            return null;
        }
    }

    AudioRecorder(RecordInitializer recordInitializer) {
        this.recordInitializer = recordInitializer != null
                ? recordInitializer
                : (targetSr, channelConfig, audioFormat, rawAudioMode) ->
                        tryInitializeAudioRecord(targetSr, channelConfig, audioFormat, rawAudioMode, null);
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
                    logInputRoute(localRecord, finalHardwareSr);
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
                // Inferencja na osobnym wątku: odczyt AudioRecord nie czeka na model (modelLock, ładowanie),
                // więc bufor HAL (2 s) nie przepełnia się w trakcie oceny okna.
                final WindowInferencePipeline pipeline = new WindowInferencePipeline(
                        callback::onWindowReady, "WindowInference-" + mySessionId);
                // Luki w nagraniu: framePosition z getTimestamp() vs ramki odczytane (tolerancja 100 ms jittera HAL)
                final AudioGapEstimator gapEstimator = new AudioGapEstimator(finalHardwareSr / 10L,
                        bufferSize / 2 / readBuffer.length + 4);
                final AudioTimestamp audioTimestamp = new AudioTimestamp();
                // Przesterowanie liczone na surowym PCM przed filtrem/decymacją (po nich wierzchołki są zaokrąglone)
                final InputClippingMeter clippingMeter = new InputClippingMeter();
                long framesRead = 0L;
                boolean aborted = false; // błąd HAL albo limit czasu, nie decyzja użytkownika ani algorytmu
                try {
                final ButterworthDecimator decimator = new ButterworthDecimator();
                // Pozostała liczba próbek (22050 Hz) rozbiegu HAL do odrzucenia przed oknem 0
                int warmupRemaining = HAL_WARMUP_DISCARD_SAMPLES;

                while (isRecording.get() && !isSessionCancelled(mySessionId)) {
                    long elapsedMs = System.currentTimeMillis() - startTime;
                    if (elapsedMs >= hardTimeoutMs) {
                        Log.w(TAG, "Przekroczono limit bezpieczeństwa nagrywania (" + hardTimeoutMs
                                + " ms) przed zebraniem " + maxWindows + " okien (zebrano " + nextWindowIndex + ").");
                        aborted = true;
                        break;
                    }

                    int readShorts = localRecord.read(readBuffer, 0, readBuffer.length);
                    if (readShorts <= 0) {
                        if (readShorts == AudioRecord.ERROR_INVALID_OPERATION || readShorts == AudioRecord.ERROR_DEAD_OBJECT) {
                            Log.e(TAG, "Krytyczny błąd odczytu z mikrofonu HAL: " + readShorts);
                            aborted = isRecording.get() && !isSessionCancelled(mySessionId);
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

                    framesRead += readShorts;
                    if (warmupRemaining <= 0) {
                        clippingMeter.accumulate(readBuffer, readShorts);
                    }
                    if (localRecord.getTimestamp(audioTimestamp, AudioTimestamp.TIMEBASE_MONOTONIC) == AudioRecord.SUCCESS) {
                        gapEstimator.update(audioTimestamp.framePosition, framesRead);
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

                    // Odrzucenie rozbiegu HAL (filtr decymatora przechodzi przez rozbieg i jest już ustalony)
                    if (warmupRemaining > 0 && sampleCount > 0) {
                        int drop = Math.min(sampleCount, warmupRemaining);
                        int keep = sampleCount - drop;
                        if (keep > 0) {
                            System.arraycopy(sampleBuffer, drop, sampleBuffer, 0, keep);
                        }
                        sampleCount = keep;
                        warmupRemaining -= drop;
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
                        if (!pipeline.submit(nextWindowIndex, chunk)) {
                            break;
                        }
                        nextWindowIndex++;
                    }

                    if (pipeline.isStopRequested()) {
                        stoppedEarly = true;
                        if (mySessionId == activeSessionId) {
                            isRecording.set(false);
                        }
                        break;
                    }
                    if (nextWindowIndex >= maxWindows) {
                        break;
                    }
                }
                } finally {
                    // Zastąpiona sesja: okna nieocenione są pomijane. Ręczne zatrzymanie ocenia okna już nagrane;
                    // anulowanie w ViewModel i tak kończy ocenę natychmiast (bramka sesji w onWindowReady).
                    if (mySessionId != activeSessionId) {
                        pipeline.cancel();
                    }
                    evaluatedChunks = pipeline.finish(INFERENCE_DRAIN_TIMEOUT_MS);
                }
                if (pipeline.isStopRequested()) {
                    stoppedEarly = true;
                } else {
                    int missing = (aborted ? maxWindows : nextWindowIndex) - evaluatedChunks.size();
                    if (missing > 0) {
                        callback.onWindowsLost(missing);
                    }
                }
                int lostMs = gapEstimator.getLostMs(finalHardwareSr);
                if (lostMs > 0) {
                    Log.w(TAG, "Wykryto lukę w nagraniu: ~" + lostMs + " ms utraconego audio (przepełnienie bufora AudioRecord).");
                    callback.onAudioGap(lostMs);
                }
                if (clippingMeter.isWarning()) {
                    Log.w(TAG, "Przesterowanie wejścia: " + clippingMeter.getClippedSamples() + "/"
                            + clippingMeter.getTotalSamples() + " próbek |s| >= " + InputClippingMeter.CLIP_LEVEL);
                    callback.onInputClipping(clippingMeter.getClippedFraction());
                }
                if (sampleCount > 0) {
                    callback.onRawSessionAudio(new RawSessionAudio(Arrays.copyOf(sampleBuffer, sampleCount),
                            targetSr, finalHardwareSr, getSourceName(actualSource), sourcePreGain));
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
    private static InitResult tryInitializeAudioRecord(int targetSr, int channelConfig, int audioFormat, boolean rawAudioMode,
                                                       AudioManager audioManager)
            throws SecurityException {
        List<SourceSrPair> candidates = new ArrayList<>();

        if (rawAudioMode && isUnprocessedSupported(audioManager)) {
            // Urządzenie deklaruje UNPROCESSED (PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED): płaskie pasmo bez DSP mowy
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.UNPROCESSED, targetSr));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.UNPROCESSED, DspConstants.FALLBACK_SAMPLE_RATE));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.VOICE_RECOGNITION, targetSr));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.VOICE_RECOGNITION, DspConstants.FALLBACK_SAMPLE_RATE));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.MIC, targetSr));
            candidates.add(new SourceSrPair(MediaRecorder.AudioSource.MIC, DspConstants.FALLBACK_SAMPLE_RATE));
        } else if (rawAudioMode) {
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
                    preferBuiltInMic(record, audioManager);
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

    /** true, gdy AudioManager deklaruje wsparcie AudioSource.UNPROCESSED (API 24+, minSdk 26). */
    private static boolean isUnprocessedSupported(AudioManager audioManager) {
        if (audioManager == null) {
            return false;
        }
        try {
            return "true".equalsIgnoreCase(
                    audioManager.getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED));
        } catch (Exception e) {
            Log.w(TAG, "Nie można odczytać PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED: " + e.getMessage());
            return false;
        }
    }

    /**
     * Wskazuje wbudowany mikrofon (TYPE_BUILTIN_MIC) jako preferowane wejście, aby słuchawki BT
     * (SCO 8/16 kHz, brak pasma > 4-8 kHz) ani mikrofon przewodowy nie przejęły nagrania.
     * Wywoływane przed startRecording(). Brak AudioManager lub brak wbudowanego mikrofonu: bez zmian.
     */
    private static void preferBuiltInMic(AudioRecord record, AudioManager audioManager) {
        if (record == null || audioManager == null) {
            return;
        }
        try {
            AudioDeviceInfo[] inputs = audioManager.getDevices(AudioManager.GET_DEVICES_INPUTS);
            if (inputs == null) {
                return;
            }
            for (AudioDeviceInfo dev : inputs) {
                if (dev != null && dev.getType() == AudioDeviceInfo.TYPE_BUILTIN_MIC) {
                    boolean ok = record.setPreferredDevice(dev);
                    Log.i(TAG, "setPreferredDevice(TYPE_BUILTIN_MIC id=" + dev.getId() + "): " + ok);
                    return;
                }
            }
            Log.w(TAG, "Brak wejścia TYPE_BUILTIN_MIC na liście urządzeń; trasa systemowa bez zmian.");
        } catch (Exception e) {
            Log.w(TAG, "Nie udało się ustawić preferowanego mikrofonu: " + e.getMessage());
        }
    }

    /** Loguje faktyczną trasę wejścia i częstotliwość próbkowania po startRecording(). */
    private static void logInputRoute(AudioRecord record, int requestedSr) {
        if (record == null) {
            return;
        }
        try {
            int actualSr = record.getSampleRate();
            AudioDeviceInfo routed = record.getRoutedDevice();
            int type = routed != null ? routed.getType() : -1;
            Log.i(TAG, "Trasa wejścia: routedDeviceType=" + type
                    + (routed != null ? " (" + routed.getProductName() + ")" : " (nieznana)")
                    + ", sampleRate=" + actualSr + " Hz (żądane " + requestedSr + " Hz)");
            if (type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO) {
                Log.w(TAG, "Wejście przekierowane na Bluetooth SCO (8/16 kHz, brak pasma > 4-8 kHz): "
                        + "wynik diagnozy będzie niewiarygodny. Odłącz słuchawki BT.");
            }
            if (actualSr != requestedSr) {
                Log.w(TAG, "Faktyczne sampleRate (" + actualSr + " Hz) różni się od żądanego (" + requestedSr + " Hz).");
            }
        } catch (Exception e) {
            Log.w(TAG, "Nie można odczytać trasy wejścia: " + e.getMessage());
        }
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
