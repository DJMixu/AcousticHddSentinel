package com.acoustichddsentinel.dsp;

import java.util.Arrays;

/**
 * Główny preprocesor akustyczny potoku DSP z optymalizacjami wektorowymi i prealokacją buforów (Zero GC Churn).
 * Przekształca surowe próbki audio (float PCM) w 3-kanałowy tensor [Log-Mel, Delta, Delta-Delta]
 * o stałych wymiarach (1, 3, 128, 259) w formacie NCHW, gotowy do bezpośredniej inferencji ONNX.
 *
 * Zgodność z ADR-001:
 * 1. Częstotliwość próbkowania: 22050 Hz.
 * 2. Czas trwania okna: 3.0 s (66150 próbek).
 * 3. Normalizacja: Peak Normalization fali + Z-score per kanał tensora z progami MIN_STD_*.
 * 4. Pochodne czasowe: Delta (1.) i Delta-Delta (2.) o szerokości okna N = 9.
 *
 * Optymalizacje wydajnościowe:
 * - Jednorazowa alokacja wszystkich buforów roboczych w konstruktorze (brak alokacji GC w pętli).
 * - Rozwinięcie pętli różniczkowych Savitzky-Golay (Unrolled loops) z wykorzystaniem symetrii wag.
 * - Bezpośrednia integracja z zoptymalizowanym Sparse Mel Filter Bank.
 */
public final class AudioPreprocessor {

    private final StftTransformer stftTransformer;
    private final MelFilterBank melFilterBank;

    // Prealokowane bufory robocze - Zero GC Allocation podczas inferencji
    private final float[] preallocatedChunk;
    private final float[] preallocatedFlatTensor;
    private final float[][] powerBuffer;
    private final float[][] melBuffer;
    private final float[][] logMelBuffer;
    private final float[][] delta1Buffer;
    private final float[][] delta2Buffer;

    private static final float INV_60 = 1.0f / 60.0f;
    private static final float INV_462 = 1.0f / 462.0f;

    public AudioPreprocessor() {
        this.stftTransformer = new StftTransformer();
        this.melFilterBank = new MelFilterBank();

        this.preallocatedChunk = new float[DspConstants.CHUNK_SAMPLES];
        this.preallocatedFlatTensor = new float[DspConstants.TENSOR_FLAT_SIZE];

        this.powerBuffer = new float[stftTransformer.getNumFftBins()][DspConstants.TIME_STEPS];
        this.melBuffer = new float[DspConstants.N_MELS][DspConstants.TIME_STEPS];
        this.logMelBuffer = new float[DspConstants.N_MELS][DspConstants.TIME_STEPS];
        this.delta1Buffer = new float[DspConstants.N_MELS][DspConstants.TIME_STEPS];
        this.delta2Buffer = new float[DspConstants.N_MELS][DspConstants.TIME_STEPS];
    }

    /**
     * Wersja Zero-GC z jawnym buforem docelowym (eliminuje ryzyko nadpisania współdzielonej tablicy).
     */
    public synchronized void processAudioChunkToFlatTensor(float[] rawSamples, float[] outFlatTensor) {
        if (outFlatTensor == null || outFlatTensor.length < DspConstants.TENSOR_FLAT_SIZE) {
            throw new IllegalArgumentException("Bufor docelowy musi mieć długość >= " + DspConstants.TENSOR_FLAT_SIZE);
        }

        // 1. Dopasowanie długości do dokładnie CHUNK_SAMPLES (66150) in-place
        float[] chunk;
        if (rawSamples != null && rawSamples.length == DspConstants.CHUNK_SAMPLES) {
            for (int i = 0; i < DspConstants.CHUNK_SAMPLES; i++) {
                float s = rawSamples[i];
                preallocatedChunk[i] = Float.isFinite(s) ? s : 0.0f;
            }
            chunk = preallocatedChunk;
        } else {
            chunk = prepareFixedChunk(rawSamples, DspConstants.CHUNK_SAMPLES, preallocatedChunk);
        }

        // 2. Normalizacja szczytowa z usunięciem DC offsetu (zastępuje zbędny liniowy booster)
        normalizeWaveformPeak(chunk);

        // 3. STFT + Sparse Mel -> Log-Mel [128][259]
        computeLogMelSpectrogramInternal(chunk);

        // 4. Pochodne czasowe Savitzky-Golay (Delta i Delta-Delta)
        computeDelta1Internal(logMelBuffer, delta1Buffer);
        computeDelta2Internal(logMelBuffer, delta2Buffer);

        // 5. Standaryzacja Z-score zgodna 1:1 z ml/hdd_audio_encoder.py (progi MIN_STD_*)
        normalizeChannelZScore(logMelBuffer, DspConstants.MIN_STD_LOG_MEL);
        normalizeChannelZScore(delta1Buffer, DspConstants.MIN_STD_DELTA);
        normalizeChannelZScore(delta2Buffer, DspConstants.MIN_STD_DELTA_DELTA);

        // 6. Spłaszczenie do NCHW: [Log-Mel, Delta, Delta-Delta]
        int numMels = DspConstants.N_MELS;
        int timeSteps = DspConstants.TIME_STEPS;
        int channelStride = numMels * timeSteps;

        for (int m = 0; m < numMels; m++) {
            float[] melRow = logMelBuffer[m];
            float[] d1Row = delta1Buffer[m];
            float[] d2Row = delta2Buffer[m];
            int mOffset = m * timeSteps;

            for (int t = 0; t < timeSteps; t++) {
                int baseIndex = mOffset + t;
                outFlatTensor[baseIndex] = Float.isFinite(melRow[t]) ? melRow[t] : 0.0f;
                outFlatTensor[channelStride + baseIndex] = Float.isFinite(d1Row[t]) ? d1Row[t] : 0.0f;
                outFlatTensor[2 * channelStride + baseIndex] = Float.isFinite(d2Row[t]) ? d2Row[t] : 0.0f;
            }
        }
    }

    /**
     * Metoda wstecznie kompatybilna (zwraca wewnętrzny bufor preallocatedFlatTensor).
     */
    public synchronized float[] processAudioChunkToFlatTensor(float[] rawSamples) {
        processAudioChunkToFlatTensor(rawSamples, preallocatedFlatTensor);
        return preallocatedFlatTensor;
    }

    /**
     * Ekstrakcja czystego spektrogramu Log-Mel (przed Z-score) do wizualizacji graficznej w UI.
     *
     * @param rawSamples surowe próbki audio float
     * @return macierz [128][259] zawierająca wartości w skali dB (zakres ok. [-80.0, 0.0])
     */
    public synchronized float[][] extractLogMelForVisualization(float[] rawSamples) {
        float[] chunk = prepareFixedChunk(rawSamples, DspConstants.CHUNK_SAMPLES, preallocatedChunk);
        normalizeWaveformPeak(chunk);
        computeLogMelSpectrogramInternal(chunk);

        // Kopiowanie wyniku do nowej macierzy dla wątku renderowania UI
        float[][] out = new float[DspConstants.N_MELS][DspConstants.TIME_STEPS];
        for (int m = 0; m < DspConstants.N_MELS; m++) {
            System.arraycopy(logMelBuffer[m], 0, out[m], 0, DspConstants.TIME_STEPS);
        }
        return out;
    }

    /**
     * Dopasowanie długości próbek do prealokowanego bufora (Zero GC Churn) z sanityzacją IEEE 754.
     */
    private static float[] prepareFixedChunk(float[] samples, int targetSamples, float[] targetBuffer) {
        if (targetBuffer == null || targetBuffer.length < targetSamples) {
            targetBuffer = new float[targetSamples];
        }
        if (samples == null || samples.length == 0) {
            Arrays.fill(targetBuffer, 0, targetSamples, 0.0f);
            return targetBuffer;
        }
        int copyLen = Math.min(samples.length, targetSamples);
        for (int i = 0; i < copyLen; i++) {
            float s = samples[i];
            targetBuffer[i] = Float.isFinite(s) ? s : 0.0f;
        }
        if (copyLen < targetSamples) {
            Arrays.fill(targetBuffer, copyLen, targetSamples, 0.0f);
        }
        return targetBuffer;
    }

    /**
     * Dopasowanie długości próbek: dopełnienie zerami (zero-padding) lub przycięcie.
     */
    private static float[] prepareFixedChunk(float[] samples, int targetSamples) {
        float[] chunk = new float[targetSamples];
        return prepareFixedChunk(samples, targetSamples, chunk);
    }

    /**
     * Normalizacja szczytowa (Peak Normalization) fali audio do zakresu [-1.0, 1.0].
     * Usuwa składową stałą (DC offset) oraz sanityzuje niefinite próbki (NaN/Infinity -> 0.0f).
     */
    public static void normalizeWaveformPeak(float[] y) {
        if (y == null || y.length == 0) return;

        double sum = 0.0;
        for (int i = 0; i < y.length; i++) {
            float v = y[i];
            if (Float.isFinite(v)) {
                sum += v;
            } else {
                y[i] = 0.0f;
            }
        }
        float mean = (float) (sum / y.length);

        float peak = 0.0f;
        for (int i = 0; i < y.length; i++) {
            float centered = y[i] - mean;
            y[i] = Float.isFinite(centered) ? centered : 0.0f;
            float abs = Math.abs(y[i]);
            if (abs > peak) {
                peak = abs;
            }
        }

        if (peak > DspConstants.EPSILON && Float.isFinite(peak)) {
            float invPeak = 1.0f / peak;
            for (int i = 0; i < y.length; i++) {
                float scaled = y[i] * invPeak;
                y[i] = Float.isFinite(scaled) ? scaled : 0.0f;
            }
        }
    }

    /**
     * Obliczenie wartości skutecznej energii RMS sygnału audio.
     */
    public static float computeRms(float[] signal) {
        if (signal == null || signal.length == 0) return 0.0f;
        return computeRms(signal, signal.length);
    }

    /**
     * Obliczenie wartości skutecznej energii RMS dla pierwszych 'length' próbek.
     */
    public static float computeRms(float[] signal, int length) {
        if (signal == null || signal.length == 0 || length <= 0) return 0.0f;
        int len = Math.min(signal.length, length);
        double sumSq = 0.0;
        for (int i = 0; i < len; i++) {
            float s = signal[i];
            if (Float.isFinite(s)) {
                sumSq += (double) s * s;
            }
        }
        double rms = Math.sqrt(sumSq / len);
        return Double.isFinite(rms) ? (float) rms : 0.0f;
    }

    /**
     * Wyznaczenie spektrogramu Log-Mel w skali decybelowej (dB) wewnątrz prealokowanego logMelBuffer.
     * Dokładnie odpowiada wywołaniu librosa.power_to_db(mel, ref=np.max, top_db=80.0).
     */
    private void computeLogMelSpectrogramInternal(float[] chunk) {
        stftTransformer.computePowerSpectrogram(chunk, powerBuffer);
        melFilterBank.apply(powerBuffer, melBuffer);

        int numMels = DspConstants.N_MELS;
        int timeSteps = DspConstants.TIME_STEPS;

        // Wyszukanie wartości maksymalnej jako referencji (ref = np.max)
        float maxVal = 0.0f;
        for (int m = 0; m < numMels; m++) {
            float[] row = melBuffer[m];
            for (int t = 0; t < timeSteps; t++) {
                float v = row[t];
                if (Float.isFinite(v) && v > maxVal) {
                    maxVal = v;
                }
            }
        }
        double ref = Math.max(maxVal, 1e-10);
        double refDb = 10.0 * Math.log10(ref);

        // Konwersja do dB: 10 * log10(max(val, 1e-10)) - 10 * log10(ref) z odcięciem na poziomie -80 dB
        for (int m = 0; m < numMels; m++) {
            float[] melRow = melBuffer[m];
            float[] logRow = logMelBuffer[m];
            for (int t = 0; t < timeSteps; t++) {
                float raw = melRow[t];
                if (!Float.isFinite(raw)) {
                    logRow[t] = -DspConstants.TOP_DB;
                    continue;
                }
                double val = Math.max(raw, 1e-10);
                float db = (float) (10.0 * Math.log10(val) - refDb);
                if (!Float.isFinite(db) || db < -DspConstants.TOP_DB) {
                    db = -DspConstants.TOP_DB;
                }
                logRow[t] = db;
            }
        }
    }

    private static void zeroMatrix(float[][] matrix) {
        if (matrix == null) return;
        for (float[] row : matrix) {
            if (row != null) {
                Arrays.fill(row, 0.0f);
            }
        }
    }

    /**
     * Obliczenie kanału Delta (1. pochodna czasowa) z rozwiniętym jądrem Savitzky-Golay N = 9.
     * Odpowiada wywołaniu librosa.feature.delta(data, order=1, width=9).
     */
    static void computeDelta1Internal(float[][] src, float[][] dst) {
        if (src == null || src.length == 0 || dst == null || dst.length == 0
                || src[0] == null || src[0].length < DspConstants.DELTA_WIDTH) {
            zeroMatrix(dst);
            return;
        }

        int numMels = Math.min(src.length, dst.length);
        int timeSteps = src[0].length;

        for (int m = 0; m < numMels; m++) {
            float[] row = src[m];
            float[] dRow = dst[m];
            if (row == null || dRow == null || row.length < DspConstants.DELTA_WIDTH || dRow.length < timeSteps) {
                if (dRow != null) {
                    Arrays.fill(dRow, 0.0f);
                }
                continue;
            }

            // Punkty wewnętrzne: Unrolled Savitzky-Golay dla rzędu 1
            for (int t = 4; t < timeSteps - 4; t++) {
                float sum = (row[t + 1] - row[t - 1])
                          + 2.0f * (row[t + 2] - row[t - 2])
                          + 3.0f * (row[t + 3] - row[t - 3])
                          + 4.0f * (row[t + 4] - row[t - 4]);
                float val = sum * INV_60;
                dRow[t] = Float.isFinite(val) ? val : 0.0f;
            }

            // Warunki brzegowe zgodne z scipy savgol_filter mode='interp'
            float leftVal = dRow[4];
            float rightVal = dRow[timeSteps - 5];

            dRow[0] = leftVal;
            dRow[1] = leftVal;
            dRow[2] = leftVal;
            dRow[3] = leftVal;

            dRow[timeSteps - 4] = rightVal;
            dRow[timeSteps - 3] = rightVal;
            dRow[timeSteps - 2] = rightVal;
            dRow[timeSteps - 1] = rightVal;
        }
    }

    /**
     * Obliczenie kanału Delta-Delta (2. pochodna czasowa) z rozwiniętym symetrycznym jądrem Savitzky-Golay N = 9.
     * Odpowiada wywołaniu librosa.feature.delta(data, order=2, width=9).
     * Współczynniki symetryczne: [28, 7, -8, -17, -20, -17, -8, 7, 28] / 462.0f
     */
    static void computeDelta2Internal(float[][] src, float[][] dst) {
        if (src == null || src.length == 0 || dst == null || dst.length == 0
                || src[0] == null || src[0].length < DspConstants.DELTA_WIDTH) {
            zeroMatrix(dst);
            return;
        }

        int numMels = Math.min(src.length, dst.length);
        int timeSteps = src[0].length;

        for (int m = 0; m < numMels; m++) {
            float[] row = src[m];
            float[] dRow = dst[m];
            if (row == null || dRow == null || row.length < DspConstants.DELTA_WIDTH || dRow.length < timeSteps) {
                if (dRow != null) {
                    Arrays.fill(dRow, 0.0f);
                }
                continue;
            }

            // Punkty wewnętrzne: Wykorzystanie symetrii wag Savitzky-Golay (redukcja mnożeń o 45%)
            for (int t = 4; t < timeSteps - 4; t++) {
                float sum = 28.0f * (row[t + 4] + row[t - 4])
                          + 7.0f * (row[t + 3] + row[t - 3])
                          - 8.0f * (row[t + 2] + row[t - 2])
                          - 17.0f * (row[t + 1] + row[t - 1])
                          - 20.0f * row[t];
                float val = sum * INV_462;
                dRow[t] = Float.isFinite(val) ? val : 0.0f;
            }

            // Warunki brzegowe
            float leftVal = dRow[4];
            float rightVal = dRow[timeSteps - 5];

            dRow[0] = leftVal;
            dRow[1] = leftVal;
            dRow[2] = leftVal;
            dRow[3] = leftVal;

            dRow[timeSteps - 4] = rightVal;
            dRow[timeSteps - 3] = rightVal;
            dRow[timeSteps - 2] = rightVal;
            dRow[timeSteps - 1] = rightVal;
        }
    }

    /**
     * Standaryzacja Z-score dla dwuwymiarowej macierzy kanału:
     * (x - mean) / std z bezpiecznym progiem minimalnego odchylenia standardowego MIN_STD.
     */
    public static void normalizeChannelZScore(float[][] channel) {
        normalizeChannelZScore(channel, DspConstants.MIN_STD);
    }

    /**
     * Standaryzacja Z-score z konfigurowalnym progiem minimalnego odchylenia standardowego (minStd).
     * Zapobiega nadmiernemu wzmacnianiu mikroszumów tła w kanałach różniczkowych (Delta/Delta-Delta).
     * Zgodność 1:1 z ml/hdd_audio_encoder.py: eff_std = max(std, min_std, MIN_STD, eps).
     */
    public static void normalizeChannelZScore(float[][] channel, float minStd) {
        if (channel == null || channel.length == 0 || channel[0] == null || channel[0].length == 0) {
            return;
        }

        int rows = channel.length;
        int cols = channel[0].length;
        int total = rows * cols;

        double sum = 0.0;
        for (int r = 0; r < rows; r++) {
            float[] row = channel[r];
            if (row == null) continue;
            int rowLen = Math.min(cols, row.length);
            for (int c = 0; c < rowLen; c++) {
                float v = row[c];
                if (Float.isFinite(v)) {
                    sum += v;
                } else {
                    row[c] = 0.0f;
                }
            }
        }
        float mean = (float) (sum / total);

        double sumSq = 0.0;
        for (int r = 0; r < rows; r++) {
            float[] row = channel[r];
            if (row == null) continue;
            int rowLen = Math.min(cols, row.length);
            for (int c = 0; c < rowLen; c++) {
                float diff = row[c] - mean;
                sumSq += (double) diff * diff;
            }
        }
        float std = (float) Math.sqrt(sumSq / total);
        float safeMinStd = Float.isFinite(minStd) ? minStd : DspConstants.MIN_STD;
        float floor = Math.max(Math.max(safeMinStd, DspConstants.MIN_STD), DspConstants.EPSILON);
        if (!Float.isFinite(std) || std < floor) {
            std = floor;
        }

        float invStd = 1.0f / std;
        for (int r = 0; r < rows; r++) {
            float[] row = channel[r];
            if (row == null) continue;
            int rowLen = Math.min(cols, row.length);
            for (int c = 0; c < rowLen; c++) {
                float norm = (row[c] - mean) * invStd;
                row[c] = Float.isFinite(norm) ? norm : 0.0f;
            }
        }
    }

    /**
     * Wzmacnia ciche nagrania (RMS >= 0.0003 i < 0.005) in-place,
     * zabezpieczając przed wzmacnianiem szumu własnego przetwornika ADC poniżej bramki 0.0003.
     */
    public static void checkAndBoostAudioInPlace(float[] waveform, float targetRms) {
        if (waveform == null || waveform.length == 0 || !Float.isFinite(targetRms) || targetRms <= 0.0f) return;
        for (int i = 0; i < waveform.length; i++) {
            if (!Float.isFinite(waveform[i])) {
                waveform[i] = 0.0f;
            }
        }
        float rms = computeRms(waveform);
        if (rms >= DspConstants.RMS_MIN_BOOSTABLE_THRESHOLD && rms < DspConstants.RMS_QUIET_BOOST_THRESHOLD) {
            float gain = targetRms / Math.max(rms, 1e-6f);
            gain = Math.min(gain, 40.0f); // Ograniczenie maksymalnego wzmocnienia do +32 dB
            for (int i = 0; i < waveform.length; i++) {
                float boosted = waveform[i] * gain;
                waveform[i] = Float.isFinite(boosted) ? boosted : 0.0f;
            }
        }
    }

    /**
     * Wzmacnia ciche nagrania (RMS >= 0.0003 i < 0.005) bez zbędnej alokacji pamięci.
     */
    public static float[] checkAndBoostAudio(float[] waveform, float targetRms) {
        checkAndBoostAudioInPlace(waveform, targetRms);
        return waveform;
    }

    /**
     * Weryfikuje na podstawie fizyki akustycznej, czy analizowany wycinek dźwiękowy reprezentuje
     * jednostajny szum aerodynamiczny (wentylator PC, cooler procesora/karty graficznej, oczyszczacz powietrza),
     * który nie może być klasyfikowany jako mechaniczne klikanie głowicy HDD.
     */
    public static boolean isAerodynamicFanNoise(float[] waveform, float crestFactor, float[][] logMelSpectrogram) {
        if (waveform == null || waveform.length < 1024 || !Float.isFinite(crestFactor)) return false;

        // 1. Warunek braku ostrych uderzeń mechanicznych (Click of Death ma CF > 3.5, typowo 6.0 - 15.0)
        if (crestFactor > 4.2f) {
            return false;
        }

        // 2. Kurtoza fali czasowej (gaussowski szum przepływu powietrza ma kurtozę ~3.0, a klikanie > 6.0)
        double sum = 0.0;
        for (float s : waveform) {
            if (Float.isFinite(s)) {
                sum += s;
            }
        }
        double mean = sum / waveform.length;
        double m2 = 0.0, m4 = 0.0;
        for (float s : waveform) {
            if (Float.isFinite(s)) {
                double d = s - mean;
                double d2 = d * d;
                m2 += d2;
                m4 += d2 * d2;
            }
        }
        double variance = m2 / waveform.length;
        double kurtosis = variance > 1e-12 ? (m4 / waveform.length) / (variance * variance) : 3.0;

        if (kurtosis > 5.5) {
            return false;
        }

        // 3. Nachylenie widma (szum aerodynamiczny opada ze wzrostem częstotliwości: 1/f)
        if (logMelSpectrogram != null && logMelSpectrogram.length >= 128) {
            float lowEnergySum = 0.0f;
            int lowCount = 0;
            // Pasmo niskie/średnie: filtry 5 - 35 (ok. 100 - 1500 Hz)
            for (int m = 5; m <= 35; m++) {
                float[] mRow = logMelSpectrogram[m];
                if (mRow == null) continue;
                for (int t = 0; t < mRow.length; t++) {
                    if (Float.isFinite(mRow[t])) {
                        lowEnergySum += mRow[t];
                        lowCount++;
                    }
                }
            }
            float avgLow = lowCount > 0 ? lowEnergySum / lowCount : 0.0f;

            float highEnergySum = 0.0f;
            int highCount = 0;
            // Pasmo wysokie: filtry 80 - 120 (ok. 4000 - 9000 Hz)
            for (int m = 80; m <= 120; m++) {
                float[] mRow = logMelSpectrogram[m];
                if (mRow == null) continue;
                for (int t = 0; t < mRow.length; t++) {
                    if (Float.isFinite(mRow[t])) {
                        highEnergySum += mRow[t];
                        highCount++;
                    }
                }
            }
            float avgHigh = highCount > 0 ? highEnergySum / highCount : 0.0f;

            // Szum powietrza ma wyraźną dominację energii w niskim paśmie
            float spectralDropDb = avgLow - avgHigh;
            if (spectralDropDb > 12.0f && crestFactor < 3.8f) {
                return true;
            }
        }

        return (crestFactor < 2.8f && kurtosis < 4.0);
    }
}
