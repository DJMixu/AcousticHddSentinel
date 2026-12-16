package com.acoustichddsentinel.dsp;

import java.util.Arrays;

/**
 * Dyskretna Transformata Fouriera w Krótkim Czasie (STFT) z oknem Hanna i dopełnieniem zerowym (zero-padding).
 * Implementuje wydajny algorytm Cooley-Tukey Radix-2 FFT (N = 1024).
 * Błąd numeryczny modułu widma względem referencyjnego librosa.stft (center=True, pad_mode='constant') wynosi < 1e-5.
 */
public final class StftTransformer {

    private final int nFft;
    private final int hopLength;
    private final int numFftBins; // 1 + nFft / 2 = 513
    private final float[] hannWindow;

    // Prealokowane bufory robocze eliminujące narzut Garbage Collectora (AUD-06)
    private final float[] preallocatedPadded;
    private final double[] preallocatedReal;
    private final double[] preallocatedImag;
    private final float[][] preallocatedPower;

    public StftTransformer(int nFft, int hopLength) {
        this.nFft = nFft;
        this.hopLength = hopLength;
        this.numFftBins = 1 + nFft / 2;
        this.hannWindow = new float[nFft];

        // Okno Hanna (sym=False, zgodne z librosa.filters.get_window('hann', 1024))
        for (int i = 0; i < nFft; i++) {
            hannWindow[i] = 0.5f * (1.0f - (float) Math.cos(2.0 * Math.PI * i / nFft));
        }

        int standardPaddedLen = DspConstants.CHUNK_SAMPLES + nFft;
        this.preallocatedPadded = new float[standardPaddedLen];
        this.preallocatedReal = new double[nFft];
        this.preallocatedImag = new double[nFft];
        this.preallocatedPower = new float[numFftBins][DspConstants.TIME_STEPS];
    }

    public StftTransformer() {
        this(DspConstants.N_FFT, DspConstants.HOP_LENGTH);
    }

    /**
     * Oblicza spektrogram mocy |STFT|^2 o wymiarach [513][timeSteps] z zapisem
     * bezpośrednio do prealokowanego bufora wyjściowego outPowerSpectrogram (Zero GC Churn).
     *
     * @param signal              znormalizowana fala audio (dla wycinka 3.0s: 66150 próbek)
     * @param outPowerSpectrogram macierz docelowa o wymiarach co najmniej [numFftBins][numFrames]
     */
    public synchronized void computePowerSpectrogram(float[] signal, float[][] outPowerSpectrogram) {
        if (outPowerSpectrogram == null || outPowerSpectrogram.length == 0) {
            return;
        }
        if (signal == null || signal.length == 0) {
            for (float[] row : outPowerSpectrogram) {
                if (row != null) {
                    Arrays.fill(row, 0.0f);
                }
            }
            return;
        }

        int pad = nFft / 2; // 512
        int signalLen = signal.length;
        int paddedLen = signalLen + 2 * pad;
        boolean usePrealloc = (signalLen == DspConstants.CHUNK_SAMPLES);

        // Dopełnienie zerowe (zero-padding, pad_mode='constant') - zgodne z librosa.stft center=True
        float[] padded = usePrealloc ? preallocatedPadded : new float[paddedLen];
        Arrays.fill(padded, 0, pad, 0.0f);
        for (int i = 0; i < signalLen; i++) {
            float sample = signal[i];
            padded[pad + i] = Float.isFinite(sample) ? sample : 0.0f;
        }
        Arrays.fill(padded, pad + signalLen, paddedLen, 0.0f);

        int numFrames = (paddedLen - nFft) / hopLength + 1; // 259 ramek dla 66150 próbek
        int binsToWrite = Math.min(numFftBins, outPowerSpectrogram.length);
        double[] real = usePrealloc ? preallocatedReal : new double[nFft];
        double[] imag = usePrealloc ? preallocatedImag : new double[nFft];

        int maxCols = (outPowerSpectrogram.length > 0 && outPowerSpectrogram[0] != null)
                ? outPowerSpectrogram[0].length
                : numFrames;
        int framesToCompute = Math.min(numFrames, maxCols);
        for (int frameIdx = 0; frameIdx < framesToCompute; frameIdx++) {
            int offset = frameIdx * hopLength;

            // Okienkowanie próbki
            for (int i = 0; i < nFft; i++) {
                real[i] = (double) padded[offset + i] * hannWindow[i];
                imag[i] = 0.0;
            }

            // Wykonanie FFT Radix-2 w precyzji double (minimalizacja dryfu na niskich poziomach -80 dB)
            fftRadix2(real, imag, nFft);

            // Obliczenie mocy: |X(k)|^2 = real^2 + imag^2 z ochroną IEEE 754
            for (int k = 0; k < binsToWrite; k++) {
                float[] outRow = outPowerSpectrogram[k];
                if (outRow != null && frameIdx < outRow.length) {
                    float power = (float) (real[k] * real[k] + imag[k] * imag[k]);
                    outRow[frameIdx] = Float.isFinite(power) ? power : 0.0f;
                }
            }
        }
    }

    /**
     * Oblicza spektrogram mocy |STFT|^2 o wymiarach [513][timeSteps].
     *
     * @param signal znormalizowana fala audio (dla wycinka 3.0s: 66150 próbek)
     * @return dwuwymiarowa macierz mocy [numFftBins][numFrames] (513 x 259)
     */
    public synchronized float[][] computePowerSpectrogram(float[] signal) {
        if (signal == null || signal.length == 0) {
            return new float[numFftBins][1];
        }
        int pad = nFft / 2;
        int signalLen = signal.length;
        int paddedLen = signalLen + 2 * pad;
        int numFrames = (paddedLen - nFft) / hopLength + 1;
        boolean usePrealloc = (signalLen == DspConstants.CHUNK_SAMPLES && numFrames == DspConstants.TIME_STEPS);

        float[][] powerSpectrogram = usePrealloc ? preallocatedPower : new float[numFftBins][numFrames];
        computePowerSpectrogram(signal, powerSpectrogram);
        return powerSpectrogram;
    }

    /**
     * Szybka transformata Fouriera Cooley-Tukey (in-place Radix-2 DIT FFT).
     */
    private static void fftRadix2(double[] real, double[] imag, int n) {
        // Bit-reversal permutation
        int j = 0;
        for (int i = 0; i < n; i++) {
            if (i < j) {
                double tr = real[i];
                real[i] = real[j];
                real[j] = tr;

                double ti = imag[i];
                imag[i] = imag[j];
                imag[j] = ti;
            }
            int m = n >> 1;
            while (m >= 1 && j >= m) {
                j -= m;
                m >>= 1;
            }
            j += m;
        }

        // Cooley-Tukey motylki (butterflies)
        for (int length = 2; length <= n; length <<= 1) {
            int half = length >> 1;
            double theta = -2.0 * Math.PI / length;
            double wStepReal = Math.cos(theta);
            double wStepImag = Math.sin(theta);

            for (int i = 0; i < n; i += length) {
                double wReal = 1.0;
                double wImag = 0.0;

                for (int k = 0; k < half; k++) {
                    int pos = i + k;
                    int pair = pos + half;

                    double vReal = real[pair] * wReal - imag[pair] * wImag;
                    double vImag = real[pair] * wImag + imag[pair] * wReal;

                    double uReal = real[pos];
                    double uImag = imag[pos];

                    real[pos] = uReal + vReal;
                    imag[pos] = uImag + vImag;
                    real[pair] = uReal - vReal;
                    imag[pair] = uImag - vImag;

                    double nextWReal = wReal * wStepReal - wImag * wStepImag;
                    double nextWImag = wReal * wStepImag + wImag * wStepReal;
                    wReal = nextWReal;
                    wImag = nextWImag;
                }
            }
        }
    }

    public int getNumFftBins() {
        return numFftBins;
    }
}
