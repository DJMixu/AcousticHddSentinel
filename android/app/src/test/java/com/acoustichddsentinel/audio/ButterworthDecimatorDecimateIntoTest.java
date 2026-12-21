package com.acoustichddsentinel.audio;

import org.junit.Test;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/**
 * Testy AudioRecorder.ButterworthDecimator.decimateInto (ścieżka produkcyjna AudioRecorder),
 * dotąd testowane było tylko process().
 *
 * Filtr: FIR o fazie liniowej, 79 tapów (AudioRecorder.AA_FIR_TAPS, remez, fs = 44100 Hz).
 * Zmierzona odpowiedź: |H(1 kHz)| = |H(10 kHz)| = 1.000 (0 dB), |H(16 kHz)| ~ -66 dB.
 * Asercje (ustalone dla poprzedniego Butterwortha) zostają z dużym zapasem:
 * pasmo 1 kHz w [0.95, 1.05], ton 16 kHz < 0.05 (-26 dB).
 * RMS liczony po pominięciu stanu przejściowego (pierwsze 1000 próbek wyjścia).
 */
public class ButterworthDecimatorDecimateIntoTest {

    private static final int FS_IN = 44100;

    private static short[] sine(double freqHz, int n, double amplitude) {
        short[] out = new short[n];
        for (int i = 0; i < n; i++) {
            out[i] = (short) Math.round(amplitude * 32767.0 * Math.sin(2.0 * Math.PI * freqHz * i / FS_IN));
        }
        return out;
    }

    private static double rms(float[] x, int from, int to) {
        double acc = 0.0;
        for (int i = from; i < to; i++) {
            acc += (double) x[i] * x[i];
        }
        return Math.sqrt(acc / (to - from));
    }

    private static double rmsShorts(short[] x) {
        double acc = 0.0;
        for (short s : x) {
            double v = s / 32768.0;
            acc += v * v;
        }
        return Math.sqrt(acc / x.length);
    }

    @Test
    public void evenLengthProducesHalfLengthOutputAndReturnsEndIndex() {
        short[] in = sine(1000.0, 4410, 0.5);
        float[] out = new float[4000];
        int end = new AudioRecorder.ButterworthDecimator().decimateInto(in, in.length, 1.0f, out, 0, out.length);
        assertEquals(2205, end);
    }

    @Test
    public void oddLengthProducesCeilHalfBecauseFirstSampleIsKept() {
        short[] in = sine(1000.0, 101, 0.5);
        float[] out = new float[200];
        int end = new AudioRecorder.ButterworthDecimator().decimateInto(in, in.length, 1.0f, out, 0, out.length);
        assertEquals(51, end);
    }

    @Test
    public void outOffsetIsRespectedAndReturnedIndexIsAbsolute() {
        short[] in = sine(1000.0, 200, 0.5);
        float[] out = new float[300];
        out[0] = 123.0f;
        out[9] = 456.0f;
        int end = new AudioRecorder.ButterworthDecimator().decimateInto(in, in.length, 1.0f, out, 10, out.length);
        assertEquals(110, end);
        assertEquals(123.0f, out[0], 0.0f);
        assertEquals(456.0f, out[9], 0.0f);

        float[] ref = new float[100];
        new AudioRecorder.ButterworthDecimator().decimateInto(in, in.length, 1.0f, ref, 0, ref.length);
        for (int i = 0; i < 100; i++) {
            assertEquals(ref[i], out[10 + i], 0.0f);
        }
    }

    @Test
    public void maxCapacityClampsOutputWithoutOverflow() {
        short[] in = sine(1000.0, 1000, 0.5);
        float[] out = new float[60];
        int end = new AudioRecorder.ButterworthDecimator().decimateInto(in, in.length, 1.0f, out, 0, 50);
        assertEquals(50, end);
        assertEquals(0.0f, out[50], 0.0f);
    }

    @Test
    public void nullOrEmptyInputReturnsOffsetUnchanged() {
        AudioRecorder.ButterworthDecimator d = new AudioRecorder.ButterworthDecimator();
        float[] out = new float[10];
        assertEquals(7, d.decimateInto(null, 100, 1.0f, out, 7, out.length));
        assertEquals(7, d.decimateInto(new short[10], 0, 1.0f, out, 7, out.length));
    }

    @Test
    public void unityGainMatchesProcessShortsBitExactly() {
        short[] in = sine(3000.0, 8820, 0.6);
        float[] viaProcess = new AudioRecorder.ButterworthDecimator().process(in, 0, in.length);
        float[] viaInto = new float[viaProcess.length];
        int end = new AudioRecorder.ButterworthDecimator().decimateInto(in, in.length, 1.0f, viaInto, 0, viaInto.length);
        assertEquals(viaProcess.length, end);
        assertArrayEquals(viaProcess, viaInto, 0.0f);
    }

    @Test
    public void filterStateCarriesAcrossOddSizedChunks() {
        short[] in = sine(2000.0, 9000, 0.5);
        float[] oneShot = new float[4500];
        new AudioRecorder.ButterworthDecimator().decimateInto(in, in.length, 1.0f, oneShot, 0, oneShot.length);

        AudioRecorder.ButterworthDecimator d = new AudioRecorder.ButterworthDecimator();
        float[] chunked = new float[4500];
        int idx = 0;
        int pos = 0;
        int[] sizes = {333, 1001, 7, 2659};
        int s = 0;
        while (pos < in.length) {
            int len = Math.min(sizes[s++ % sizes.length], in.length - pos);
            short[] chunk = new short[len];
            System.arraycopy(in, pos, chunk, 0, len);
            idx = d.decimateInto(chunk, len, 1.0f, chunked, idx, chunked.length);
            pos += len;
        }
        assertEquals(4500, idx);
        assertArrayEquals(oneShot, chunked, 0.0f);
    }

    @Test
    public void preGainScalesOutputLinearly() {
        short[] in = sine(1000.0, 4410, 0.1);
        float[] g1 = new float[2205];
        float[] g4 = new float[2205];
        new AudioRecorder.ButterworthDecimator().decimateInto(in, in.length, 1.0f, g1, 0, g1.length);
        new AudioRecorder.ButterworthDecimator().decimateInto(in, in.length, 4.0f, g4, 0, g4.length);
        for (int i = 0; i < g1.length; i++) {
            assertEquals(4.0f * g1[i], g4[i], 1e-5f);
        }
    }

    @Test
    public void passbandToneAt1kHzKeepsAmplitude() {
        short[] in = sine(1000.0, FS_IN, 0.5);
        float[] out = new float[FS_IN / 2];
        int end = new AudioRecorder.ButterworthDecimator().decimateInto(in, in.length, 1.0f, out, 0, out.length);
        double ratio = rms(out, 1000, end) / rmsShorts(in);
        assertTrue("1 kHz gain ratio " + ratio, ratio > 0.95 && ratio < 1.05);
    }

    @Test
    public void toneAt16kHzAboveNewNyquistIsAttenuated() {
        short[] in = sine(16000.0, FS_IN, 0.5);
        float[] out = new float[FS_IN / 2];
        int end = new AudioRecorder.ButterworthDecimator().decimateInto(in, in.length, 1.0f, out, 0, out.length);
        double ratio = rms(out, 1000, end) / rmsShorts(in);
        assertTrue("16 kHz (aliasing to 6.05 kHz) gain ratio " + ratio, ratio < 0.05);
    }
}
