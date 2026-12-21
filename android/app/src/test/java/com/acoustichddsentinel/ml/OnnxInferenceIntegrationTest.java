package com.acoustichddsentinel.ml;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import com.acoustichddsentinel.dsp.AudioPreprocessor;
import com.acoustichddsentinel.dsp.DspConstants;
import com.acoustichddsentinel.dsp.DspPhysicalGuard;
import com.acoustichddsentinel.dsp.RpmHarmonicsAnalyzer;

import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.File;
import java.nio.FloatBuffer;
import java.util.Collections;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

/**
 * Test weryfikacyjny inferencji ONNX Runtime bezpośrednio w środowisku testowym Androida (Java 17).
 * Sprawdza bezwarunkowe ładowanie modelu INT8 QDQ (C2 - brak cichego fallbacku),
 * parzystość argmax INT8 vs FP32 oraz integrację potoku DSP -> ONNX INT8 -> DSP Physical Guard.
 */
public class OnnxInferenceIntegrationTest {

    private OrtEnvironment environment;
    private OrtSession sessionInt8;
    private OrtSession sessionFp32;
    private AudioPreprocessor preprocessor;
    private RpmHarmonicsAnalyzer rpmAnalyzer;
    private DspPhysicalGuard physicalGuard;

    @Before
    public void setUp() throws Exception {
        environment = OrtEnvironment.getEnvironment();

        File int8File = new File("src/main/assets/best_hdd_cnn_model_int8.onnx");
        if (!int8File.exists()) {
            int8File = new File("android/app/src/main/assets/best_hdd_cnn_model_int8.onnx");
        }
        assertTrue("Plik modelu INT8 musi istnieć: " + int8File.getAbsolutePath(), int8File.exists());

        File fp32File = new File("src/main/assets/best_hdd_cnn_model.onnx");
        if (!fp32File.exists()) {
            fp32File = new File("android/app/src/main/assets/best_hdd_cnn_model.onnx");
        }
        assertTrue("Plik modelu FP32 musi istnieć: " + fp32File.getAbsolutePath(), fp32File.exists());

        // C2 + H5: SessionOptions w try-with-resources, ładowanie INT8 QDQ BEZ cichego catch/fallbacku!
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            sessionInt8 = environment.createSession(int8File.getAbsolutePath(), options);
            sessionFp32 = environment.createSession(fp32File.getAbsolutePath(), options);
        }

        preprocessor = new AudioPreprocessor();
        rpmAnalyzer = new RpmHarmonicsAnalyzer();
        physicalGuard = new DspPhysicalGuard();
    }

    @After
    public void tearDown() throws Exception {
        if (sessionInt8 != null) sessionInt8.close();
        if (sessionFp32 != null) sessionFp32.close();
    }

    @Test
    public void testOnnxModelsLoadedSuccessfully() {
        assertNotNull("Sesja INT8 QDQ musi być załadowana natywnie w onnxruntime 1.17.1", sessionInt8);
        assertNotNull("Sesja FP32 musi być zawsze aktywna", sessionFp32);

        assertEquals("Liczba wejść modelu INT8 musi wynosić 1", 1, sessionInt8.getNumInputs());
        assertEquals("Liczba wyjść modelu INT8 musi wynosić 1", 1, sessionInt8.getNumOutputs());
        assertEquals("Liczba wejść modelu FP32 musi wynosić 1", 1, sessionFp32.getNumInputs());
        assertEquals("Liczba wyjść modelu FP32 musi wynosić 1", 1, sessionFp32.getNumOutputs());
    }

    @Test
    public void testInt8AndFp32ArgmaxParityAndProbabilities() throws Exception {
        // 1. Sygnał 7200 RPM (zdrowy dysk)
        float[] normalSamples = new float[DspConstants.CHUNK_SAMPLES];
        for (int i = 0; i < normalSamples.length; i++) {
            double t = (double) i / DspConstants.SAMPLE_RATE;
            normalSamples[i] = (float) (
                    0.25 * Math.sin(2.0 * Math.PI * 120.0 * t) +
                    0.15 * Math.sin(2.0 * Math.PI * 240.0 * t) +
                    0.10 * Math.sin(2.0 * Math.PI * 360.0 * t) +
                    0.05 * Math.sin(2.0 * Math.PI * 480.0 * t)
            );
        }

        // 2. Sygnał impulsowy (klikanie / transjenty)
        float[] clickSamples = new float[DspConstants.CHUNK_SAMPLES];
        for (int p = 0; p < 10; p++) {
            int center = 3000 + p * 6000;
            for (int k = -40; k <= 40; k++) {
                int idx = center + k;
                if (idx >= 0 && idx < clickSamples.length) {
                    clickSamples[idx] = (k % 2 == 0 ? 0.9f : -0.9f) * (float) Math.exp(-(k * k) / 120.0);
                }
            }
        }

        float[][] testSignals = new float[][]{normalSamples, clickSamples};
        for (float[] samples : testSignals) {
            float[] flatTensor = new float[DspConstants.TENSOR_FLAT_SIZE];
            preprocessor.processAudioChunkToFlatTensor(samples, flatTensor);
            assertEquals(DspConstants.TENSOR_FLAT_SIZE, flatTensor.length);

            float[] probsInt8 = runInference(sessionInt8, flatTensor);
            float[] probsFp32 = runInference(sessionFp32, flatTensor);

            assertEquals("Model INT8 musi zwrócić 4 prawdopodobieństwa", 4, probsInt8.length);
            assertEquals("Model FP32 musi zwrócić 4 prawdopodobieństwa", 4, probsFp32.length);

            float sumInt8 = 0.0f;
            float sumFp32 = 0.0f;
            for (int i = 0; i < 4; i++) {
                assertTrue("Prawdopodobieństwo INT8 musi być skończone", Float.isFinite(probsInt8[i]));
                assertTrue("Prawdopodobieństwo FP32 musi być skończone", Float.isFinite(probsFp32[i]));
                sumInt8 += probsInt8[i];
                sumFp32 += probsFp32[i];
            }
            assertEquals("Suma prawdopodobieństw Softmax INT8 ~1.0", 1.0f, sumInt8, 0.05f);
            assertEquals("Suma prawdopodobieństw Softmax FP32 ~1.0", 1.0f, sumFp32, 0.05f);

            assertEquals("Argmax INT8 QDQ i FP32 muszą być zgodne", argmax(probsFp32), argmax(probsInt8));
        }
    }

    @Test
    public void testFullPipelineSyntheticNormalDrive() throws Exception {
        assertNotNull("Sesja INT8 QDQ musi być aktywna (brak fallbacku)", sessionInt8);

        // Syntetyczny sygnał zdrowego dysku 7200 RPM (f0 = 120.0 Hz)
        float[] samples = new float[DspConstants.CHUNK_SAMPLES];
        for (int i = 0; i < samples.length; i++) {
            double t = (double) i / DspConstants.SAMPLE_RATE;
            samples[i] = (float) (
                    0.25 * Math.sin(2.0 * Math.PI * 120.0 * t) +
                    0.15 * Math.sin(2.0 * Math.PI * 240.0 * t) +
                    0.10 * Math.sin(2.0 * Math.PI * 360.0 * t) +
                    0.05 * Math.sin(2.0 * Math.PI * 480.0 * t)
            );
        }

        // 1. DSP Preprocessing do tensora [3, 128, 259]
        float[] flatTensor = new float[DspConstants.TENSOR_FLAT_SIZE];
        preprocessor.processAudioChunkToFlatTensor(samples, flatTensor);
        assertEquals(DspConstants.TENSOR_FLAT_SIZE, flatTensor.length);

        // 2. Wnioskowanie ONNX wyłącznie na modelu INT8 QDQ
        float[] rawProbs = runInference(sessionInt8, flatTensor);

        assertEquals("Model musi zwrócić 4 prawdopodobieństwa", 4, rawProbs.length);
        float sum = rawProbs[0] + rawProbs[1] + rawProbs[2] + rawProbs[3];
        assertEquals("Suma prawdopodobieństw Softmax ~1.0", 1.0f, sum, 0.05f);

        // 3. DSP Strażnik i RPM
        RpmHarmonicsAnalyzer.RpmResult rpmRes = rpmAnalyzer.analyzeChunk(samples);
        assertTrue("Musi wykryć rotację 7200 RPM", rpmRes.hasRotation);
        assertEquals(7200, rpmRes.nominalRpm);

        float[][] logMelRaw = preprocessor.extractLogMelForVisualization(samples);
        DspPhysicalGuard.SanitizationResult guardRes = physicalGuard.sanitizeProbabilities(
                rawProbs, samples, logMelRaw, rpmRes
        );

        // Po DSP: z potwierdzoną rotacją 7200 RPM, prawdopodobieństwo 'normal' musi wynosić >= 0.85
        assertTrue("DSP musi potwierdzić stan normalny z rotacją", guardRes.sanitizedProbs[2] >= 0.85f);
        float faultProb = guardRes.sanitizedProbs[0] + guardRes.sanitizedProbs[1] + guardRes.sanitizedProbs[3];
        assertTrue("DSP musi stłumić prawdopodobieństwo awarii poniżej 0.15", faultProb < 0.15f);
    }

    private float[] runInference(OrtSession session, float[] flatTensor) throws Exception {
        FloatBuffer buffer = FloatBuffer.wrap(flatTensor);
        long[] shape = new long[]{1, DspConstants.NUM_CHANNELS, DspConstants.N_MELS, DspConstants.TIME_STEPS};
        try (OnnxTensor inputTensor = OnnxTensor.createTensor(environment, buffer, shape);
             OrtSession.Result result = session.run(Collections.singletonMap("input_audio_tensor", inputTensor))) {
            float[][] out = (float[][]) result.get(0).getValue();
            return out[0];
        }
    }

    private static int argmax(float[] array) {
        int maxIndex = 0;
        for (int i = 1; i < array.length; i++) {
            if (array[i] > array[maxIndex]) {
                maxIndex = i;
            }
        }
        return maxIndex;
    }
}
