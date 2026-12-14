package com.acoustichddsentinel.ml;

import android.content.Context;
import android.util.Log;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import com.acoustichddsentinel.dsp.DspConstants;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

/**
 * Implementacja strategii detekcji dla alternatywnego 4-klasowego modelu CNN (SMPC / OOD Prototype).
 * Wymaga obecności dedykowanego pliku modelu SMPC w katalogu assets (brak cichego fallbacku na model klasyczny).
 * Zgodność z ADR-002, 100% Czysta Java 17.
 */
public class AlternativeCnnDetector implements DiskFailureDetector {

    private static final String TAG = "AlternativeCnnDetector";
    private static final String MODEL_ASSET_SMPC_INT8 = "best_smpc_model_int8.onnx";
    private static final String MODEL_ASSET_SMPC_FP32 = "best_smpc_model.onnx";
    private static final String INPUT_NODE_NAME = "input_audio_tensor";

    public static final String[] FOUR_CLASSES = {
        "beeping",
        "clicking",
        "normal",
        "scratching"
    };

    private final Context context;
    private OrtEnvironment environment;
    private OrtSession session;
    private volatile boolean isLoaded;

    public AlternativeCnnDetector(Context context) {
        this.context = context != null ? context.getApplicationContext() : null;
    }

    @Override
    public String getModelName() {
        return ModelType.ALTERNATIVE.getTitle();
    }

    @Override
    public String getModelDescription() {
        return ModelType.ALTERNATIVE.getDescription();
    }

    @Override
    public ModelType getModelType() {
        return ModelType.ALTERNATIVE;
    }

    @Override
    public synchronized boolean isLoaded() {
        return isLoaded && session != null;
    }

    /**
     * Weryfikuje obecność dedykowanego pliku modelu SMPC w assets bez cichego fallbacku na model klasyczny.
     */
    public boolean isAvailable() {
        if (context == null || context.getAssets() == null) {
            return false;
        }
        String[] candidateAssets = new String[]{MODEL_ASSET_SMPC_INT8, MODEL_ASSET_SMPC_FP32};
        for (String assetPath : candidateAssets) {
            try (InputStream is = context.getAssets().open(assetPath)) {
                if (is != null) {
                    return true;
                }
            } catch (IOException | RuntimeException ignored) {
                // Brak danego wariantu pliku SMPC w assets
            }
        }
        return false;
    }

    @Override
    public synchronized void load() throws IOException, OrtException {
        if (isLoaded && session != null) {
            return;
        }

        if (context == null) {
            throw new IllegalStateException("Kontekst aplikacji jest null - nie można załadować modelu SMPC z assets.");
        }
        if (context.getAssets() == null) {
            throw new IOException(
                "Model SMPC (" + MODEL_ASSET_SMPC_INT8 + " / " + MODEL_ASSET_SMPC_FP32
                    + ") jest niedostępny w assets (AssetManager == null) — strategia ALTERNATIVE jest wyłączona."
            );
        }

        if (this.environment == null) {
            this.environment = OrtEnvironment.getEnvironment();
        }

        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(Math.max(1, Runtime.getRuntime().availableProcessors() / 2));

            String[] candidateAssets = new String[]{
                MODEL_ASSET_SMPC_INT8,
                MODEL_ASSET_SMPC_FP32
            };

            OrtSession loadedSession = null;
            Exception lastError = null;

            for (String assetPath : candidateAssets) {
                try {
                    byte[] bytes = readAssetToByteArray(context, assetPath);
                    if (bytes.length > 0) {
                        loadedSession = environment.createSession(bytes, options);
                        Log.i(TAG, "Pomyślnie załadowano alternatywny model SMPC ONNX: " + assetPath + " (" + bytes.length + " bajtów)");
                        break;
                    }
                } catch (IOException | OrtException e) {
                    lastError = e;
                    Log.w(TAG, "Nie udało się załadować modelu SMPC z assets: " + assetPath + " (" + e.getMessage() + ")");
                }
            }

            if (loadedSession == null) {
                throw new IOException(
                    "Model SMPC (" + MODEL_ASSET_SMPC_INT8 + " / " + MODEL_ASSET_SMPC_FP32
                        + ") jest niedostępny w katalogu assets — strategia ALTERNATIVE jest wyłączona (brak cichego fallbacku na model klasyczny).",
                    lastError
                );
            }

            this.session = loadedSession;
            this.isLoaded = true;
        }
    }

    @Override
    public synchronized ClassificationResult classifyChunk(float[] flatTensor) throws Exception {
        if (flatTensor == null || flatTensor.length != DspConstants.TENSOR_FLAT_SIZE) {
            throw new IllegalArgumentException(
                "flatTensor nie może być null i musi mieć dokładnie " + DspConstants.TENSOR_FLAT_SIZE + " elementów."
            );
        }

        if (!isLoaded()) {
            load();
        }

        long startTime = System.nanoTime();

        FloatBuffer buffer = FloatBuffer.wrap(flatTensor);
        long[] shape = new long[]{1, DspConstants.NUM_CHANNELS, DspConstants.N_MELS, DspConstants.TIME_STEPS};

        try (OnnxTensor inputTensor = OnnxTensor.createTensor(environment, buffer, shape);
             OrtSession.Result result = session.run(Collections.singletonMap(INPUT_NODE_NAME, inputTensor))) {

            long inferenceTimeMs = (System.nanoTime() - startTime) / 1_000_000L;

            float[][] outputProbabilities = (float[][]) result.get(0).getValue();
            if (outputProbabilities == null || outputProbabilities.length == 0 || outputProbabilities[0] == null) {
                throw new IllegalStateException("Model SMPC zwrócił pusty wynik inferencji.");
            }
            float[] probs = outputProbabilities[0];
            if (probs.length != FOUR_CLASSES.length) {
                throw new IllegalStateException(
                    "Nieobsługiwana liczba klas wyjściowych modelu SMPC: " + probs.length
                        + " (wymagane dokładnie " + FOUR_CLASSES.length + " klasy: beeping, clicking, normal, scratching)."
                );
            }

            Map<String, Float> probMap = new HashMap<>(FOUR_CLASSES.length);
            int bestIdx = 0;
            float maxProb = -1.0f;

            for (int i = 0; i < FOUR_CLASSES.length; i++) {
                float p = Float.isFinite(probs[i]) ? probs[i] : 0.0f;
                probMap.put(FOUR_CLASSES[i], p);
                if (p > maxProb) {
                    maxProb = p;
                    bestIdx = i;
                }
            }

            String dominantClass = FOUR_CLASSES[bestIdx];
            boolean isAnomaly = !"normal".equalsIgnoreCase(dominantClass);

            return new ClassificationResult(
                dominantClass,
                maxProb,
                probMap,
                isAnomaly,
                inferenceTimeMs
            );
        }
    }

    private static byte[] readAssetToByteArray(Context context, String assetPath) throws IOException {
        try (InputStream is = context.getAssets().open(assetPath);
             ByteArrayOutputStream baos = new ByteArrayOutputStream()) {
            byte[] buf = new byte[8192];
            int read;
            while ((read = is.read(buf)) != -1) {
                baos.write(buf, 0, read);
            }
            return baos.toByteArray();
        }
    }

    @Override
    public synchronized void close() {
        if (!isLoaded && session == null) {
            return;
        }
        isLoaded = false;
        try {
            if (session != null) {
                session.close();
                session = null;
                Log.i(TAG, "Pomyślnie zamknięto sesję ONNX dla: " + getModelName());
            }
        } catch (OrtException e) {
            Log.e(TAG, "Błąd podczas zamykania sesji ONNX w AlternativeCnnDetector", e);
        }
    }
}
