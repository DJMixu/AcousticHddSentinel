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
 * Przestarzały klasyfikator wnioskowania akustycznego zastąpiony przez {@link ModelStrategyManager}
 * oraz {@link LegacyCnnDetector}. Pozostawiony wyłącznie dla zgodności importów do czasu pełnej konsolidacji UI.
 *
 * @deprecated Używaj {@link ModelStrategyManager} i {@link LegacyCnnDetector}.
 */
@Deprecated
public class AcousticClassifier implements AutoCloseable {

    private static final String TAG = "AcousticClassifier";
    private static final String MODEL_ASSET_FP32 = "best_hdd_cnn_model.onnx";
    private static final String MODEL_ASSET_INT8 = "best_hdd_cnn_model_int8.onnx";
    private static final String INPUT_NODE_NAME = "input_audio_tensor";

    public static final String[] CLASS_NAMES = {
        "beeping",
        "clicking",
        "normal",
        "scratching"
    };

    private final OrtEnvironment environment;
    private OrtSession session;
    private volatile boolean isClosed;

    public AcousticClassifier(Context context) throws IOException, OrtException {
        if (context == null) {
            throw new IllegalArgumentException("Kontekst aplikacji nie może być null.");
        }
        this.environment = OrtEnvironment.getEnvironment();

        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            options.setIntraOpNumThreads(Math.max(1, Runtime.getRuntime().availableProcessors() / 2));

            byte[] modelBytes;
            String loadedName;
            OrtSession loadedSession;

            try {
                modelBytes = readAssetToByteArray(context, MODEL_ASSET_INT8);
                loadedSession = environment.createSession(modelBytes, options);
                loadedName = MODEL_ASSET_INT8;
                Log.i(TAG, "Pomyślnie załadowano model ONNX INT8: " + loadedName + " (" + modelBytes.length + " bajtów)");
            } catch (Exception e) {
                Log.w(TAG, "Nie udało się uruchomić sesji dla modelu INT8 (" + e.getMessage() + "), automatyczny fallback na model bazowy FP32...");
                modelBytes = readAssetToByteArray(context, MODEL_ASSET_FP32);
                loadedSession = environment.createSession(modelBytes, options);
                loadedName = MODEL_ASSET_FP32;
                Log.i(TAG, "Pomyślnie załadowano model bazowy ONNX FP32: " + loadedName + " (" + modelBytes.length + " bajtów)");
            }

            this.session = loadedSession;
        }
    }

    /**
     * Wykonuje inferencję dla pojedynczego 3-kanałowego tensora [1, 3, 128, 259].
     *
     * @param flatTensor spłaszczony bufor float[] o długości 99456
     * @return wynik klasyfikacji z rozkładem prawdopodobieństw Softmax
     */
    public synchronized ClassificationResult classifyChunk(float[] flatTensor) throws OrtException {
        if (isClosed || session == null) {
            throw new IllegalStateException("AcousticClassifier został zamknięty.");
        }
        if (flatTensor == null || flatTensor.length != DspConstants.TENSOR_FLAT_SIZE) {
            throw new IllegalArgumentException(
                "flatTensor nie może być null i musi mieć dokładnie " + DspConstants.TENSOR_FLAT_SIZE + " elementów."
            );
        }

        long startTime = System.nanoTime();

        FloatBuffer buffer = FloatBuffer.wrap(flatTensor);
        long[] shape = new long[]{1, DspConstants.NUM_CHANNELS, DspConstants.N_MELS, DspConstants.TIME_STEPS};

        try (OnnxTensor inputTensor = OnnxTensor.createTensor(environment, buffer, shape);
             OrtSession.Result result = session.run(Collections.singletonMap(INPUT_NODE_NAME, inputTensor))) {

            long inferenceTimeMs = (System.nanoTime() - startTime) / 1_000_000L;

            float[][] outputProbabilities = (float[][]) result.get(0).getValue();
            float[] probs = outputProbabilities[0];

            int bestIdx = 0;
            float maxProb = -1.0f;
            Map<String, Float> probMap = new HashMap<>(CLASS_NAMES.length);

            for (int i = 0; i < CLASS_NAMES.length; i++) {
                float p = Float.isFinite(probs[i]) ? probs[i] : 0.0f;
                probMap.put(CLASS_NAMES[i], p);
                if (p > maxProb) {
                    maxProb = p;
                    bestIdx = i;
                }
            }

            String dominantClass = CLASS_NAMES[bestIdx];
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
        if (isClosed) {
            return;
        }
        isClosed = true;
        try {
            if (session != null) {
                session.close();
                session = null;
            }
        } catch (OrtException e) {
            Log.e(TAG, "Błąd podczas zamykania sesji ONNX", e);
        }
    }
}
