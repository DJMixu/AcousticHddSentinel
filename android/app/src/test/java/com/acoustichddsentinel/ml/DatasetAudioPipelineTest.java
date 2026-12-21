package com.acoustichddsentinel.ml;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import com.acoustichddsentinel.audio.AudioChunk;
import com.acoustichddsentinel.audio.AudioRecorder;
import com.acoustichddsentinel.dsp.AudioPreprocessor;
import com.acoustichddsentinel.dsp.DspConstants;
import com.acoustichddsentinel.dsp.DspPhysicalGuard;
import com.acoustichddsentinel.dsp.RpmHarmonicsAnalyzer;

import org.junit.After;
import org.junit.Assume;
import org.junit.Before;
import org.junit.Test;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

/**
 * Potok okna aplikacji (MainViewModel.onWindowReady) na nagraniach ze splitu {@code test}.
 *
 * <p>Odwzorowanie ścieżki aplikacji (MainViewModel.java, onWindowReady):
 * <ol>
 *   <li>AudioRecorder.prepareAudioChunk (DC, rawRms przed boostem, auto-gain; sourcePreGain = 1.0 dla pliku),</li>
 *   <li>RpmHarmonicsAnalyzer.analyzeChunk(chunk.getSamples()),</li>
 *   <li>AudioPreprocessor.processAudioChunkToFlatTensor(samples, flatTensor): tensor z-score [3, 128, 259],</li>
 *   <li>model ONNX INT8 z assetów (jak LegacyCnnDetector; FP32 jest tylko fallbackiem aplikacji),</li>
 *   <li>DspPhysicalGuard.sanitizeProbabilities(rawProbs, samples, flatTensor, rpmRes, rawRms, rawSamples):
 *       ten sam spłaszczony tensor z-score, który dostaje model,</li>
 *   <li>P(fault) = P(beeping) + P(clicking) + P(scratching) &gt;= 0.70.</li>
 * </ol>
 *
 * <p>To jest raport plus asercje strukturalne, nie test skuteczności. Brak progów trafności: split
 * {@code test} jest mały (kilkadziesiąt nagrań, kilka dysków na klasę) i był używany do strojenia,
 * więc liczby per klasa są tylko drukowane. Asercje sprawdzają rzeczy wynikające wprost z kodu
 * i niezmienników: brak przecieku między splitami, poprawność rozkładów prawdopodobieństwa,
 * spójność P(fault) z 1 - P(normal), zachowanie bramki ciszy. Gdy brak danych lub modelu
 * (np. CI bez datasetu), testy są pomijane przez {@link Assume}.
 */
public class DatasetAudioPipelineTest {

    private static final float FAULT_THRESHOLD = 0.70f;          // MainViewModel: faultProbability >= 0.70f
    private static final int MAX_WINDOWS_PER_FILE = 4;            // ograniczenie czasu testu
    private static final String MODEL_ASSET_INT8 = "best_hdd_cnn_model_int8.onnx";
    private static final String INPUT_NODE_NAME = "input_audio_tensor";
    private static final String[] CLASS_NAMES = LegacyCnnDetector.CLASS_NAMES;

    private OrtEnvironment environment;
    private OrtSession session;
    private AudioPreprocessor preprocessor;
    private RpmHarmonicsAnalyzer rpmAnalyzer;
    private DspPhysicalGuard physicalGuard;
    private File repoRoot;
    private File appModuleDir;

    @Before
    public void setUp() throws Exception {
        environment = OrtEnvironment.getEnvironment();
        repoRoot = findRepoRoot();
        appModuleDir = repoRoot != null ? new File(repoRoot, "android/app") : new File(System.getProperty("user.dir"));

        preprocessor = new AudioPreprocessor();
        rpmAnalyzer = new RpmHarmonicsAnalyzer();
        physicalGuard = new DspPhysicalGuard();
    }

    @After
    public void tearDown() throws Exception {
        if (session != null) {
            session.close();
            session = null;
        }
    }

    // ------------------------------------------------------------------------------------------
    // Lokalizacja plików
    // ------------------------------------------------------------------------------------------

    private static File findRepoRoot() {
        File dir = new File(System.getProperty("user.dir")).getAbsoluteFile();
        for (int i = 0; i < 4 && dir != null; i++) {
            if (new File(dir, "dataset_encoded/split_manifest.json").isFile()
                    || new File(dir, "android/app/src/main/assets").isDirectory()) {
                return dir;
            }
            dir = dir.getParentFile();
        }
        return null;
    }

    private File findInt8Model() {
        File[] candidates = new File[]{
                new File(appModuleDir, "src/main/assets/" + MODEL_ASSET_INT8),
                new File(System.getProperty("user.dir"), "src/main/assets/" + MODEL_ASSET_INT8),
        };
        for (File f : candidates) {
            if (f.isFile()) {
                return f;
            }
        }
        return null;
    }

    private void openInt8Session() throws Exception {
        File modelFile = findInt8Model();
        Assume.assumeTrue("Brak modelu INT8 w assetach aplikacji", modelFile != null);
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            session = environment.createSession(modelFile.getAbsolutePath(), options);
        }
    }

    // ------------------------------------------------------------------------------------------
    // Manifest splitu (dataset_encoded/split_manifest.json)
    // ------------------------------------------------------------------------------------------

    private static final class ManifestEntry {
        final String file;
        final String cls;
        final String split;
        final String groupKey;

        ManifestEntry(String file, String cls, String split, String groupKey) {
            this.file = file;
            this.cls = cls;
            this.split = split;
            this.groupKey = groupKey;
        }
    }

    private static String jsonStringField(String object, String key) {
        Matcher m = Pattern.compile("\"" + Pattern.quote(key) + "\"\\s*:\\s*\"((?:[^\"\\\\]|\\\\.)*)\"").matcher(object);
        if (!m.find()) {
            return null;
        }
        return m.group(1).replace("\\/", "/").replace("\\\"", "\"").replace("\\\\", "\\");
    }

    private List<ManifestEntry> loadManifest() throws Exception {
        Assume.assumeTrue("Nie znaleziono katalogu repozytorium", repoRoot != null);
        File manifest = new File(repoRoot, "dataset_encoded/split_manifest.json");
        Assume.assumeTrue("Brak dataset_encoded/split_manifest.json", manifest.isFile());

        String json = new String(Files.readAllBytes(manifest.toPath()), StandardCharsets.UTF_8);
        int filesIdx = json.indexOf("\"files\"");
        assertTrue("Manifest nie zawiera listy \"files\"", filesIdx >= 0);

        // Wpisy listy "files" to płaskie obiekty bez zagnieżdżeń: {"file": ..., "class": ..., "split": ..., ...}
        List<ManifestEntry> entries = new ArrayList<>();
        Matcher objects = Pattern.compile("\\{[^{}]*\\}").matcher(json);
        objects.region(filesIdx, json.length());
        while (objects.find()) {
            String obj = objects.group();
            String file = jsonStringField(obj, "file");
            String cls = jsonStringField(obj, "class");
            String split = jsonStringField(obj, "split");
            String group = jsonStringField(obj, "group_key");
            if (file != null && cls != null && split != null) {
                entries.add(new ManifestEntry(file, cls, split, group));
            }
        }
        assertFalse("Manifest nie zawiera żadnych wpisów", entries.isEmpty());
        assertTrue("Manifest zawiera kody \\u, których parser testu nie obsługuje",
                entries.stream().noneMatch(e -> e.file.contains("\\u")));
        return entries;
    }

    // ------------------------------------------------------------------------------------------
    // Wczytywanie WAV (PCM16 mono 22 050 Hz, jak pliki w dataset_categorized)
    // ------------------------------------------------------------------------------------------

    /** Zwraca próbki float [-1, 1) albo null, gdy format nie jest PCM16 mono 22 050 Hz. */
    private static float[] readPcm16Mono22050(File wav) throws Exception {
        byte[] b = Files.readAllBytes(wav.toPath());
        if (b.length < 12 || b[0] != 'R' || b[1] != 'I' || b[2] != 'F' || b[3] != 'F'
                || b[8] != 'W' || b[9] != 'A' || b[10] != 'V' || b[11] != 'E') {
            return null;
        }
        ByteBuffer bb = ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN);
        int pos = 12;
        int format = -1;
        int channels = -1;
        int sampleRate = -1;
        int bits = -1;
        while (pos + 8 <= b.length) {
            String id = new String(b, pos, 4, StandardCharsets.US_ASCII);
            int size = bb.getInt(pos + 4);
            int body = pos + 8;
            if (size < 0 || body + (long) size > b.length) {
                size = b.length - body; // ucięty plik: czytamy, co jest
            }
            if (id.equals("fmt ") && size >= 16) {
                format = bb.getShort(body) & 0xFFFF;
                channels = bb.getShort(body + 2) & 0xFFFF;
                sampleRate = bb.getInt(body + 4);
                bits = bb.getShort(body + 14) & 0xFFFF;
            } else if (id.equals("data")) {
                if (format != 1 || channels != 1 || sampleRate != DspConstants.SAMPLE_RATE || bits != 16) {
                    return null;
                }
                int n = size / 2;
                float[] out = new float[n];
                for (int i = 0; i < n; i++) {
                    out[i] = bb.getShort(body + 2 * i) / 32768.0f;
                }
                return out;
            }
            pos = body + size + (size & 1);
        }
        return null;
    }

    // ------------------------------------------------------------------------------------------
    // Okno jak w MainViewModel.onWindowReady
    // ------------------------------------------------------------------------------------------

    private static final class WindowResult {
        final float[] rawProbs;
        final DspPhysicalGuard.SanitizationResult guard;
        final float faultProbability;
        final boolean isFaultWindow;

        WindowResult(float[] rawProbs, DspPhysicalGuard.SanitizationResult guard, float faultProbability,
                     boolean isFaultWindow) {
            this.rawProbs = rawProbs;
            this.guard = guard;
            this.faultProbability = faultProbability;
            this.isFaultWindow = isFaultWindow;
        }
    }

    private float[] runInt8(float[] flatTensor) throws Exception {
        long[] shape = new long[]{1, DspConstants.NUM_CHANNELS, DspConstants.N_MELS, DspConstants.TIME_STEPS};
        try (OnnxTensor input = OnnxTensor.createTensor(environment, FloatBuffer.wrap(flatTensor), shape);
             OrtSession.Result result = session.run(Collections.singletonMap(INPUT_NODE_NAME, input))) {
            float[][] out = (float[][]) result.get(0).getValue();
            assertEquals("Wyjście modelu musi mieć kształt [1, 4]", CLASS_NAMES.length, out[0].length);
            float[] probs = new float[CLASS_NAMES.length];
            for (int i = 0; i < probs.length; i++) {
                // LegacyCnnDetector: wartości nieskończone/NaN zamieniane na 0
                probs[i] = Float.isFinite(out[0][i]) ? out[0][i] : 0.0f;
            }
            return probs;
        }
    }

    private WindowResult evaluateAppWindow(int windowIndex, float[] rawWindow) throws Exception {
        AudioChunk chunk = AudioRecorder.prepareAudioChunk(windowIndex, rawWindow, DspConstants.SAMPLE_RATE, 1.0f, 0L);
        float[] samples = chunk.getSamples();
        RpmHarmonicsAnalyzer.RpmResult rpmRes = rpmAnalyzer.analyzeChunk(samples);

        float[] flatTensor = new float[DspConstants.TENSOR_FLAT_SIZE];
        preprocessor.processAudioChunkToFlatTensor(samples, flatTensor);

        // Indeksy jak w MainViewModel: [beeping, clicking, normal, scratching] wg nazw klas detektora
        float[] modelOut = runInt8(flatTensor);
        Map<String, Float> byName = new LinkedHashMap<>();
        for (int i = 0; i < CLASS_NAMES.length; i++) {
            byName.put(CLASS_NAMES[i], modelOut[i]);
        }
        float[] rawProbs = new float[]{
                byName.getOrDefault("beeping", 0f),
                byName.getOrDefault("clicking", 0f),
                byName.getOrDefault("normal", 0f),
                byName.getOrDefault("scratching", 0f)
        };

        DspPhysicalGuard.SanitizationResult guard = physicalGuard.sanitizeProbabilities(
                rawProbs, samples, flatTensor, rpmRes, chunk.getRawRms(), chunk.getRawSamples());
        float[] san = guard.sanitizedProbs;
        float faultProbability = san[0] + san[1] + san[3];
        return new WindowResult(rawProbs, guard, faultProbability, faultProbability >= FAULT_THRESHOLD);
    }

    private static void assertProbabilityVector(String what, float[] p, float sumTolerance) {
        assertEquals(what + ": oczekiwano 4 klas", 4, p.length);
        float sum = 0f;
        for (float v : p) {
            assertTrue(what + ": wartość nieskończona lub NaN", Float.isFinite(v));
            assertTrue(what + ": wartość poza [0, 1]: " + v, v >= -1e-6f && v <= 1.0f + 1e-6f);
            sum += v;
        }
        assertEquals(what + ": suma prawdopodobieństw", 1.0f, sum, sumTolerance);
    }

    // ------------------------------------------------------------------------------------------
    // Testy
    // ------------------------------------------------------------------------------------------

    /** Pliki i dyski (group_key) splitu test nie występują w train ani validate (ADR-001: podział po nagraniu/dysku). */
    @Test
    public void testSplitManifestTestFilesAreDisjointFromTrain() throws Exception {
        List<ManifestEntry> entries = loadManifest();
        Set<String> trainFiles = new HashSet<>();
        Set<String> trainGroups = new HashSet<>();
        Set<String> testFiles = new HashSet<>();
        Set<String> testGroups = new HashSet<>();
        Set<String> testClasses = new HashSet<>();
        for (ManifestEntry e : entries) {
            if (e.split.equals("test")) {
                testFiles.add(e.file);
                testClasses.add(e.cls);
                if (e.groupKey != null) {
                    testGroups.add(e.groupKey);
                }
            } else {
                trainFiles.add(e.file);
                if (e.groupKey != null) {
                    trainGroups.add(e.groupKey);
                }
            }
        }
        assertFalse("Split test w manifeście jest pusty", testFiles.isEmpty());
        for (String cls : CLASS_NAMES) {
            assertTrue("Split test nie zawiera klasy " + cls, testClasses.contains(cls));
        }
        Set<String> fileOverlap = new HashSet<>(testFiles);
        fileOverlap.retainAll(trainFiles);
        assertTrue("Pliki jednocześnie w test i train/validate: " + fileOverlap, fileOverlap.isEmpty());
        Set<String> groupOverlap = new HashSet<>(testGroups);
        groupOverlap.retainAll(trainGroups);
        assertTrue("Dyski (group_key) jednocześnie w test i train/validate: " + groupOverlap, groupOverlap.isEmpty());
    }

    /**
     * Ścieżka aplikacji na oknach 3 s (bez nakładania, jak validate/test w ADR-001) z nagrań splitu test.
     * Asercje: poprawne rozkłady przed i po strażniku, P(fault) == 1 - P(normal), bramka ciszy daje
     * {0, 0, 1, 0}. Wyniki per klasa są drukowane, bez progów trafności.
     */
    @Test
    public void testAppWindowPipelineOnTestSplit() throws Exception {
        List<ManifestEntry> entries = loadManifest();
        File categorized = new File(repoRoot, "dataset_categorized");
        Assume.assumeTrue("Brak dataset_categorized/ (nagrania źródłowe)", categorized.isDirectory());
        openInt8Session();

        Map<String, int[]> perClass = new LinkedHashMap<>();   // [okna, okna awarii, okna ciszy]
        Map<String, double[]> sumFault = new LinkedHashMap<>();
        for (String cls : CLASS_NAMES) {
            perClass.put(cls, new int[3]);
            sumFault.put(cls, new double[1]);
        }
        int missingFiles = 0;
        int unsupportedFiles = 0;
        int shortFiles = 0;
        final int n = DspConstants.CHUNK_SAMPLES;

        for (ManifestEntry e : entries) {
            if (!e.split.equals("test") || !perClass.containsKey(e.cls)) {
                continue;
            }
            File wav = new File(categorized, e.file);
            if (!wav.isFile()) {
                missingFiles++;
                continue;
            }
            float[] audio = readPcm16Mono22050(wav);
            if (audio == null) {
                unsupportedFiles++;
                continue;
            }
            if (audio.length < n) {
                shortFiles++;
                continue;
            }
            int windows = Math.min(MAX_WINDOWS_PER_FILE, audio.length / n);
            for (int w = 0; w < windows; w++) {
                float[] raw = new float[n];
                System.arraycopy(audio, w * n, raw, 0, n);
                WindowResult r = evaluateAppWindow(w, raw);
                String where = e.file + " okno " + w;

                assertProbabilityVector(where + " (model INT8)", r.rawProbs, 1e-2f);
                float[] san = r.guard.sanitizedProbs;
                assertProbabilityVector(where + " (po strażniku)", san, 1e-4f);
                assertEquals(where + ": P(fault) musi być równe 1 - P(normal)",
                        1.0f - san[2], r.faultProbability, 1e-4f);
                if (r.guard.isSilenceGate) {
                    assertEquals(where + ": bramka ciszy zeruje awarie", 1.0f, san[2], 0f);
                    assertFalse(where + ": okno ciszy nie może być oknem awarii", r.isFaultWindow);
                }

                int[] c = perClass.get(e.cls);
                c[0]++;
                if (r.isFaultWindow) {
                    c[1]++;
                }
                if (r.guard.isSilenceGate) {
                    c[2]++;
                }
                sumFault.get(e.cls)[0] += r.faultProbability;
            }
        }

        int total = 0;
        System.out.println("DatasetAudioPipelineTest (split test, INT8, P(fault) >= 0.70, maks. "
                + MAX_WINDOWS_PER_FILE + " okna/plik):");
        for (String cls : CLASS_NAMES) {
            int[] c = perClass.get(cls);
            total += c[0];
            System.out.println(String.format(Locale.US,
                    "  %-10s okna=%3d  okna_awarii=%3d (%.1f%%)  cisza=%d  śr. P(fault)=%.3f",
                    cls, c[0], c[1], c[0] > 0 ? 100.0 * c[1] / c[0] : 0.0, c[2],
                    c[0] > 0 ? sumFault.get(cls)[0] / c[0] : 0.0));
        }
        System.out.println("  pominięte: brak pliku=" + missingFiles + ", format=" + unsupportedFiles
                + ", krótsze niż 3 s=" + shortFiles);
        Assume.assumeTrue("Żadne nagranie splitu test nie jest dostępne lokalnie", total > 0);
        assertEquals("Nagrania z manifestu w nieobsługiwanym formacie (oczekiwano PCM16 mono 22 050 Hz)",
                0, unsupportedFiles);
    }

    /**
     * Holdout spoza treningu: fragment 3.0-6.0 s z data/raw/computer_ambient/Sounds_made_by_a_fan.wav
     * (22 050 Hz mono PCM16). Jedno okno to test regresji, nie miara FPR. Na tym fragmencie sam model
     * INT8 daje P(normal) bliskie 1, strażnik nie musi wetować; asercja dotyczy decyzji okna aplikacji.
     */
    @Test
    public void testPcFanHoldoutWindowIsNotFault() throws Exception {
        File wav = new File(appModuleDir, "src/test/resources/holdout_pc_fan_3s_22050.wav");
        if (!wav.isFile()) {
            wav = new File(System.getProperty("user.dir"), "src/test/resources/holdout_pc_fan_3s_22050.wav");
        }
        Assume.assumeTrue("Brak pliku holdout_pc_fan_3s_22050.wav", wav.isFile());
        openInt8Session();

        float[] audio = readPcm16Mono22050(wav);
        if (audio == null) {
            fail("holdout_pc_fan_3s_22050.wav musi być PCM16 mono 22 050 Hz");
        }
        float[] raw = new float[DspConstants.CHUNK_SAMPLES];
        System.arraycopy(audio, 0, raw, 0, Math.min(audio.length, raw.length));
        WindowResult r = evaluateAppWindow(0, raw);

        System.out.println("EVAL FAN (INT8): P(fault)=" + r.faultProbability + ", raw="
                + java.util.Arrays.toString(r.rawProbs) + ", audit=" + r.guard.auditLog);
        assertFalse("Fragment musi mieć energię powyżej bramki ciszy (inaczej test sprawdza tylko bramkę)",
                r.guard.isSilenceGate);
        assertProbabilityVector("wentylator (po strażniku)", r.guard.sanitizedProbs, 1e-4f);
        assertFalse("Szum wentylatora PC nie może dać okna awarii (P(fault) >= 0.70)", r.isFaultWindow);
    }
}
