package com.acoustichddsentinel.ui;
import com.acoustichddsentinel.audio.AudioGapEstimator;
import com.acoustichddsentinel.audio.RawSessionAudio;
import com.acoustichddsentinel.audio.SessionExporter;
import com.acoustichddsentinel.ml.ClassificationResult;
import org.junit.Rule; import org.junit.Test; import org.junit.rules.TemporaryFolder;
import java.io.*; import java.util.*;
import static org.junit.Assert.*;
public class AuditSessionRulesTest {
    @Rule public TemporaryFolder tmp = new TemporaryFolder();
    private static ClassificationResult w(float b, float c, float n, float s) { Map<String, Float> m = new HashMap<>(); m.put("beeping", b); m.put("clicking", c); m.put("normal", n); m.put("scratching", s); boolean f = b + c + s >= 0.70f; return new ClassificationResult(f ? "clicking" : "normal", f ? c : n, m, f, 1L, null, null); }
    @Test public void rpmDoesNotOverrideLowNormalOrOodOrLoneFault() {
        ClassificationResult f = w(0.004f, 0.98f, 0.014f, 0.002f);
        assertEquals("ambient", MainViewModel.computeFinalVerdict(Collections.nCopies(5, w(.23f, .23f, .31f, .23f)), null, "7200 RPM", 0, 0, .02f, false, 0, 0, 0f).finalDominantClass);
        assertEquals("ambient", MainViewModel.computeFinalVerdict(Collections.nCopies(5, w(.01f, .01f, .97f, .01f)), null, "7200 RPM", 5, 0, .02f, false, 0, 0, 0f).finalDominantClass);
        assertEquals("ambient", MainViewModel.computeFinalVerdict(Collections.singletonList(f), f, "7200 RPM", 0, 0, .02f, true, 0, 200, 0f).finalDominantClass);
        assertEquals("normal", MainViewModel.computeFinalVerdict(Collections.nCopies(3, w(.02f, .02f, .94f, .02f)), null, "7200 RPM", 0, 0, .02f, false, 0, 0, 0f).finalDominantClass);
    }
    @Test public void loneFaultWindowIsReportedOnCardWithoutChangingVerdict() {
        ClassificationResult f = w(.01f, .97f, .01f, .01f), ok = w(.01f, .01f, .97f, .01f);
        List<ClassificationResult> five = Arrays.asList(ok, f, ok, ok, ok);
        for (String rpm : new String[]{"7200 RPM", null}) {
            MainViewModel.FinalVerdict v = MainViewModel.computeFinalVerdict(five, f, rpm, 0, 0, .02f, false, 0, 0, 0f);
            assertEquals("normal", v.finalDominantClass); assertFalse(v.isFinalFault);
            assertFalse(v.customRecommendation, v.customRecommendation.contains("brak sygnatur"));
            assertTrue(MainViewModel.qualityWarnings(v.customRecommendation).contains("w 1 z 5 okien"));
        }
        String shortened = MainViewModel.computeFinalVerdict(Arrays.asList(ok, ok, f), f, null, 0, 0, .02f, true, 0, 0, 0f).customRecommendation;
        assertTrue(shortened.contains(MainViewModel.SHORT_SCAN_ANNOTATION)); assertTrue(MainViewModel.hasUnconfirmedFault(shortened));
        assertTrue(MainViewModel.qualityWarnings(shortened).contains("w 1 z 3 okien")); assertFalse(MainViewModel.qualityWarnings(shortened).contains("skrócony"));
        MainViewModel.FinalVerdict clean = MainViewModel.computeFinalVerdict(Collections.nCopies(5, ok), null, "7200 RPM", 0, 0, .02f, false, 0, 0, 0f);
        assertTrue(clean.customRecommendation.contains("brak sygnatur")); assertEquals("", MainViewModel.qualityWarnings(clean.customRecommendation)); assertFalse(MainViewModel.hasUnconfirmedFault(clean.customRecommendation)); assertFalse(MainViewModel.hasUnconfirmedFault(null));
        MainViewModel.FinalVerdict fault = MainViewModel.computeFinalVerdict(Arrays.asList(f, f), f, null, 0, 0, .02f, false, 0, 0, 0f);
        assertTrue(fault.isFinalFault); assertFalse(fault.customRecommendation.contains("bez potwierdzenia"));
    }
    @Test public void stopAfterFullScanIsNotShortened() {
        assertTrue(MainViewModel.isManuallyShortened(true, false, 4));
        assertFalse(MainViewModel.isManuallyShortened(true, false, 5));
        assertFalse(MainViewModel.isManuallyShortened(true, true, 2));
        assertFalse(MainViewModel.isManuallyShortened(false, false, 3));
    }
    @Test public void gatedWindowNeverEndsScanAsHealthy() {
        assertEquals(MainViewModel.EarlyStopReason.NONE, MainViewModel.evaluateEarlyStop(0, false, true, 1f, 1, false, false, true));
        assertEquals(MainViewModel.EarlyStopReason.NONE, MainViewModel.evaluateEarlyStop(0, false, false, 1f, 3, false, false, true));
        assertEquals(MainViewModel.EarlyStopReason.FAULT_CONFIRMED, MainViewModel.evaluateEarlyStop(2, false, false, 1f, 3, true, true, true));
    }
    @Test public void absorbedStallIsNotLossButOverrunIs() {
        for (int lost : new int[]{0, 22050}) { AudioGapEstimator e = new AudioGapEstimator(2205, 26); long read = 0, cap = 0;
            for (int i = 0; i < 20; i++) { read += 2048; cap += 2048; e.update(cap + 512, read); }
            cap += 44100 + lost; long target = cap;
            while (read + lost < target) { read += 2048; if (read + lost > cap) cap = read + lost; e.update(cap + 512, read); }
            for (int i = 0; i < 30; i++) { read += 2048; cap += 2048; e.update(cap + 512, read); }
            assertEquals(lost == 0 ? 0 : lost - 2205, e.getLostFrames()); }
    }
    @Test public void failedExportLeavesNoZip() throws Exception {
        File rec = tmp.newFolder("r"); try (FileOutputStream o = new FileOutputStream(new File(rec, "a" + RawSessionAudio.WAV_SUFFIX))) { o.write(new byte[9]); }
        File bad = new File(rec, "b" + RawSessionAudio.WAV_SUFFIX); assertTrue(bad.createNewFile()); org.junit.Assume.assumeTrue(bad.setReadable(false, false) && !bad.canRead());
        File zip = new File(tmp.getRoot(), "x.zip"); try { SessionExporter.exportZip(rec, zip); fail(); } catch (IOException expected) { } assertFalse(zip.exists());
    }
    @Test public void cleanOldExportsWithNullKeepRemovesEveryZip() throws Exception {
        File d = tmp.newFolder("exp"); assertTrue(new File(d, "a.zip").createNewFile() && new File(d, "b.zip").createNewFile());
        SessionExporter.cleanOldExports(d, null); assertEquals(0, d.list().length);
    }
    @Test public void qualityWarningsReachCard() {
        String r = "Dysk sprawny." + MainViewModel.SHORT_SCAN_ANNOTATION + String.format(Locale.US, MainViewModel.AUDIO_GAP_ANNOTATION_FORMAT, 250) + String.format(Locale.US, MainViewModel.INPUT_CLIPPING_ANNOTATION_FORMAT, 2.5f);
        assertTrue(MainViewModel.qualityWarnings(r).contains("250 ms") && MainViewModel.qualityWarnings(r).contains("2.5%")); assertFalse(MainViewModel.qualityWarnings(r).contains("skrócony"));
        assertEquals("", MainViewModel.qualityWarnings("Dysk sprawny.")); assertEquals("", MainViewModel.qualityWarnings(null));
    }
}
