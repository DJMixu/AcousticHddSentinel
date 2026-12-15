package com.acoustichddsentinel.ui;

import com.acoustichddsentinel.ml.ClassificationResult;

import org.junit.Test;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

/**
 * Testy jednostkowe logiki werdyktu końcowego MainViewModel.computeFinalVerdict (C8):
 * - ręczne skrócenie do 1 okna (3.0-4.4s) dopuszcza werdykt awarii z adnotacją o skróconym pomiarze,
 * - pomiar >= 2 okien zachowuje wymóg konsensusu faultWindowsCount >= 2,
 * - zachowanie reguł normal vs ambient (detectedRpmOverall).
 */
public class MainViewModelVerdictTest {

    private static ClassificationResult createResult(String dominant, float pBeep, float pClick, float pNorm, float pScratch, boolean anomaly, long infMs) {
        Map<String, Float> probs = new HashMap<>();
        probs.put("beeping", pBeep);
        probs.put("clicking", pClick);
        probs.put("normal", pNorm);
        probs.put("scratching", pScratch);
        float conf = probs.getOrDefault(dominant, 0.0f);
        return new ClassificationResult(dominant, conf, probs, anomaly, infMs, null, null);
    }

    @Test
    public void testSingleWindowFaultVerdictProducesFaultWithShortScanAnnotation() {
        ClassificationResult faultWindow = createResult("clicking", 0.03f, 0.90f, 0.05f, 0.02f, true, 40L);
        List<ClassificationResult> windows = Collections.singletonList(faultWindow);

        MainViewModel.FinalVerdict verdict = MainViewModel.computeFinalVerdict(windows, faultWindow, null);

        assertTrue("Pojedyncze okno z P(fault) >= 0.70 przy ręcznym zatrzymaniu musi zwrócić awarię", verdict.isFinalFault);
        assertEquals("clicking", verdict.finalDominantClass);
        assertTrue("Rekomendacja musi zawierać adnotację o skróconym pomiarze",
                verdict.customRecommendation.contains(MainViewModel.SHORT_SCAN_ANNOTATION));
        assertEquals(40L, verdict.avgInferenceTimeMs);
    }

    @Test
    public void testSingleWindowNormalWithRpmProducesNormalWithShortScanAnnotation() {
        ClassificationResult normalWindow = createResult("normal", 0.02f, 0.03f, 0.92f, 0.03f, false, 35L);
        List<ClassificationResult> windows = Collections.singletonList(normalWindow);

        MainViewModel.FinalVerdict verdict = MainViewModel.computeFinalVerdict(windows, null, "7200 RPM");

        assertFalse(verdict.isFinalFault);
        assertEquals("normal", verdict.finalDominantClass);
        assertTrue(verdict.customRecommendation.contains(MainViewModel.SHORT_SCAN_ANNOTATION));
    }

    @Test
    public void testSingleWindowQuietNormalWithoutRpmProducesNormalWithShortScanAnnotation() {
        ClassificationResult normalWindow = createResult("normal", 0.02f, 0.03f, 0.92f, 0.03f, false, 30L);
        List<ClassificationResult> windows = Collections.singletonList(normalWindow);

        MainViewModel.FinalVerdict verdict = MainViewModel.computeFinalVerdict(windows, null, null);

        assertFalse(verdict.isFinalFault);
        assertEquals("H4: Cichy sprawny dysk bez piku RPM musi otrzymać normal zamiast ambient", "normal", verdict.finalDominantClass);
        assertTrue(verdict.customRecommendation.contains(MainViewModel.SHORT_SCAN_ANNOTATION));
    }

    @Test
    public void testQuietHealthyDriveWithoutRpmProducesNormal() {
        ClassificationResult w1 = createResult("normal", 0.03f, 0.02f, 0.91f, 0.04f, false, 32L);
        ClassificationResult w2 = createResult("normal", 0.02f, 0.03f, 0.90f, 0.05f, false, 34L);
        List<ClassificationResult> windows = Arrays.asList(w1, w2);

        MainViewModel.FinalVerdict verdict = MainViewModel.computeFinalVerdict(
                windows, null, null, 0, 0, 0.015f
        );

        assertFalse(verdict.isFinalFault);
        assertEquals("normal", verdict.finalDominantClass);
        assertEquals(0.905f, verdict.finalConfidence, 0.01f);
    }

    @Test
    public void testFanNoiseWithoutRpmProducesAmbient() {
        ClassificationResult w1 = createResult("normal", 0.01f, 0.02f, 0.95f, 0.02f, false, 30L);
        ClassificationResult w2 = createResult("normal", 0.01f, 0.02f, 0.95f, 0.02f, false, 30L);
        List<ClassificationResult> windows = Arrays.asList(w1, w2);

        MainViewModel.FinalVerdict verdict = MainViewModel.computeFinalVerdict(
                windows, null, null, 2, 0, 0.030f
        );

        assertFalse(verdict.isFinalFault);
        assertEquals("Wentylator OOD wykryty przez strażnika bez RPM musi dać ambient", "ambient", verdict.finalDominantClass);
    }

    @Test
    public void testSilenceWithoutRpmProducesAmbient() {
        ClassificationResult w1 = createResult("normal", 0.0f, 0.0f, 1.0f, 0.0f, false, 28L);
        List<ClassificationResult> windows = Collections.singletonList(w1);

        MainViewModel.FinalVerdict verdict = MainViewModel.computeFinalVerdict(
                windows, null, null, 1, 1, 0.001f
        );

        assertFalse(verdict.isFinalFault);
        assertEquals("Cisza rawRms < 0.002 musi dać ambient", "ambient", verdict.finalDominantClass);
        assertTrue(verdict.customRecommendation.contains(MainViewModel.SHORT_SCAN_ANNOTATION));
    }

    @Test
    public void testHighEntropyWithoutRpmProducesAmbient() {
        ClassificationResult w1 = createResult("normal", 0.24f, 0.25f, 0.28f, 0.23f, false, 30L);
        ClassificationResult w2 = createResult("normal", 0.24f, 0.25f, 0.28f, 0.23f, false, 30L);
        List<ClassificationResult> windows = Arrays.asList(w1, w2);

        MainViewModel.FinalVerdict verdict = MainViewModel.computeFinalVerdict(
                windows, null, null, 0, 0, 0.020f
        );

        assertFalse(verdict.isFinalFault);
        assertEquals("Wysoka entropia i niska pewność probNormal bez RPM musi dać ambient", "ambient", verdict.finalDominantClass);
    }

    @Test
    public void testTwoWindowsWithOnlyOneFaultDoesNotTriggerFault() {
        ClassificationResult faultWindow = createResult("clicking", 0.02f, 0.90f, 0.05f, 0.03f, true, 50L);
        ClassificationResult normalWindow = createResult("normal", 0.01f, 0.02f, 0.95f, 0.02f, false, 30L);
        List<ClassificationResult> windows = Arrays.asList(faultWindow, normalWindow);

        MainViewModel.FinalVerdict verdict = MainViewModel.computeFinalVerdict(windows, faultWindow, "7200 RPM");

        assertFalse("Dla >= 2 okien pojedyncze okno awarii nie może wywołać fałszywego alarmu", verdict.isFinalFault);
        assertEquals("normal", verdict.finalDominantClass);
        assertFalse("Pełny wielookienkowy pomiar nie może mieć adnotacji skróconego skanu",
                verdict.customRecommendation.contains(MainViewModel.SHORT_SCAN_ANNOTATION));
        assertEquals(40L, verdict.avgInferenceTimeMs);
    }

    @Test
    public void testTwoWindowsWithTwoFaultsTriggersFaultWithoutShortAnnotation() {
        ClassificationResult fault1 = createResult("clicking", 0.02f, 0.85f, 0.10f, 0.03f, true, 44L);
        ClassificationResult fault2 = createResult("clicking", 0.01f, 0.91f, 0.05f, 0.03f, true, 46L);
        List<ClassificationResult> windows = Arrays.asList(fault1, fault2);

        MainViewModel.FinalVerdict verdict = MainViewModel.computeFinalVerdict(windows, fault2, null);

        assertTrue(verdict.isFinalFault);
        assertEquals("clicking", verdict.finalDominantClass);
        assertFalse(verdict.customRecommendation.contains(MainViewModel.SHORT_SCAN_ANNOTATION));
        assertEquals(45L, verdict.avgInferenceTimeMs);
    }
}
