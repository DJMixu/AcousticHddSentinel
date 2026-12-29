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
 * - ręczne zatrzymanie przez użytkownika (jawna flaga userStoppedEarly) po 1 oknie dopuszcza werdykt awarii
 *   z adnotacją; early stop algorytmu i okna utracone przez błąd nie dają adnotacji ani awarii z 1 okna,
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

    private static MainViewModel.FinalVerdict verdict(List<ClassificationResult> windows,
                                                      ClassificationResult best,
                                                      String rpm,
                                                      boolean userStoppedEarly,
                                                      int errorWindows) {
        return MainViewModel.computeFinalVerdict(windows, best, rpm, 0, 0, 0.020f, userStoppedEarly, errorWindows);
    }

    @Test
    public void testUserStoppedAfterOneFaultWindowProducesFaultWithShortScanAnnotation() {
        ClassificationResult faultWindow = createResult("clicking", 0.03f, 0.90f, 0.05f, 0.02f, true, 40L);
        List<ClassificationResult> windows = Collections.singletonList(faultWindow);

        MainViewModel.FinalVerdict v = verdict(windows, faultWindow, null, true, 0);

        assertTrue("Ręczne zatrzymanie po 1 oknie z P(fault) >= 0.70 dopuszcza werdykt awarii", v.isFinalFault);
        assertEquals("clicking", v.finalDominantClass);
        assertTrue(v.customRecommendation.contains(MainViewModel.SHORT_SCAN_ANNOTATION));
        assertEquals(40L, v.avgInferenceTimeMs);
    }

    @Test
    public void testInputClippingOnlyAnnotatesAndKeepsVerdict() {
        ClassificationResult faultWindow = createResult("clicking", 0.03f, 0.90f, 0.05f, 0.02f, true, 40L);
        List<ClassificationResult> windows = Arrays.asList(faultWindow, faultWindow);

        MainViewModel.FinalVerdict clean = MainViewModel.computeFinalVerdict(
                windows, faultWindow, null, 0, 0, 0.01f, false, 0, 0, 0.0f);
        MainViewModel.FinalVerdict clipped = MainViewModel.computeFinalVerdict(
                windows, faultWindow, null, 0, 0, 0.01f, false, 0, 0, 0.025f);

        assertEquals(clean.isFinalFault, clipped.isFinalFault);
        assertEquals(clean.finalDominantClass, clipped.finalDominantClass);
        assertFalse(clean.customRecommendation.contains("przesterowanie"));
        assertTrue(clipped.customRecommendation.contains(
                String.format(java.util.Locale.US, MainViewModel.INPUT_CLIPPING_ANNOTATION_FORMAT, 2.5f)));
    }

    @Test
    public void testAudioGapDisablesSingleWindowRuleAndAnnotates() {
        ClassificationResult faultWindow = createResult("clicking", 0.03f, 0.90f, 0.05f, 0.02f, true, 40L);
        List<ClassificationResult> windows = Collections.singletonList(faultWindow);

        MainViewModel.FinalVerdict v = MainViewModel.computeFinalVerdict(
                windows, faultWindow, null, 0, 0, 0.01f, true, 0, 250);

        assertFalse("Luka w nagraniu (sklejka) nie może dać awarii z 1 okna", v.isFinalFault);
        assertTrue(v.customRecommendation.contains(
                String.format(java.util.Locale.US, MainViewModel.AUDIO_GAP_ANNOTATION_FORMAT, 250)));

        MainViewModel.FinalVerdict noGap = MainViewModel.computeFinalVerdict(
                windows, faultWindow, null, 0, 0, 0.01f, true, 0, 0);
        assertTrue(noGap.isFinalFault);
        assertFalse(noGap.customRecommendation.contains("utracono"));
    }

    @Test
    public void testSingleFaultWindowLeftByErrorsIsNotFaultAndNotShortScan() {
        // Pozostałe okna utracone przez wyjątek: 1 okno awarii nie wystarcza, brak adnotacji „pomiar skrócony”.
        ClassificationResult faultWindow = createResult("clicking", 0.03f, 0.90f, 0.05f, 0.02f, true, 40L);
        List<ClassificationResult> windows = Collections.singletonList(faultWindow);

        MainViewModel.FinalVerdict v = verdict(windows, faultWindow, null, false, 4);

        assertFalse("Okna utracone przez błąd nie mogą dać werdyktu awarii z 1 okna", v.isFinalFault);
        assertFalse(v.customRecommendation.contains(MainViewModel.SHORT_SCAN_ANNOTATION));
        assertTrue(v.customRecommendation.contains(
                String.format(java.util.Locale.US, MainViewModel.ERROR_WINDOWS_ANNOTATION_FORMAT, 4)));
    }

    @Test
    public void testUserStopWithErrorWindowsDoesNotAllowSingleWindowFault() {
        ClassificationResult faultWindow = createResult("clicking", 0.03f, 0.90f, 0.05f, 0.02f, true, 40L);
        List<ClassificationResult> windows = Collections.singletonList(faultWindow);

        MainViewModel.FinalVerdict v = verdict(windows, faultWindow, null, true, 1);

        assertFalse(v.isFinalFault);
        assertTrue(v.customRecommendation.contains(MainViewModel.SHORT_SCAN_ANNOTATION));
    }

    @Test
    public void testAlgorithmicEarlyStopAfterWindowZeroHasNoShortScanAnnotation() {
        // Early stop HEALTHY_WITH_ROTATION po oknie 0: 1 okno, ale to nie użytkownik skrócił pomiar.
        ClassificationResult normalWindow = createResult("normal", 0.02f, 0.03f, 0.92f, 0.03f, false, 35L);
        List<ClassificationResult> windows = Collections.singletonList(normalWindow);

        MainViewModel.FinalVerdict v = verdict(windows, null, "7200 RPM", false, 0);

        assertFalse(v.isFinalFault);
        assertEquals("normal", v.finalDominantClass);
        assertFalse(v.customRecommendation.contains(MainViewModel.SHORT_SCAN_ANNOTATION));
    }

    @Test
    public void testSingleWindowQuietNormalWithoutRpmProducesNormal() {
        ClassificationResult normalWindow = createResult("normal", 0.02f, 0.03f, 0.92f, 0.03f, false, 30L);
        List<ClassificationResult> windows = Collections.singletonList(normalWindow);

        MainViewModel.FinalVerdict v = verdict(windows, null, null, false, 0);

        assertFalse(v.isFinalFault);
        assertEquals("H4: Cichy sprawny dysk bez piku RPM musi otrzymać normal zamiast ambient", "normal", v.finalDominantClass);
        assertFalse(v.customRecommendation.contains(MainViewModel.SHORT_SCAN_ANNOTATION));
    }

    @Test
    public void testUserStoppedAfterTwoWindowsAnnotatesButKeepsTwoWindowConsensus() {
        ClassificationResult faultWindow = createResult("clicking", 0.02f, 0.90f, 0.05f, 0.03f, true, 50L);
        ClassificationResult normalWindow = createResult("normal", 0.01f, 0.02f, 0.95f, 0.02f, false, 30L);
        List<ClassificationResult> windows = Arrays.asList(faultWindow, normalWindow);

        MainViewModel.FinalVerdict v = verdict(windows, faultWindow, "7200 RPM", true, 0);

        assertFalse(v.isFinalFault);
        assertTrue(v.customRecommendation.contains(MainViewModel.SHORT_SCAN_ANNOTATION));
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
                windows, null, null, 1, 1, 0.001f, false, 0
        );

        assertFalse(verdict.isFinalFault);
        assertEquals("Cisza rawRms < 0.002 musi dać ambient", "ambient", verdict.finalDominantClass);
        assertFalse(verdict.customRecommendation.contains(MainViewModel.SHORT_SCAN_ANNOTATION));
    }

    @Test
    public void testLowNormalConfidenceBelowFaultThresholdWithoutRpmProducesAmbient() {
        // Spójne z produkcją: P(fault) = 0.60 < 0.70, więc żadne okno nie jest awarią i bestAnomaly = null.
        ClassificationResult w1 = createResult("normal", 0.20f, 0.22f, 0.40f, 0.18f, false, 30L);
        ClassificationResult w2 = createResult("normal", 0.20f, 0.22f, 0.40f, 0.18f, false, 30L);
        List<ClassificationResult> windows = Arrays.asList(w1, w2);

        MainViewModel.FinalVerdict verdict = MainViewModel.computeFinalVerdict(
                windows, null, null, 0, 0, 0.020f
        );

        assertFalse(verdict.isFinalFault);
        assertEquals("Niska pewność probNormal (< 0.55) bez RPM musi dać ambient", "ambient", verdict.finalDominantClass);
    }

    @Test
    public void testTwoWindowsWithOnlyOneFaultDoesNotTriggerFault() {
        ClassificationResult faultWindow = createResult("clicking", 0.02f, 0.90f, 0.05f, 0.03f, true, 50L);
        ClassificationResult normalWindow = createResult("normal", 0.01f, 0.02f, 0.95f, 0.02f, false, 30L);
        List<ClassificationResult> windows = Arrays.asList(faultWindow, normalWindow);

        MainViewModel.FinalVerdict verdict = MainViewModel.computeFinalVerdict(windows, faultWindow, "7200 RPM");

        assertFalse("Dla >= 2 okien pojedyncze okno awarii nie może wywołać fałszywego alarmu", verdict.isFinalFault);
        assertEquals("ambient", verdict.finalDominantClass);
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
