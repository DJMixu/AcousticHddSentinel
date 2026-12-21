package com.acoustichddsentinel.ui;

import com.acoustichddsentinel.ml.ClassificationResult;

import org.junit.Test;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

/**
 * Granice progu okna awarii P(fault) = P(beeping) + P(clicking) + P(scratching) >= 0.70
 * w statycznym MainViewModel.computeFinalVerdict (ten sam próg co w pętli okien MainViewModel).
 * Wartości 0.70f dobrane tak, by suma float była dokładnie 0.70f (pozostałe klasy awarii = 0).
 */
public class MainViewModelFaultThresholdTest {

    private static ClassificationResult result(float pBeep, float pClick, float pScratch) {
        Map<String, Float> probs = new HashMap<>();
        probs.put("beeping", pBeep);
        probs.put("clicking", pClick);
        probs.put("normal", 1.0f - pBeep - pClick - pScratch);
        probs.put("scratching", pScratch);
        String dominant = pBeep >= pClick && pBeep >= pScratch ? "beeping" : (pClick >= pScratch ? "clicking" : "scratching");
        return new ClassificationResult(dominant, probs.get(dominant), probs, true, 10L, null, null);
    }

    private static boolean singleWindowFault(ClassificationResult r) {
        List<ClassificationResult> windows = Collections.singletonList(r);
        return MainViewModel.computeFinalVerdict(windows, r, null).isFinalFault;
    }

    private static boolean twoWindowFault(ClassificationResult r) {
        List<ClassificationResult> windows = Arrays.asList(r, r);
        return MainViewModel.computeFinalVerdict(windows, r, null).isFinalFault;
    }

    @Test
    public void justBelowThresholdIsNotFault() {
        assertFalse(singleWindowFault(result(0.69f, 0.0f, 0.0f)));
        assertFalse(twoWindowFault(result(0.0f, 0.69f, 0.0f)));
    }

    @Test
    public void exactlyAtThresholdIsFault() {
        assertTrue(singleWindowFault(result(0.70f, 0.0f, 0.0f)));
        assertTrue(twoWindowFault(result(0.0f, 0.0f, 0.70f)));
    }

    @Test
    public void justAboveThresholdIsFault() {
        assertTrue(singleWindowFault(result(0.0f, 0.71f, 0.0f)));
        assertTrue(twoWindowFault(result(0.71f, 0.0f, 0.0f)));
    }

    @Test
    public void thresholdAppliesToSumOfFaultClasses() {
        // 0.30 + 0.25 + 0.20 = 0.75 >= 0.70, żadna klasa sama nie przekracza progu.
        assertTrue(twoWindowFault(result(0.30f, 0.25f, 0.20f)));
        // 0.30 + 0.20 + 0.15 = 0.65 < 0.70.
        assertFalse(twoWindowFault(result(0.30f, 0.20f, 0.15f)));
    }
}
