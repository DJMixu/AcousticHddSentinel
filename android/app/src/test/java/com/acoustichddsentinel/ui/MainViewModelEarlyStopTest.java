package com.acoustichddsentinel.ui;

import org.junit.Test;

import static org.junit.Assert.assertEquals;

/**
 * Tabelaryczny test reguły wczesnego zatrzymania MainViewModel.evaluateEarlyStop:
 * reguły „sprawny” działają tylko gdy faultWindowCount == 0, więc pojedyncze okno awarii
 * może zostać potwierdzone w kolejnych oknach.
 */
public class MainViewModelEarlyStopTest {

    private static final class Case {
        final String name;
        final int faultWindowCount;
        final boolean isFaultWindow;
        final boolean hasRotation;
        final float confidence;
        final int windowCount;
        final boolean prev1Anomaly;
        final boolean prev2Anomaly;
        final MainViewModel.EarlyStopReason expected;

        Case(String name, int faultWindowCount, boolean isFaultWindow, boolean hasRotation, float confidence,
             int windowCount, boolean prev1Anomaly, boolean prev2Anomaly, MainViewModel.EarlyStopReason expected) {
            this.name = name;
            this.faultWindowCount = faultWindowCount;
            this.isFaultWindow = isFaultWindow;
            this.hasRotation = hasRotation;
            this.confidence = confidence;
            this.windowCount = windowCount;
            this.prev1Anomaly = prev1Anomaly;
            this.prev2Anomaly = prev2Anomaly;
            this.expected = expected;
        }
    }

    private static final MainViewModel.EarlyStopReason NONE = MainViewModel.EarlyStopReason.NONE;
    private static final MainViewModel.EarlyStopReason FAULT = MainViewModel.EarlyStopReason.FAULT_CONFIRMED;
    private static final MainViewModel.EarlyStopReason ROTATION = MainViewModel.EarlyStopReason.HEALTHY_WITH_ROTATION;
    private static final MainViewModel.EarlyStopReason CONSENSUS = MainViewModel.EarlyStopReason.HEALTHY_CONSENSUS;

    private static final Case[] CASES = {
            // Brak awarii + rotacja + pewność >= 0.80 -> stop
            new Case("no faults, rotation, conf 0.95, window 1", 0, false, true, 0.95f, 1, false, false, ROTATION),
            new Case("no faults, rotation, conf 0.80 (boundary)", 0, false, true, 0.80f, 1, false, false, ROTATION),
            new Case("no faults, rotation, conf 0.79 (boundary)", 0, false, true, 0.79f, 1, false, false, NONE),
            new Case("no faults, no rotation, conf 0.95, window 1", 0, false, false, 0.95f, 1, false, false, NONE),

            // Po jednym oknie awarii reguły „sprawny” nie zatrzymują skanu
            new Case("after 1 fault, healthy + rotation, conf 0.95", 1, false, true, 0.95f, 2, true, false, NONE),
            new Case("after 1 fault, healthy + rotation, conf 0.80", 1, false, true, 0.80f, 3, false, true, NONE),
            new Case("after 1 fault (window 0), 3 healthy windows after it", 1, false, false, 0.95f, 4, false, false, NONE),
            new Case("after 1 fault (window 0), rotation on window 4", 1, false, true, 0.99f, 5, false, false, NONE),
            new Case("current window is the first fault", 1, true, true, 0.90f, 1, false, false, NONE),

            // Potwierdzona awaria (>= 2 okna)
            new Case("2 fault windows -> fault confirmed", 2, true, false, 0.90f, 2, true, false, FAULT),
            new Case("2 fault windows, healthy current window", 2, false, true, 0.95f, 3, true, true, FAULT),

            // 3 kolejne sprawne okna bez awarii -> stop
            new Case("no faults, 3 healthy windows, conf 0.75", 0, false, false, 0.75f, 3, false, false, CONSENSUS),
            new Case("no faults, 3 healthy windows, conf 0.70 (boundary)", 0, false, false, 0.70f, 3, false, false, CONSENSUS),
            new Case("no faults, 3 healthy windows, conf 0.69 (boundary)", 0, false, false, 0.69f, 3, false, false, NONE),
            new Case("no faults, only 2 windows so far", 0, false, false, 0.95f, 2, false, false, NONE),
            new Case("no faults, rotation, conf 0.79, 3 healthy windows -> consensus", 0, false, true, 0.79f, 3, false, false, CONSENSUS),
    };

    @Test
    public void testEarlyStopTable() {
        for (Case c : CASES) {
            MainViewModel.EarlyStopReason actual = MainViewModel.evaluateEarlyStop(
                    c.faultWindowCount, c.isFaultWindow, c.hasRotation, c.confidence,
                    c.windowCount, c.prev1Anomaly, c.prev2Anomaly);
            assertEquals(c.name, c.expected, actual);
        }
    }
}
