package com.acoustichddsentinel.ui;

import org.junit.Test;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

/**
 * Reguła MainViewModel.isAmbientOodWindow: flagi strażnika liczą się jako OOD tylko,
 * gdy weto przesunęło masę do klasy normal; bramka ciszy zawsze.
 * Lustro w Pythonie: tests/test_ood_window_rule.py.
 */
public class MainViewModelOodWindowTest {

    private static final float[] STALL_BEEP = {0.90f, 0.03f, 0.05f, 0.02f};

    @Test
    public void coilWhineFlagWithoutVetoIsNotOod() {
        // Czysty ton stall beep oznaczony jako coil whine, ale strażnik nie zmienił prawdopodobieństw.
        assertFalse(MainViewModel.isAmbientOodWindow(true, false, STALL_BEEP, STALL_BEEP.clone()));
    }

    @Test
    public void flagWithVetoMovingMassToNormalIsOod() {
        float[] san = {0.0f, 0.0f, 1.0f, 0.0f};
        assertTrue(MainViewModel.isAmbientOodWindow(true, false, STALL_BEEP, san));
    }

    @Test
    public void partialVetoIsOod() {
        float[] san = {0.45f, 0.03f, 0.50f, 0.02f};
        assertTrue(MainViewModel.isAmbientOodWindow(true, false, STALL_BEEP, san));
    }

    @Test
    public void massShiftWithoutFlagIsNotOod() {
        // Np. weto clippingu: masa przesunięta, ale brak flagi ambient (wentylator/ruch/coil/metronom).
        float[] san = {0.0f, 0.0f, 1.0f, 0.0f};
        assertFalse(MainViewModel.isAmbientOodWindow(false, false, STALL_BEEP, san));
    }

    @Test
    public void tinyNumericDriftBelowEpsilonIsNotOod() {
        float[] san = STALL_BEEP.clone();
        san[2] += 5e-7f;
        assertFalse(MainViewModel.isAmbientOodWindow(true, false, STALL_BEEP, san));
    }

    @Test
    public void massMovedAwayFromNormalIsNotOod() {
        float[] raw = {0.10f, 0.10f, 0.70f, 0.10f};
        float[] san = {0.20f, 0.10f, 0.60f, 0.10f};
        assertFalse(MainViewModel.isAmbientOodWindow(true, false, raw, san));
    }

    @Test
    public void silenceGateAlwaysOod() {
        float[] normal = {0.0f, 0.0f, 1.0f, 0.0f};
        assertTrue(MainViewModel.isAmbientOodWindow(false, true, normal, normal.clone()));
        assertTrue(MainViewModel.isAmbientOodWindow(false, true, STALL_BEEP, normal));
    }

    @Test
    public void nullOrShortArraysAreNotOod() {
        assertFalse(MainViewModel.isAmbientOodWindow(true, false, null, STALL_BEEP));
        assertFalse(MainViewModel.isAmbientOodWindow(true, false, STALL_BEEP, new float[]{1f}));
    }
}
