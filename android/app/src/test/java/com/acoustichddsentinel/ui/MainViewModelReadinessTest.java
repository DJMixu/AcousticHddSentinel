package com.acoustichddsentinel.ui;

import org.junit.Test;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

/**
 * Start skanu przy niegotowym modelu (zamiast 9 s skanu i „Brak danych”) oraz komunikat
 * o nieudanym zapisie historii (Toast, nie stan ERROR zastępujący kartę werdyktu).
 */
public class MainViewModelReadinessTest {

    @Test
    public void readyModelAllowsStart() {
        assertNull(MainViewModel.modelNotReadyMessage(null));
    }

    @Test
    public void loadingModelBlocksStartWithRetryHint() {
        String msg = MainViewModel.modelNotReadyMessage(MainViewModel.MODEL_LOADING);
        assertNotNull(msg);
        assertTrue(msg.contains("ładowany"));
    }

    @Test
    public void loadErrorIsShownVerbatim() {
        String err = "Błąd ładowania modelu ONNX: brak assetu";
        assertEquals(err, MainViewModel.modelNotReadyMessage(err));
    }

    @Test
    public void historySaveFailureNamesVerdict() {
        assertTrue(MainViewModel.historySaveFailedMessage("clicking").contains("(clicking)"));
    }
}
