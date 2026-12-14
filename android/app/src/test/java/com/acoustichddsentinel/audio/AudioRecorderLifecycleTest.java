package com.acoustichddsentinel.audio;

import org.junit.Test;

import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertTrue;

/**
 * Testy jednostkowe cyklu życia AudioRecorder (C7 i H6):
 * - inicjalizacja AudioRecord poza wątkiem wywołującym (UI),
 * - brak blokowania w startAdaptiveListening() oraz stopRecording(),
 * - brak ponawiania prób po SecurityException (natychmiastowy onError),
 * - czyste anulowanie sesji przez stopRecording() podczas trwającej inicjalizacji.
 */
public class AudioRecorderLifecycleTest {

    @Test
    public void testStartAdaptiveListeningRunsInitOffCallerThreadAndStopIsNonBlocking() throws InterruptedException {
        CountDownLatch initStarted = new CountDownLatch(1);
        CountDownLatch releaseInit = new CountDownLatch(1);
        AtomicReference<String> initThreadName = new AtomicReference<>();

        AudioRecorder recorder = new AudioRecorder((targetSr, channelConfig, audioFormat, rawAudioMode) -> {
            initThreadName.set(Thread.currentThread().getName());
            initStarted.countDown();
            try {
                releaseInit.await(2, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            return null;
        });

        CountDownLatch completed = new CountDownLatch(1);
        String callerThread = Thread.currentThread().getName();
        long startNs = System.nanoTime();
        recorder.startAdaptiveListening(5, new AudioRecorder.AdaptiveStreamCallback() {
            @Override
            public void onProgress(int elapsedMs, int maxMs, float currentRms) {}

            @Override
            public boolean onWindowReady(int windowIndex, AudioChunk chunk) {
                return false;
            }

            @Override
            public void onStreamComplete(List<AudioChunk> evaluatedChunks, float overallRms, boolean stoppedEarly) {
                completed.countDown();
            }

            @Override
            public void onError(String message) {
                completed.countDown();
            }
        });
        long startElapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNs);
        assertTrue("startAdaptiveListening() nie może blokować wątku UI (" + startElapsedMs + " ms)", startElapsedMs < 100);

        assertTrue("Inicjalizator powinien wystartować w wątku tła", initStarted.await(2, TimeUnit.SECONDS));
        assertNotNull("Nazwa wątku inicjalizatora nie może być null", initThreadName.get());
        assertNotEquals("Inicjalizacja AudioRecord musi działać poza wątkiem wywołującym",
                callerThread, initThreadName.get());

        long stopStartNs = System.nanoTime();
        recorder.stopRecording();
        long stopElapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - stopStartNs);
        assertTrue("stopRecording() nie może blokować wątku UI (" + stopElapsedMs + " ms)", stopElapsedMs < 100);
        assertFalse("isRecording() powinno być false po stopRecording()", recorder.isRecording());

        releaseInit.countDown();
        assertTrue("Wątek nagrywający powinien zakończyć się po zwolnieniu inicjalizatora",
                completed.await(2, TimeUnit.SECONDS));
    }

    @Test
    public void testSecurityExceptionDoesNotRetryAndReportsErrorImmediately() throws InterruptedException {
        AtomicInteger initAttempts = new AtomicInteger(0);
        AtomicReference<String> errorMsg = new AtomicReference<>();
        CountDownLatch errorLatch = new CountDownLatch(1);

        AudioRecorder recorder = new AudioRecorder((targetSr, channelConfig, audioFormat, rawAudioMode) -> {
            initAttempts.incrementAndGet();
            throw new SecurityException("RECORD_AUDIO permission denied");
        });

        recorder.startAdaptiveListening(5, new AudioRecorder.AdaptiveStreamCallback() {
            @Override
            public void onProgress(int elapsedMs, int maxMs, float currentRms) {}

            @Override
            public boolean onWindowReady(int windowIndex, AudioChunk chunk) {
                return false;
            }

            @Override
            public void onStreamComplete(List<AudioChunk> evaluatedChunks, float overallRms, boolean stoppedEarly) {}

            @Override
            public void onError(String message) {
                errorMsg.set(message);
                errorLatch.countDown();
            }
        });

        assertTrue("onError powinien zostać wywołany po SecurityException", errorLatch.await(2, TimeUnit.SECONDS));
        assertEquals("SecurityException nie może być ponawiany (dokładnie 1 próba)", 1, initAttempts.get());
        assertNotNull(errorMsg.get());
        assertTrue("Komunikat błędu powinien wskazywać brak uprawnienia RECORD_AUDIO",
                errorMsg.get().contains("RECORD_AUDIO"));
        assertFalse("isRecording() musi być false po SecurityException", recorder.isRecording());
    }

    @Test
    public void testStopRecordingDuringInitCancelsWithoutError() throws InterruptedException {
        CountDownLatch initEntered = new CountDownLatch(1);
        CountDownLatch allowInitReturn = new CountDownLatch(1);
        CountDownLatch streamCompleted = new CountDownLatch(1);
        AtomicBoolean errorCalled = new AtomicBoolean(false);

        AudioRecorder recorder = new AudioRecorder((targetSr, channelConfig, audioFormat, rawAudioMode) -> {
            initEntered.countDown();
            try {
                allowInitReturn.await(2, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            return null;
        });

        recorder.startAdaptiveListening(5, new AudioRecorder.AdaptiveStreamCallback() {
            @Override
            public void onProgress(int elapsedMs, int maxMs, float currentRms) {}

            @Override
            public boolean onWindowReady(int windowIndex, AudioChunk chunk) {
                return false;
            }

            @Override
            public void onStreamComplete(List<AudioChunk> evaluatedChunks, float overallRms, boolean stoppedEarly) {
                streamCompleted.countDown();
            }

            @Override
            public void onError(String message) {
                errorCalled.set(true);
                streamCompleted.countDown();
            }
        });

        assertTrue(initEntered.await(2, TimeUnit.SECONDS));
        recorder.stopRecording();
        allowInitReturn.countDown();

        assertTrue("Sesja zatrzymana podczas inicjalizacji powinna zakończyć się przez onStreamComplete",
                streamCompleted.await(2, TimeUnit.SECONDS));
        assertFalse("onError nie powinien być wywołany dla sesji zatrzymanej podczas inicjalizacji",
                errorCalled.get());
    }
}
