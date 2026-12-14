package com.acoustichddsentinel.audio;

import org.junit.After;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

/**
 * Testy jednostkowe AudioPlaybackHelper weryfikujące:
 * 1. Prawidłowy stan początkowy (brak odtwarzania, null path).
 * 2. Zabezpieczenie przed brakującym plikiem i null / empty path.
 * 3. Zabezpieczenie przed pustym plikiem (0 bajtów).
 * 4. Prawidłową obsługę metod stop() i release() bez wycieków pamięci.
 */
public class AudioPlaybackHelperTest {

    @Rule
    public TemporaryFolder tempFolder = new TemporaryFolder();

    private AudioPlaybackHelper playbackHelper;

    @Before
    public void setUp() {
        playbackHelper = new AudioPlaybackHelper();
    }

    @After
    public void tearDown() {
        if (playbackHelper != null) {
            playbackHelper.release();
        }
    }

    @Test
    public void testInitialStateIsIdle() {
        assertFalse("Nowy helper nie może odtwarzać dźwięku", playbackHelper.isPlaying());
        assertNull("Ścieżka początkowa musi być null", playbackHelper.getCurrentPlayingPath());
        assertFalse("Sprawdzenie dowolnej ścieżki w stanie idle musi dać false",
                playbackHelper.isPlaying("/tmp/test.wav"));
    }

    @Test
    public void testNullOrEmptyPathReportsError() {
        AtomicBoolean errorCalled = new AtomicBoolean(false);
        AtomicReference<String> errorMsg = new AtomicReference<>();

        AudioPlaybackHelper.PlaybackEventListener listener = new AudioPlaybackHelper.PlaybackEventListener() {
            @Override
            public void onPlaybackStarted(String filePath) {}

            @Override
            public void onPlaybackStopped(String filePath) {}

            @Override
            public void onPlaybackCompleted(String filePath) {}

            @Override
            public void onPlaybackError(String filePath, String errorMessage) {
                errorCalled.set(true);
                errorMsg.set(errorMessage);
            }
        };

        playbackHelper.togglePlayback(null, listener);
        assertTrue("Null path musi zgłosić błąd przez listener", errorCalled.get());
        assertNotNull("Komunikat błędu nie może być null", errorMsg.get());

        errorCalled.set(false);
        playbackHelper.togglePlayback("   ", listener);
        assertTrue("Pusta ścieżka musi zgłosić błąd przez listener", errorCalled.get());
    }

    @Test
    public void testNonExistentFileReportsError() {
        AtomicBoolean errorCalled = new AtomicBoolean(false);
        AtomicReference<String> errorMsg = new AtomicReference<>();

        AudioPlaybackHelper.PlaybackEventListener listener = new AudioPlaybackHelper.PlaybackEventListener() {
            @Override
            public void onPlaybackStarted(String filePath) {}

            @Override
            public void onPlaybackStopped(String filePath) {}

            @Override
            public void onPlaybackCompleted(String filePath) {}

            @Override
            public void onPlaybackError(String filePath, String errorMessage) {
                errorCalled.set(true);
                errorMsg.set(errorMessage);
            }
        };

        String nonExistent = new File(tempFolder.getRoot(), "missing_rec.wav").getAbsolutePath();
        playbackHelper.togglePlayback(nonExistent, listener);

        assertTrue("Nieistniejący plik musi wywołać onPlaybackError", errorCalled.get());
        assertTrue("Komunikat błędu musi informować o braku pliku",
                errorMsg.get().contains("nie istnieje"));
    }

    @Test
    public void testZeroByteFileReportsError() throws IOException {
        File emptyFile = tempFolder.newFile("empty_recording.wav");
        assertEquals("Rozmiar pliku testowego musi wynosić 0", 0, emptyFile.length());

        AtomicBoolean errorCalled = new AtomicBoolean(false);
        AudioPlaybackHelper.PlaybackEventListener listener = new AudioPlaybackHelper.PlaybackEventListener() {
            @Override
            public void onPlaybackStarted(String filePath) {}

            @Override
            public void onPlaybackStopped(String filePath) {}

            @Override
            public void onPlaybackCompleted(String filePath) {}

            @Override
            public void onPlaybackError(String filePath, String errorMessage) {
                errorCalled.set(true);
            }
        };

        playbackHelper.togglePlayback(emptyFile.getAbsolutePath(), listener);
        assertTrue("Plik o zerowej długości musi wywołać błąd", errorCalled.get());
        assertFalse("Helper nie może odtwarzać pustego pliku", playbackHelper.isPlaying());
    }

    @Test
    public void testStopAndReleaseWhenIdleDoNotThrow() {
        // Wielokrotne wywołania stop i release nie mogą rzucać wyjątków
        playbackHelper.stop();
        playbackHelper.stop();
        playbackHelper.release();
        playbackHelper.release();

        assertFalse(playbackHelper.isPlaying());
        assertFalse(playbackHelper.isPreparing());
        assertNull(playbackHelper.getCurrentPlayingPath());
    }

    @Test
    public void testTogglePlaybackWhilePreparingStopsCleanly() throws IOException {
        File sampleFile = tempFolder.newFile("sample.wav");
        try (FileOutputStream fos = new FileOutputStream(sampleFile)) {
            fos.write(new byte[64]);
        }

        AtomicReference<String> stoppedPath = new AtomicReference<>();
        AudioPlaybackHelper.PlaybackEventListener listener = new AudioPlaybackHelper.PlaybackEventListener() {
            @Override
            public void onPlaybackStarted(String filePath) {}

            @Override
            public void onPlaybackStopped(String filePath) {
                stoppedPath.set(filePath);
            }

            @Override
            public void onPlaybackCompleted(String filePath) {}

            @Override
            public void onPlaybackError(String filePath, String errorMessage) {}
        };

        String path = sampleFile.getAbsolutePath();
        playbackHelper.togglePlayback(path, listener);
        assertTrue("Po togglePlayback helper musi być w stanie isPreparing()", playbackHelper.isPreparing());
        assertTrue("isPlaying(path) musi być true podczas przygotowania tej samej ścieżki", playbackHelper.isPlaying(path));
        assertEquals(path, playbackHelper.getCurrentPlayingPath());

        // Dwuklik tej samej ścieżki w trakcie prepareAsync musi zatrzymać sesję
        playbackHelper.togglePlayback(path, listener);
        assertFalse("Po drugim kliknięciu isPreparing() musi być false", playbackHelper.isPreparing());
        assertNull("Ścieżka musi zostać wyczyszczona po stop()", playbackHelper.getCurrentPlayingPath());
        assertEquals("onPlaybackStopped musi zostać wywołane dla zatrzymanej ścieżki", path, stoppedPath.get());
    }

    @Test
    public void testStaleSessionCallbacksAreIgnored() throws IOException {
        File file1 = tempFolder.newFile("rec1.wav");
        File file2 = tempFolder.newFile("rec2.wav");
        try (FileOutputStream fos1 = new FileOutputStream(file1);
             FileOutputStream fos2 = new FileOutputStream(file2)) {
            fos1.write(new byte[64]);
            fos2.write(new byte[64]);
        }

        AtomicBoolean staleCallbackHit = new AtomicBoolean(false);
        AudioPlaybackHelper.PlaybackEventListener listener1 = new AudioPlaybackHelper.PlaybackEventListener() {
            @Override
            public void onPlaybackStarted(String filePath) { staleCallbackHit.set(true); }

            @Override
            public void onPlaybackStopped(String filePath) {}

            @Override
            public void onPlaybackCompleted(String filePath) { staleCallbackHit.set(true); }

            @Override
            public void onPlaybackError(String filePath, String errorMessage) { staleCallbackHit.set(true); }
        };

        AtomicBoolean listener2Error = new AtomicBoolean(false);
        AudioPlaybackHelper.PlaybackEventListener listener2 = new AudioPlaybackHelper.PlaybackEventListener() {
            @Override
            public void onPlaybackStarted(String filePath) {}

            @Override
            public void onPlaybackStopped(String filePath) {}

            @Override
            public void onPlaybackCompleted(String filePath) {}

            @Override
            public void onPlaybackError(String filePath, String errorMessage) { listener2Error.set(true); }
        };

        playbackHelper.togglePlayback(file1.getAbsolutePath(), listener1);
        long oldToken = playbackHelper.getSessionToken();

        // Przełączenie na drugi plik unieważnia token pierwszego odtwarzacza
        playbackHelper.togglePlayback(file2.getAbsolutePath(), listener2);
        long newToken = playbackHelper.getSessionToken();
        assertTrue("Nowa sesja musi otrzymać wyższy token", newToken > oldToken);

        // Spóźnione callbacki z pierwszej sesji nie mogą uszkodzić ani zatrzymać drugiej sesji
        playbackHelper.handlePrepared(null, oldToken);
        playbackHelper.handleCompletion(null, oldToken);
        playbackHelper.handlePlayerError(null, oldToken, 1, 0);

        assertFalse("Spóźnione callbacki starej sesji muszą być zignorowane", staleCallbackHit.get());
        assertFalse("Spóźniony błąd starej sesji nie może trafić do nowej sesji", listener2Error.get());
        assertTrue("Nowa sesja musi pozostać w stanie isPreparing()", playbackHelper.isPreparing());
        assertEquals(file2.getAbsolutePath(), playbackHelper.getCurrentPlayingPath());
    }
}
