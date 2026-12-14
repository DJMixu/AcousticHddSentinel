package com.acoustichddsentinel.audio;

import android.media.AudioAttributes;
import android.media.MediaPlayer;
import android.util.Log;

import androidx.annotation.Nullable;

import java.io.File;
import java.io.IOException;

/**
 * Bezpieczny pomocnik odtwarzania nagrań audio diagnostyki HDD (android.media.MediaPlayer).
 * Zapewnia:
 * 1. Prawidłowy cykl życia odtwarzacza (start, stop, zwolnienie zasobów w onDestroy/onPause).
 * 2. Odporność na wyścig podczas asynchronicznego prepareAsync() dzięki fladze isPreparing i tokenowi sesji.
 * 3. Unikanie wycieków AudioFlinger / pamięci natywnej Androida.
 * 4. Płynne przełączanie między próbkami w liście historii.
 */
public class AudioPlaybackHelper {

    private static final String TAG = "AudioPlaybackHelper";

    public interface PlaybackEventListener {
        void onPlaybackStarted(String filePath);
        void onPlaybackStopped(String filePath);
        void onPlaybackCompleted(String filePath);
        void onPlaybackError(String filePath, String errorMessage);
    }

    private MediaPlayer mediaPlayer;
    private String currentPlayingPath = null;
    private PlaybackEventListener currentListener = null;
    private boolean isPreparing = false;
    private long sessionToken = 0L;

    public AudioPlaybackHelper() {
    }

    /**
     * Odtwarza plik WAV/audio wskazany przez filePath.
     * Jeśli inny plik był odtwarzany lub przygotowywany, zostaje on najpierw zatrzymany.
     * Jeśli ten sam plik jest w trakcie odtwarzania lub przygotowywania (prepareAsync), zostaje zatrzymany (toggle).
     */
    public synchronized void togglePlayback(String filePath, PlaybackEventListener listener) {
        if (filePath == null || filePath.trim().isEmpty()) {
            if (listener != null) {
                listener.onPlaybackError(filePath, "Brak ścieżki pliku audio.");
            }
            return;
        }

        File file = new File(filePath);
        if (!file.exists() || file.length() == 0) {
            if (listener != null) {
                listener.onPlaybackError(filePath, "Plik nagrania nie istnieje lub jest pusty.");
            }
            return;
        }

        if ((isPlaying() || isPreparing) && filePath.equals(currentPlayingPath)) {
            // Ten sam plik (odtwarzany lub w trakcie prepareAsync) - zatrzymujemy
            stop();
            return;
        }

        // Zatrzymujemy ewentualne poprzednie odtwarzanie (podbija sessionToken)
        stop();

        final long myToken = ++sessionToken;
        this.currentPlayingPath = filePath;
        this.currentListener = listener;
        this.isPreparing = true;

        try {
            final MediaPlayer mpInstance = new MediaPlayer();
            this.mediaPlayer = mpInstance;
            AudioAttributes.Builder attrBuilder = new AudioAttributes.Builder();
            attrBuilder.setContentType(AudioAttributes.CONTENT_TYPE_SPEECH);
            attrBuilder.setUsage(AudioAttributes.USAGE_MEDIA);
            AudioAttributes audioAttributes = attrBuilder.build();
            if (audioAttributes != null) {
                mpInstance.setAudioAttributes(audioAttributes);
            }

            mpInstance.setDataSource(file.getAbsolutePath());

            mpInstance.setOnPreparedListener(mp -> handlePrepared(mp, myToken));
            mpInstance.setOnCompletionListener(mp -> handleCompletion(mp, myToken));
            mpInstance.setOnErrorListener((mp, what, extra) -> handlePlayerError(mp, myToken, what, extra));

            mpInstance.prepareAsync();

        } catch (IOException | IllegalStateException e) {
            Log.e(TAG, "Błąd konfiguracji MediaPlayer dla: " + filePath, e);
            handleError("Błąd wejścia/wyjścia podczas wczytywania audio: " + e.getMessage());
        }
    }

    synchronized void handlePrepared(MediaPlayer mp, long token) {
        if (token != sessionToken || mediaPlayer != mp) {
            // Spóźniony callback z unieważnionej sesji - nie dotykaj nowego odtwarzacza
            if (mp != null && mp != mediaPlayer) {
                try {
                    mp.release();
                } catch (Exception ignored) {
                }
            }
            return;
        }
        isPreparing = false;
        String startedPath = currentPlayingPath;
        PlaybackEventListener cb = currentListener;
        try {
            mp.start();
            if (cb != null) {
                cb.onPlaybackStarted(startedPath);
            }
        } catch (IllegalStateException e) {
            Log.e(TAG, "Błąd startu odtwarzacza: " + e.getMessage(), e);
            handleError("Nie można uruchomić odtwarzania.");
        }
    }

    synchronized void handleCompletion(MediaPlayer mp, long token) {
        if (token != sessionToken || mediaPlayer != mp) {
            return;
        }
        String finishedPath = currentPlayingPath;
        PlaybackEventListener cb = currentListener;
        cleanupPlayer();
        if (cb != null) {
            cb.onPlaybackCompleted(finishedPath);
        }
    }

    synchronized boolean handlePlayerError(MediaPlayer mp, long token, int what, int extra) {
        if (token != sessionToken || mediaPlayer != mp) {
            return true;
        }
        Log.e(TAG, "MediaPlayer błąd: what=" + what + ", extra=" + extra);
        handleError("Błąd dekodera audio (" + what + ", " + extra + ")");
        return true;
    }

    private synchronized void handleError(String errorMessage) {
        String failedPath = currentPlayingPath;
        PlaybackEventListener cb = currentListener;
        cleanupPlayer();
        if (cb != null) {
            cb.onPlaybackError(failedPath, errorMessage);
        }
    }

    /**
     * Zatrzymuje bieżące odtwarzanie lub przygotowywanie (prepareAsync) i powiadamia listener.
     */
    public synchronized void stop() {
        if (mediaPlayer != null || isPreparing) {
            String stoppedPath = currentPlayingPath;
            PlaybackEventListener cb = currentListener;
            cleanupPlayer();
            if (cb != null && stoppedPath != null) {
                cb.onPlaybackStopped(stoppedPath);
            }
        }
    }

    /**
     * Zwraca true jeśli odtwarzacz jest w trakcie asynchronicznego przygotowywania (prepareAsync).
     */
    public synchronized boolean isPreparing() {
        return isPreparing;
    }

    /**
     * Zwraca bieżący token sesji odtwarzacza (użyteczny w diagnostyce i testach).
     */
    synchronized long getSessionToken() {
        return sessionToken;
    }

    /**
     * Zwraca true jeśli odtwarzacz jest aktualnie aktywny i odtwarza dźwięk.
     */
    public synchronized boolean isPlaying() {
        if (mediaPlayer == null) {
            return false;
        }
        try {
            return mediaPlayer.isPlaying();
        } catch (IllegalStateException e) {
            return false;
        }
    }

    /**
     * Sprawdza czy dany plik jest aktualnie odtwarzany lub przygotowywany do odtwarzania.
     */
    public synchronized boolean isPlaying(String filePath) {
        return (isPlaying() || isPreparing) && filePath != null && filePath.equals(currentPlayingPath);
    }

    @Nullable
    public synchronized String getCurrentPlayingPath() {
        return currentPlayingPath;
    }

    private synchronized void cleanupPlayer() {
        sessionToken++;
        isPreparing = false;
        if (mediaPlayer != null) {
            try {
                if (mediaPlayer.isPlaying()) {
                    mediaPlayer.stop();
                }
            } catch (Exception ignored) {
            }
            try {
                mediaPlayer.reset();
                mediaPlayer.release();
            } catch (Exception ignored) {
            }
            mediaPlayer = null;
        }
        currentPlayingPath = null;
        currentListener = null;
    }

    /**
     * Całkowite zwolnienie zasobów MediaPlayer. Należy wywołać w onDestroy / onStop aktywności.
     */
    public synchronized void release() {
        cleanupPlayer();
    }
}
