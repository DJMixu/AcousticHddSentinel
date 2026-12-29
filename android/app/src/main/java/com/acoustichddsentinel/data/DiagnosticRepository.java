package com.acoustichddsentinel.data;

import android.content.Context;
import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;

import com.acoustichddsentinel.audio.SessionExporter;
import com.acoustichddsentinel.audio.WavAudioSaver;
import com.acoustichddsentinel.dsp.SpectrogramImageSaver;

import java.io.Closeable;
import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Repozytorium trwałych danych diagnostycznych (Repository Pattern).
 * Zapewnia asynchroniczną i bezpieczną wielowątkowo obsługę bazy SQLite z powiadamianiem wątku głównego UI.
 * Obsługuje wzbogacony model diagnostyczny (schemat v2) wraz z czyszczeniem powiązanych plików
 * spektrogramów PNG oraz archiwalnych nagrań audio WAV oraz bezpieczne zamykanie zasobów (close()).
 */
public class DiagnosticRepository implements Closeable {

    private static final String TAG = "DiagnosticRepository";

    public interface RepositoryCallback<T> {
        void onComplete(T result);
    }

    private final Context context;
    private final DiagnosticDbHelper dbHelper;
    private final ExecutorService executorService;
    private final Handler mainThreadHandler;
    private final AtomicBoolean isClosed = new AtomicBoolean(false);

    public DiagnosticRepository(Context context) {
        this(
                context.getApplicationContext(),
                new DiagnosticDbHelper(context.getApplicationContext()),
                Executors.newSingleThreadExecutor(),
                new Handler(Looper.getMainLooper())
        );
    }

    DiagnosticRepository(Context context,
                         DiagnosticDbHelper dbHelper,
                         ExecutorService executorService,
                         Handler mainThreadHandler) {
        this.context = context;
        this.dbHelper = dbHelper;
        this.executorService = executorService;
        this.mainThreadHandler = mainThreadHandler;
    }

    /**
     * Wstawia nowy wynik diagnozy do bazy danych z zapisem wszystkich parametrów telemetrycznych.
     * Przy błędzie SQLite lub odrzuceniu wiersza przez bazę callback otrzymuje {@code -1}.
     */
    public void insert(DiagnosticModel model, RepositoryCallback<Long> callback) {
        if (isClosed.get() || executorService.isShutdown()) {
            return;
        }
        try {
            executorService.execute(() -> {
                if (isClosed.get()) {
                    return;
                }
                long newId = -1L;
                try {
                    SQLiteDatabase db = dbHelper.getWritableDatabase();
                    newId = dbHelper.insertDiagnostic(db, model);
                    if (newId == -1L) {
                        Log.e(TAG, "Nie udało się zapisać wyniku diagnozy (insert zwrócił -1)");
                    }
                } catch (RuntimeException e) {
                    Log.e(TAG, "Błąd SQLite podczas zapisu wyniku diagnozy", e);
                    newId = -1L;
                }
                final long resultId = newId;
                if (!isClosed.get() && callback != null) {
                    postCallback(() -> callback.onComplete(resultId));
                }
            });
        } catch (RejectedExecutionException ignored) {
            // Repozytorium zostało zamknięte w trakcie zlecania zadania
        }
    }

    /**
     * Pobiera całą historię badań posortowaną od najnowszego do najstarszego.
     * Przy błędzie SQLite callback otrzymuje pustą listę.
     */
    public void getAll(RepositoryCallback<List<DiagnosticModel>> callback) {
        if (isClosed.get() || executorService.isShutdown()) {
            return;
        }
        try {
            executorService.execute(() -> {
                if (isClosed.get()) {
                    return;
                }
                List<DiagnosticModel> list;
                try {
                    SQLiteDatabase db = dbHelper.getReadableDatabase();
                    list = dbHelper.getAllDiagnostics(db);
                } catch (RuntimeException e) {
                    Log.e(TAG, "Błąd SQLite podczas odczytu historii badań", e);
                    list = new ArrayList<>();
                }
                final List<DiagnosticModel> result = list;
                if (!isClosed.get() && callback != null) {
                    postCallback(() -> callback.onComplete(result));
                }
            });
        } catch (RejectedExecutionException ignored) {
            // Repozytorium zostało zamknięte w trakcie zlecania zadania
        }
    }

    /**
     * Usuwa pojedynczy wpis z bazy oraz skojarzony plik spektrogramu PNG i nagranie audio WAV.
     * Pliki są usuwane dopiero po skutecznym usunięciu wiersza z bazy.
     */
    public void deleteById(long id, RepositoryCallback<Boolean> callback) {
        if (isClosed.get() || executorService.isShutdown()) {
            return;
        }
        try {
            executorService.execute(() -> {
                if (isClosed.get()) {
                    return;
                }
                boolean success = false;
                try {
                    SQLiteDatabase db = dbHelper.getWritableDatabase();

                    String specPath = null;
                    String audioPath = null;
                    try (Cursor c = db.query(
                            DiagnosticDbHelper.TABLE_DIAGNOSTICS,
                            new String[]{DiagnosticDbHelper.COLUMN_SPECTROGRAM_PATH, DiagnosticDbHelper.COLUMN_AUDIO_PATH},
                            DiagnosticDbHelper.COLUMN_ID + " = ?",
                            new String[]{String.valueOf(id)},
                            null, null, null)) {
                        if (c.moveToFirst()) {
                            if (!c.isNull(0)) {
                                specPath = c.getString(0);
                            }
                            if (!c.isNull(1)) {
                                audioPath = c.getString(1);
                            }
                        }
                    }

                    int deletedRows = db.delete(
                            DiagnosticDbHelper.TABLE_DIAGNOSTICS,
                            DiagnosticDbHelper.COLUMN_ID + " = ?",
                            new String[]{String.valueOf(id)}
                    );
                    success = deletedRows > 0;

                    // Pliki usuwamy dopiero po skutecznym usunięciu wiersza z bazy
                    if (success) {
                        deleteSpectrogramFile(specPath);
                        deleteAudioFile(audioPath);
                    }
                } catch (RuntimeException e) {
                    Log.e(TAG, "Błąd podczas usuwania wpisu diagnozy id=" + id, e);
                    success = false;
                }
                final boolean result = success;
                if (!isClosed.get() && callback != null) {
                    postCallback(() -> callback.onComplete(result));
                }
            });
        } catch (RejectedExecutionException ignored) {
            // Repozytorium zostało zamknięte w trakcie zlecania zadania
        }
    }

    /**
     * Czyści całą historię badań i usuwa pliki spektrogramów oraz nagrań audio.
     * Pliki są usuwane dopiero po skutecznym wyczyszczeniu tabeli.
     */
    public void clearAll(RepositoryCallback<Boolean> callback) {
        if (isClosed.get() || executorService.isShutdown()) {
            return;
        }
        try {
            executorService.execute(() -> {
                if (isClosed.get()) {
                    return;
                }
                boolean success = false;
                try {
                    SQLiteDatabase db = dbHelper.getWritableDatabase();

                    List<String> specPaths = new ArrayList<>();
                    List<String> audioPaths = new ArrayList<>();
                    try (Cursor c = db.query(
                            DiagnosticDbHelper.TABLE_DIAGNOSTICS,
                            new String[]{DiagnosticDbHelper.COLUMN_SPECTROGRAM_PATH, DiagnosticDbHelper.COLUMN_AUDIO_PATH},
                            null, null, null, null, null)) {
                        while (c.moveToNext()) {
                            if (!c.isNull(0)) {
                                specPaths.add(c.getString(0));
                            }
                            if (!c.isNull(1)) {
                                audioPaths.add(c.getString(1));
                            }
                        }
                    }

                    // delete() rzuca wyjątek przy błędzie; dotarcie tutaj oznacza wyczyszczoną tabelę
                    db.delete(DiagnosticDbHelper.TABLE_DIAGNOSTICS, null, null);
                    success = true;

                    for (String specPath : specPaths) {
                        deleteSpectrogramFile(specPath);
                    }
                    for (String audioPath : audioPaths) {
                        deleteAudioFile(audioPath);
                    }
                    // Dodatkowe wyczyszczenie ewentualnych osieroconych plików nagrań
                    WavAudioSaver.deleteAllRecordings(context);
                    SessionExporter.cleanOldExports(new File(context.getCacheDir(), SessionExporter.EXPORT_SUBDIR), null);
                    SpectrogramImageSaver.deleteAll(context);
                } catch (RuntimeException e) {
                    Log.e(TAG, "Błąd podczas czyszczenia historii badań", e);
                }
                final boolean result = success;
                if (!isClosed.get() && callback != null) {
                    postCallback(() -> callback.onComplete(result));
                }
            });
        } catch (RejectedExecutionException ignored) {
            // Repozytorium zostało zamknięte w trakcie zlecania zadania
        }
    }

    private static void deleteSpectrogramFile(String specPath) {
        if (specPath == null || specPath.isEmpty()) {
            return;
        }
        File imgFile = new File(specPath);
        if (imgFile.exists() && !imgFile.delete()) {
            Log.e(TAG, "Nie udało się usunąć pliku spektrogramu: " + specPath);
        }
    }

    private static void deleteAudioFile(String audioPath) {
        if (audioPath == null || audioPath.isEmpty()) {
            return;
        }
        WavAudioSaver.deleteAudioFile(audioPath);
    }

    private void postCallback(Runnable action) {
        if (mainThreadHandler != null) {
            mainThreadHandler.post(action);
        } else {
            action.run();
        }
    }

    /**
     * Idempotentnie zamyka repozytorium: anuluje oczekujące callbacki UI, zleca bezpieczne zamknięcie
     * SQLiteOpenHelper po zakończeniu bieżących zapytań i zamyka ExecutorService.
     */
    @Override
    public void close() {
        if (!isClosed.compareAndSet(false, true)) {
            return;
        }
        if (mainThreadHandler != null) {
            mainThreadHandler.removeCallbacksAndMessages(null);
        }
        try {
            executorService.execute(() -> {
                if (dbHelper != null) {
                    dbHelper.close();
                }
            });
        } catch (RejectedExecutionException e) {
            if (dbHelper != null) {
                dbHelper.close();
            }
        }
        executorService.shutdown();
    }

    public boolean isClosed() {
        return isClosed.get();
    }
}
