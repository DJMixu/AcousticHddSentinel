package com.acoustichddsentinel.data;

import android.content.Context;
import android.database.Cursor;
import android.database.sqlite.SQLiteDatabase;
import android.os.Handler;
import android.os.Looper;

import com.acoustichddsentinel.audio.WavAudioSaver;

import java.io.Closeable;
import java.io.File;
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
                SQLiteDatabase db = dbHelper.getWritableDatabase();
                long newId = dbHelper.insertDiagnostic(db, model);
                if (!isClosed.get() && callback != null) {
                    postCallback(() -> callback.onComplete(newId));
                }
            });
        } catch (RejectedExecutionException ignored) {
            // Repozytorium zostało zamknięte w trakcie zlecania zadania
        }
    }

    /**
     * Pobiera całą historię badań posortowaną od najnowszego do najstarszego.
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
                SQLiteDatabase db = dbHelper.getReadableDatabase();
                List<DiagnosticModel> list = dbHelper.getAllDiagnostics(db);
                if (!isClosed.get() && callback != null) {
                    postCallback(() -> callback.onComplete(list));
                }
            });
        } catch (RejectedExecutionException ignored) {
            // Repozytorium zostało zamknięte w trakcie zlecania zadania
        }
    }

    /**
     * Usuwa pojedynczy wpis z bazy oraz skojarzony plik spektrogramu PNG i nagranie audio WAV.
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
                        specPath = c.getString(0);
                        if (!c.isNull(1)) {
                            audioPath = c.getString(1);
                        }
                    }
                }

                // Usunięcie powiązanego pliku spektrogramu PNG
                if (specPath != null && !specPath.isEmpty()) {
                    File imgFile = new File(specPath);
                    if (imgFile.exists()) {
                        imgFile.delete();
                    }
                }

                // Usunięcie powiązanego nagrania audio WAV
                if (audioPath != null && !audioPath.isEmpty()) {
                    WavAudioSaver.deleteAudioFile(audioPath);
                }

                int deletedRows = db.delete(
                        DiagnosticDbHelper.TABLE_DIAGNOSTICS,
                        DiagnosticDbHelper.COLUMN_ID + " = ?",
                        new String[]{String.valueOf(id)}
                );

                boolean success = deletedRows > 0;
                if (!isClosed.get() && callback != null) {
                    postCallback(() -> callback.onComplete(success));
                }
            });
        } catch (RejectedExecutionException ignored) {
            // Repozytorium zostało zamknięte w trakcie zlecania zadania
        }
    }

    /**
     * Czyści całą historię badań i usuwa pliki spektrogramów oraz nagrań audio.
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
                SQLiteDatabase db = dbHelper.getWritableDatabase();

                try (Cursor c = db.query(
                        DiagnosticDbHelper.TABLE_DIAGNOSTICS,
                        new String[]{DiagnosticDbHelper.COLUMN_SPECTROGRAM_PATH, DiagnosticDbHelper.COLUMN_AUDIO_PATH},
                        null, null, null, null, null)) {
                    while (c.moveToNext()) {
                        String specPath = c.getString(0);
                        if (specPath != null && !specPath.isEmpty()) {
                            File imgFile = new File(specPath);
                            if (imgFile.exists()) {
                                imgFile.delete();
                            }
                        }
                        if (!c.isNull(1)) {
                            String audioPath = c.getString(1);
                            if (audioPath != null && !audioPath.isEmpty()) {
                                WavAudioSaver.deleteAudioFile(audioPath);
                            }
                        }
                    }
                }

                // Dodatkowe wyczyszczenie ewentualnych osieroconych plików nagrań
                WavAudioSaver.deleteAllRecordings(context);

                int deletedRows = db.delete(DiagnosticDbHelper.TABLE_DIAGNOSTICS, null, null);
                boolean success = deletedRows >= 0;
                if (!isClosed.get() && callback != null) {
                    postCallback(() -> callback.onComplete(success));
                }
            });
        } catch (RejectedExecutionException ignored) {
            // Repozytorium zostało zamknięte w trakcie zlecania zadania
        }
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
