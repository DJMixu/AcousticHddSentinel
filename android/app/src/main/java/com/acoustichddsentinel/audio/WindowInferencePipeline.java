package com.acoustichddsentinel.audio;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Przekazanie okien z wątku nagrywania do jednego wątku inferencji (TODO 2026-12-21).
 *
 * Wątek nagrywania tylko zleca okna ({@link #submit}) i nigdy nie czeka na model (modelLock, ładowanie),
 * więc bufor AudioRecord nie przepełnia się w trakcie inferencji. Okna są oceniane po kolei; po decyzji
 * o wczesnym zatrzymaniu kolejne zlecone okna są pomijane i nie trafiają do listy ocenionych.
 */
public final class WindowInferencePipeline {

    /** Ocena jednego okna; zwraca true, gdy sesję należy zakończyć (wczesne zatrzymanie). */
    public interface WindowEvaluator {
        boolean evaluate(int windowIndex, AudioChunk chunk);
    }

    private final WindowEvaluator evaluator;
    private final ExecutorService executor;
    private final AtomicBoolean stopRequested = new AtomicBoolean(false);
    private final AtomicBoolean cancelled = new AtomicBoolean(false);
    private final List<AudioChunk> evaluated = Collections.synchronizedList(new ArrayList<>());

    public WindowInferencePipeline(WindowEvaluator evaluator, String threadName) {
        this.evaluator = evaluator;
        this.executor = Executors.newSingleThreadExecutor(r -> {
            Thread t = new Thread(r, threadName);
            t.setDaemon(true);
            return t;
        });
    }

    /** Zleca okno do oceny. Zwraca false (bez zlecenia), gdy sesja ma się już zakończyć. */
    public boolean submit(int windowIndex, AudioChunk chunk) {
        if (stopRequested.get() || cancelled.get()) {
            return false;
        }
        executor.execute(() -> {
            if (stopRequested.get() || cancelled.get()) {
                return;
            }
            boolean stop;
            try {
                stop = evaluator.evaluate(windowIndex, chunk);
            } catch (RuntimeException e) {
                // Błąd jednego okna nie zatrzymuje kolejki (MainViewModel liczy okna z wyjątkiem osobno).
                stop = false;
            }
            evaluated.add(chunk);
            if (stop) {
                stopRequested.set(true);
            }
        });
        return true;
    }

    /** True, gdy ocena któregoś okna zażądała zakończenia sesji. */
    public boolean isStopRequested() {
        return stopRequested.get();
    }

    /** Anuluje sesję: okna jeszcze nieocenione zostaną pominięte. */
    public void cancel() {
        cancelled.set(true);
    }

    /**
     * Czeka na ocenę zleconych okien i zamyka wątek. Zwraca kopię ocenionych okien w kolejności oceny.
     * Przy przekroczeniu limitu czasu pozostałe okna są pomijane (wątek dostaje interrupt).
     */
    public List<AudioChunk> finish(long timeoutMs) {
        executor.shutdown();
        try {
            if (!executor.awaitTermination(timeoutMs, TimeUnit.MILLISECONDS)) {
                cancelled.set(true);
                executor.shutdownNow();
            }
        } catch (InterruptedException e) {
            cancelled.set(true);
            executor.shutdownNow();
            Thread.currentThread().interrupt();
        }
        synchronized (evaluated) {
            return new ArrayList<>(evaluated);
        }
    }
}
