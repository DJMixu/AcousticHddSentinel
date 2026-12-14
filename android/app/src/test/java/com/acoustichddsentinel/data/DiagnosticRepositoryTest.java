package com.acoustichddsentinel.data;

import org.junit.Test;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

/**
 * Testy jednostkowe bezpiecznego zamykania DiagnosticRepository (H8).
 */
public class DiagnosticRepositoryTest {

    @Test
    public void testCloseShutsDownExecutorIsIdempotentAndIgnoresSubsequentCalls() throws InterruptedException {
        ExecutorService executor = Executors.newSingleThreadExecutor();
        DiagnosticRepository repo = new DiagnosticRepository(null, null, executor, null);

        assertFalse("Nowe repozytorium nie może być zamknięte", repo.isClosed());

        repo.close();

        assertTrue("Repozytorium musi być oznaczone jako zamknięte po close()", repo.isClosed());
        assertTrue("ExecutorService musi zostać zamknięty w close()", executor.isShutdown());
        assertTrue("ExecutorService powinien szybko zakończyć zadania porządkowe",
                executor.awaitTermination(2, TimeUnit.SECONDS));

        // Idempotentność wielokrotnego wywołania close()
        repo.close();
        assertTrue(repo.isClosed());

        // Kolejne operacje po close() muszą być bezpiecznie ignorowane bez RejectedExecutionException / NPE
        AtomicBoolean callbackInvoked = new AtomicBoolean(false);
        repo.insert(new DiagnosticModel("HDD", 1L, false, null, "normal", 0.9f), id -> callbackInvoked.set(true));
        repo.getAll(list -> callbackInvoked.set(true));
        repo.deleteById(1L, success -> callbackInvoked.set(true));
        repo.clearAll(success -> callbackInvoked.set(true));

        assertFalse("Callbacki po close() nie mogą zostać wywołane", callbackInvoked.get());
    }
}
