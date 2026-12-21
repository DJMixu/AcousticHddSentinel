package com.acoustichddsentinel.ui;

import org.junit.Test;

import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

/** Testy bramki sesji (TODO: UI zawiesza się po anulowaniu — spóźniony postValue nadpisuje IDLE). */
public class SessionGateTest {

    @Test
    public void staleSessionActionIsDroppedAfterInvalidate() {
        SessionGate gate = new SessionGate();
        long id = gate.begin();
        assertTrue(gate.isCurrent(id));
        AtomicReference<String> state = new AtomicReference<>("RECORDING");

        gate.invalidate(() -> state.set("IDLE"));

        assertFalse(gate.isCurrent(id));
        assertFalse(gate.runIfCurrent(id, () -> state.set("PROCESSING")));
        assertEquals("IDLE", state.get());
    }

    @Test
    public void newSessionInvalidatesPrevious() {
        SessionGate gate = new SessionGate();
        long first = gate.begin();
        long second = gate.begin();
        assertFalse(gate.isCurrent(first));
        assertTrue(gate.runIfCurrent(second, () -> { }));
    }

    @Test
    public void concurrentStalePostsNeverOverwriteIdle() throws Exception {
        for (int round = 0; round < 200; round++) {
            SessionGate gate = new SessionGate();
            long id = gate.begin();
            AtomicReference<String> last = new AtomicReference<>("RECORDING");
            AtomicBoolean stop = new AtomicBoolean(false);
            CountDownLatch started = new CountDownLatch(1);
            Thread worker = new Thread(() -> {
                started.countDown();
                while (!stop.get()) {
                    gate.runIfCurrent(id, () -> last.set("RECORDING"));
                }
            });
            worker.start();
            started.await();
            gate.invalidate(() -> last.set("IDLE"));
            Thread.sleep(0, 50_000);
            stop.set(true);
            worker.join();
            assertEquals("Po anulowaniu stan musi pozostać IDLE (runda " + round + ")", "IDLE", last.get());
        }
    }
}
