package com.acoustichddsentinel.audio;

import org.junit.Test;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotEquals;
import static org.junit.Assert.assertTrue;

public class WindowInferencePipelineTest {

    private static AudioChunk chunk(int i) {
        return new AudioChunk(i, new float[16], 22050, 0.0f, 0L);
    }

    @Test
    public void evaluatesInOrderOnSeparateThread() {
        List<Integer> order = Collections.synchronizedList(new ArrayList<>());
        AtomicReference<Thread> worker = new AtomicReference<>();
        WindowInferencePipeline p = new WindowInferencePipeline((idx, c) -> {
            worker.set(Thread.currentThread());
            order.add(idx);
            return false;
        }, "test-inference");
        for (int i = 0; i < 5; i++) {
            assertTrue(p.submit(i, chunk(i)));
        }
        List<AudioChunk> done = p.finish(5000);
        assertEquals(java.util.Arrays.asList(0, 1, 2, 3, 4), order);
        assertEquals(5, done.size());
        assertNotEquals(Thread.currentThread(), worker.get());
        assertFalse(p.isStopRequested());
    }

    @Test
    public void submitDoesNotBlockOnSlowEvaluator() throws Exception {
        CountDownLatch release = new CountDownLatch(1);
        WindowInferencePipeline p = new WindowInferencePipeline((idx, c) -> {
            try {
                release.await(5, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            return false;
        }, "test-inference");
        long t0 = System.nanoTime();
        p.submit(0, chunk(0));
        p.submit(1, chunk(1));
        long elapsedMs = (System.nanoTime() - t0) / 1_000_000L;
        assertTrue("submit czekał na model: " + elapsedMs + " ms", elapsedMs < 500);
        release.countDown();
        assertEquals(2, p.finish(5000).size());
    }

    @Test
    public void earlyStopSkipsLaterWindows() {
        List<Integer> seen = Collections.synchronizedList(new ArrayList<>());
        CountDownLatch gate = new CountDownLatch(1);
        WindowInferencePipeline p = new WindowInferencePipeline((idx, c) -> {
            try {
                gate.await(5, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            seen.add(idx);
            return idx == 1;
        }, "test-inference");
        for (int i = 0; i < 4; i++) {
            p.submit(i, chunk(i));
        }
        gate.countDown();
        List<AudioChunk> done = p.finish(5000);
        assertTrue(p.isStopRequested());
        assertEquals(java.util.Arrays.asList(0, 1), seen);
        assertEquals(2, done.size());
        assertFalse("Po zatrzymaniu nowe okna nie są przyjmowane", p.submit(9, chunk(9)));
    }

    @Test
    public void cancelSkipsPendingWindows() {
        CountDownLatch gate = new CountDownLatch(1);
        List<Integer> seen = Collections.synchronizedList(new ArrayList<>());
        WindowInferencePipeline p = new WindowInferencePipeline((idx, c) -> {
            try {
                gate.await(5, TimeUnit.SECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
            seen.add(idx);
            return false;
        }, "test-inference");
        p.submit(0, chunk(0));
        p.submit(1, chunk(1));
        p.submit(2, chunk(2));
        p.cancel();
        gate.countDown();
        p.finish(5000);
        assertTrue("Anulowanie pomija nieocenione okna: " + seen, seen.size() <= 1);
    }

    @Test
    public void evaluatorExceptionDoesNotStopQueue() {
        WindowInferencePipeline p = new WindowInferencePipeline((idx, c) -> {
            if (idx == 0) {
                throw new IllegalStateException("boom");
            }
            return false;
        }, "test-inference");
        p.submit(0, chunk(0));
        p.submit(1, chunk(1));
        assertEquals(2, p.finish(5000).size());
        assertFalse(p.isStopRequested());
    }
}
