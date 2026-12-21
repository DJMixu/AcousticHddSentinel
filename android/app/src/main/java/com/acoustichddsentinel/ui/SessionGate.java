package com.acoustichddsentinel.ui;

/**
 * Bramka sesji diagnostycznej: identyfikator sesji zwiększany przy starcie i anulowaniu.
 * Callbacki tła publikują stan UI tylko przez {@link #runIfCurrent}, które sprawdza identyfikator
 * i wykonuje publikację pod tym samym zamkiem co {@link #invalidate}. Dzięki temu spóźniony
 * postValue(RECORDING/PROCESSING) starej sesji nie może zostać wysłany po postValue(IDLE) z anulowania.
 * Czysta Java (bez zależności Androida), testowana w {@code SessionGateTest}.
 */
final class SessionGate {

    private long currentId;

    /** Rozpoczyna nową sesję i zwraca jej identyfikator (unieważnia poprzednie). */
    synchronized long begin() {
        return ++currentId;
    }

    /**
     * Unieważnia bieżącą sesję i atomowo (pod tym samym zamkiem) wykonuje {@code afterInvalidate},
     * np. postValue(IDLE). Żaden runIfCurrent starej sesji nie wykona się już po nim.
     */
    synchronized void invalidate(Runnable afterInvalidate) {
        currentId++;
        if (afterInvalidate != null) {
            afterInvalidate.run();
        }
    }

    synchronized boolean isCurrent(long sessionId) {
        return sessionId == currentId;
    }

    /** Wykonuje {@code action} tylko, gdy sesja jest nadal aktualna. Zwraca true, gdy wykonano. */
    synchronized boolean runIfCurrent(long sessionId, Runnable action) {
        if (sessionId != currentId) {
            return false;
        }
        action.run();
        return true;
    }
}
