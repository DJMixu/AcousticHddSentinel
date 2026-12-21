package com.acoustichddsentinel.ml;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Parsuje {@code classes.json} z assets (format {@code {"0": "beeping", "1": "clicking", ...}})
 * i sprawdza, czy kolejność klas zgadza się z kolejnością zakodowaną na sztywno w detektorach.
 * Czysta Java 17 (bez org.json), dzięki czemu działa w testach JVM.
 */
public final class ClassOrderValidator {

    private static final Pattern ENTRY = Pattern.compile("\"(\\d+)\"\\s*:\\s*\"([^\"]*)\"");

    private ClassOrderValidator() {
    }

    /**
     * Zwraca nazwy klas uporządkowane po indeksie.
     *
     * @throws IllegalStateException gdy JSON jest pusty, ma powtórzony indeks lub indeksy nie są ciągłe od 0.
     */
    public static String[] parseClassesJson(String json) {
        if (json == null || json.trim().isEmpty()) {
            throw new IllegalStateException("classes.json jest pusty lub nie istnieje.");
        }
        TreeMap<Integer, String> byIndex = new TreeMap<>();
        Matcher m = ENTRY.matcher(json);
        while (m.find()) {
            int idx;
            try {
                idx = Integer.parseInt(m.group(1));
            } catch (NumberFormatException e) {
                throw new IllegalStateException("classes.json: nieprawidłowy indeks klasy \"" + m.group(1) + "\".");
            }
            if (byIndex.put(idx, m.group(2)) != null) {
                throw new IllegalStateException("classes.json: powtórzony indeks klasy " + idx + ".");
            }
        }
        if (byIndex.isEmpty()) {
            throw new IllegalStateException("classes.json nie zawiera wpisów \"<indeks>\": \"<klasa>\": " + json.trim());
        }
        List<String> ordered = new ArrayList<>(byIndex.size());
        int expected = 0;
        for (var e : byIndex.entrySet()) {
            if (e.getKey() != expected) {
                throw new IllegalStateException("classes.json: indeksy klas nie są ciągłe od 0 (brak indeksu "
                        + expected + ", znaleziono " + byIndex.keySet() + ").");
            }
            ordered.add(e.getValue());
            expected++;
        }
        return ordered.toArray(new String[0]);
    }

    /**
     * Sprawdza, czy kolejność klas z {@code classes.json} jest identyczna z kolejnością w kodzie.
     *
     * @throws IllegalStateException z czytelnym opisem rozbieżności.
     */
    public static void assertClassOrder(String classesJson, String[] expectedOrder) {
        String[] actual = parseClassesJson(classesJson);
        if (!Arrays.equals(actual, expectedOrder)) {
            throw new IllegalStateException("Kolejność klas w assets/classes.json " + Arrays.toString(actual)
                    + " różni się od kolejności zakodowanej w aplikacji " + Arrays.toString(expectedOrder)
                    + ". Model wyeksportowano z innym mapowaniem klas — zaktualizuj CLASS_NAMES lub ponownie wyeksportuj model.");
        }
    }
}
