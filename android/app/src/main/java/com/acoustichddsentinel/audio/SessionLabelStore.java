package com.acoustichddsentinel.audio;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Etykieta użytkownika w pliku *.session_raw.json (TODO 2026-12-21: holdout z telefonu).
 * Plik ma płaski format z {@link RawSessionAudio#toMetadataJson}; zmieniamy tylko pola etykiety.
 */
public final class SessionLabelStore {

    /** Dozwolone etykiety użytkownika (klasy modelu + „nie wiem”). */
    public static final List<String> USER_LABELS = Collections.unmodifiableList(
            Arrays.asList("normal", "clicking", "scratching", "beeping", "unknown"));
    /** Dozwolone typy mikrofonu. */
    public static final List<String> MIC_TYPES = Collections.unmodifiableList(
            Arrays.asList("phone_builtin", "contact", "external"));

    private SessionLabelStore() {
    }

    /** Ścieżka JSON sesji dla reprezentatywnego WAV albo null, gdy sesja nie ma pliku metadanych. */
    public static File metadataFile(String representativeWavPath) {
        String p = RawSessionAudio.siblingPath(representativeWavPath, RawSessionAudio.JSON_SUFFIX);
        if (p == null) {
            return null;
        }
        File f = new File(p);
        return f.isFile() ? f : null;
    }

    /** Wartość tekstowa pola (null, gdy brak albo JSON null). */
    public static String readField(String json, String key) {
        Matcher m = fieldPattern(key).matcher(json);
        if (!m.find()) {
            return null;
        }
        String raw = m.group(2).trim();
        if (raw.equals("null")) {
            return null;
        }
        if (raw.length() >= 2 && raw.startsWith("\"") && raw.endsWith("\"")) {
            return unquote(raw.substring(1, raw.length() - 1));
        }
        return raw;
    }

    /**
     * Ustawia etykietę, drive_id i mic_type. Pusta/niedozwolona wartość = null.
     * Rzuca IllegalArgumentException, gdy w JSON brakuje któregoś pola.
     */
    public static String withLabels(String json, String userLabel, String driveId, String micType) {
        String label = USER_LABELS.contains(userLabel) ? userLabel : null;
        String mic = MIC_TYPES.contains(micType) ? micType : null;
        String drive = (driveId == null || driveId.trim().isEmpty()) ? null : driveId.trim();
        String out = setField(json, "user_label", label);
        out = setField(out, "drive_id", drive);
        return setField(out, "mic_type", mic);
    }

    public static String read(File f) throws IOException {
        return new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8);
    }

    /** Zapis atomowy (plik tymczasowy + rename). */
    public static void write(File f, String json) throws IOException {
        File tmp = new File(f.getParentFile(), f.getName() + ".tmp");
        try (FileOutputStream out = new FileOutputStream(tmp)) {
            out.write(json.getBytes(StandardCharsets.UTF_8));
            out.getFD().sync();
        }
        if (!tmp.renameTo(f)) {
            Files.copy(tmp.toPath(), f.toPath(), java.nio.file.StandardCopyOption.REPLACE_EXISTING);
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
        }
    }

    private static String setField(String json, String key, String value) {
        Matcher m = fieldPattern(key).matcher(json);
        if (!m.find()) {
            throw new IllegalArgumentException("Brak pola " + key + " w metadanych sesji");
        }
        String v = value == null ? "null" : RawSessionAudio.quote(value);
        return json.substring(0, m.start(2)) + v + json.substring(m.end(2));
    }

    private static Pattern fieldPattern(String key) {
        // wartość: null, liczba/bool albo napis z ucieczkami; do przecinka lub końca linii
        return Pattern.compile("(\"" + Pattern.quote(key) + "\"\\s*:\\s*)(\"(?:[^\"\\\\]|\\\\.)*\"|[^,\\n}]+)");
    }

    private static String unquote(String s) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && i + 1 < s.length()) {
                char n = s.charAt(++i);
                switch (n) {
                    case 'n': sb.append('\n'); break;
                    case 'r': sb.append('\r'); break;
                    case 't': sb.append('\t'); break;
                    case 'u':
                        if (i + 4 < s.length()) {
                            sb.append((char) Integer.parseInt(s.substring(i + 1, i + 5), 16));
                            i += 4;
                        }
                        break;
                    default: sb.append(n);
                }
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }
}
