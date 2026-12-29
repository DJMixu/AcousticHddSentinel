package com.acoustichddsentinel.audio;

import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/**
 * Pakuje surowe sesje (*.session_raw.wav + *.session_raw.json) do jednego ZIP-a do udostępnienia
 * (TODO 2026-12-21: holdout z telefonu). Bez zależności od Androida, aby dało się testować w JVM.
 */
public final class SessionExporter {

    /** Podkatalog cache z eksportami (zgodny z res/xml/session_export_paths.xml). */
    public static final String EXPORT_SUBDIR = "session_exports";

    private SessionExporter() {
    }

    /** Pliki sesji w katalogu nagrań, posortowane po nazwie. */
    public static List<File> listSessionFiles(File recordingsDir) {
        List<File> out = new ArrayList<>();
        File[] files = recordingsDir == null ? null : recordingsDir.listFiles();
        if (files == null) {
            return out;
        }
        for (File f : files) {
            String n = f.getName();
            if (f.isFile() && (n.endsWith(RawSessionAudio.WAV_SUFFIX) || n.endsWith(RawSessionAudio.JSON_SUFFIX))) {
                out.add(f);
            }
        }
        out.sort((a, b) -> a.getName().compareTo(b.getName()));
        return out;
    }

    /** Liczba sesji (plików WAV) gotowych do eksportu. */
    public static int countSessions(File recordingsDir) {
        int n = 0;
        for (File f : listSessionFiles(recordingsDir)) {
            if (f.getName().endsWith(RawSessionAudio.WAV_SUFFIX)) {
                n++;
            }
        }
        return n;
    }

    /**
     * Zapisuje ZIP z plikami sesji do {@code zipFile} (nadpisuje). Zwraca liczbę spakowanych plików;
     * 0 = brak sesji (plik ZIP nie powstaje).
     */
    public static int exportZip(File recordingsDir, File zipFile) throws IOException {
        List<File> files = listSessionFiles(recordingsDir);
        if (files.isEmpty()) {
            return 0;
        }
        File parent = zipFile.getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            throw new IOException("Nie można utworzyć katalogu " + parent);
        }
        try (ZipOutputStream zip = new ZipOutputStream(new BufferedOutputStream(new FileOutputStream(zipFile)))) {
            for (File f : files) {
                zip.putNextEntry(new ZipEntry("sessions/" + f.getName()));
                Files.copy(f.toPath(), zip);
                zip.closeEntry();
            }
        } catch (IOException e) {
            //noinspection ResultOfMethodCallIgnored
            zipFile.delete();
            throw e;
        }
        return files.size();
    }

    /** Usuwa stare eksporty z katalogu (zostawia {@code keep}). */
    public static void cleanOldExports(File exportDir, File keep) {
        File[] files = exportDir == null ? null : exportDir.listFiles();
        if (files == null) {
            return;
        }
        for (File f : Arrays.asList(files)) {
            if (f.isFile() && f.getName().endsWith(".zip") && !f.equals(keep)) {
                //noinspection ResultOfMethodCallIgnored
                f.delete();
            }
        }
    }
}
