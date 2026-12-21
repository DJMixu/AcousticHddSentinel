package com.acoustichddsentinel.audio;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.File;
import java.io.FileInputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

public class SessionExporterTest {

    @Rule
    public TemporaryFolder tmp = new TemporaryFolder();

    @Test
    public void zipsOnlySessionFiles() throws Exception {
        File dir = tmp.newFolder("recordings");
        for (String n : new String[]{"rec_1.wav", "rec_1.session_raw.wav", "rec_1.session_raw.json",
                "rec_2.session_raw.wav", "notes.txt"}) {
            assertTrue(new File(dir, n).createNewFile());
        }
        assertEquals(2, SessionExporter.countSessions(dir));
        File zip = new File(tmp.getRoot(), "exports/out.zip");
        assertEquals(3, SessionExporter.exportZip(dir, zip));
        List<String> names = new ArrayList<>();
        try (ZipInputStream in = new ZipInputStream(new FileInputStream(zip))) {
            ZipEntry e;
            while ((e = in.getNextEntry()) != null) {
                names.add(e.getName());
            }
        }
        assertEquals(java.util.Arrays.asList("sessions/rec_1.session_raw.json", "sessions/rec_1.session_raw.wav",
                "sessions/rec_2.session_raw.wav"), names);
    }

    @Test
    public void emptyDirCreatesNoZipAndCleanupKeepsCurrent() throws Exception {
        File dir = tmp.newFolder("empty");
        File zip = new File(tmp.getRoot(), "x.zip");
        assertEquals(0, SessionExporter.exportZip(dir, zip));
        assertFalse(zip.exists());
        assertEquals(0, SessionExporter.countSessions(new File(tmp.getRoot(), "missing")));

        File exports = tmp.newFolder("exports");
        File old = new File(exports, "old.zip");
        File keep = new File(exports, "keep.zip");
        assertTrue(old.createNewFile());
        assertTrue(keep.createNewFile());
        SessionExporter.cleanOldExports(exports, keep);
        assertFalse(old.exists());
        assertTrue(keep.exists());
    }
}
