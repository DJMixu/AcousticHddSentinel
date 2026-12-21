package com.acoustichddsentinel.audio;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.File;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

public class SessionLabelStoreTest {

    @Rule
    public TemporaryFolder tmp = new TemporaryFolder();

    private static String meta() {
        return new RawSessionAudio(new float[100], 22050, 48000, "MIC", 1.0f)
                .toMetadataJson("clicking", true, "C", "Pixel 7", 0, 0.0f, 1L);
    }

    @Test
    public void setsAndClearsLabelsKeepingOtherFields() {
        String json = SessionLabelStore.withLabels(meta(), "normal", "  wd_blue_1tb \"A\" ", "contact");
        assertEquals("normal", SessionLabelStore.readField(json, "user_label"));
        assertEquals("wd_blue_1tb \"A\"", SessionLabelStore.readField(json, "drive_id"));
        assertEquals("contact", SessionLabelStore.readField(json, "mic_type"));
        assertEquals("clicking", SessionLabelStore.readField(json, "model_verdict"));
        assertEquals("Pixel 7", SessionLabelStore.readField(json, "device"));
        assertEquals("true", SessionLabelStore.readField(json, "model_fault"));

        String cleared = SessionLabelStore.withLabels(json, "bogus", "", "bogus");
        assertNull(SessionLabelStore.readField(cleared, "user_label"));
        assertNull(SessionLabelStore.readField(cleared, "drive_id"));
        assertNull(SessionLabelStore.readField(cleared, "mic_type"));
        assertEquals(meta(), cleared);
    }

    @Test(expected = IllegalArgumentException.class)
    public void missingFieldRejected() {
        SessionLabelStore.withLabels("{\n  \"a\": 1\n}\n", "normal", null, null);
    }

    @Test
    public void metadataFileFoundOnlyWhenPresentAndWriteRoundTrips() throws Exception {
        File rep = tmp.newFile("rec_1.wav");
        assertNull(SessionLabelStore.metadataFile(rep.getAbsolutePath()));
        WavAudioSaver.saveRawSessionSibling(rep.getAbsolutePath(),
                new RawSessionAudio(new float[10], 22050, 22050, "MIC", 1.0f), meta());
        File f = SessionLabelStore.metadataFile(rep.getAbsolutePath());
        assertNotNull(f);
        SessionLabelStore.write(f, SessionLabelStore.withLabels(SessionLabelStore.read(f), "beeping", "d1", "phone_builtin"));
        assertEquals("beeping", SessionLabelStore.readField(SessionLabelStore.read(f), "user_label"));
        assertTrue(new File(f.getParentFile(), f.getName() + ".tmp").exists() == false);
    }
}
