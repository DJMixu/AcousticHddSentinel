package com.acoustichddsentinel.audio;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;

public class RawSessionAudioTest {

    @Rule
    public TemporaryFolder tmp = new TemporaryFolder();

    private static RawSessionAudio audio(int n) {
        return new RawSessionAudio(new float[n], 22050, 48000, "UNPROCESSED", 8.0f);
    }

    @Test
    public void siblingPathReplacesWavExtension() {
        assertEquals("/x/rec_1_normal.session_raw.wav",
                RawSessionAudio.siblingPath("/x/rec_1_normal.wav", RawSessionAudio.WAV_SUFFIX));
        assertEquals("/x/rec_1.session_raw.json",
                RawSessionAudio.siblingPath("/x/rec_1.WAV", RawSessionAudio.JSON_SUFFIX));
        assertNull(RawSessionAudio.siblingPath(null, RawSessionAudio.WAV_SUFFIX));
    }

    @Test
    public void metadataHasNullLabelsAndEscapesStrings() {
        String json = audio(22050 * 9).toMetadataJson("clicking", true, "LEGACY \"C\"", "Pixel\n7", 250, 0.002f, 123L);
        assertTrue(json.contains("\"user_label\": null"));
        assertTrue(json.contains("\"drive_id\": null"));
        assertTrue(json.contains("\"mic_type\": null"));
        assertTrue(json.contains("\"model_verdict\": \"clicking\""));
        assertTrue(json.contains("\"model_fault\": true"));
        assertTrue(json.contains("\"model_name\": \"LEGACY \\\"C\\\"\""));
        assertTrue(json.contains("\"device\": \"Pixel\\n7\""));
        assertTrue(json.contains("\"duration_sec\": 9.00000"));
        assertTrue(json.contains("\"source_pre_gain_not_applied\": 8.00000"));
        assertTrue(json.contains("\"lost_audio_ms\": 250"));
        assertFalse(json.contains(",\n}"));
    }

    @Test
    public void savesSiblingsAndDeleteRemovesThem() throws Exception {
        File rep = tmp.newFile("rec_1_normal.wav");
        String path = WavAudioSaver.saveRawSessionSibling(rep.getAbsolutePath(), audio(1000), "{}\n");
        assertNotNull(path);
        File wav = new File(path);
        File json = new File(RawSessionAudio.siblingPath(rep.getAbsolutePath(), RawSessionAudio.JSON_SUFFIX));
        assertTrue(wav.isFile());
        assertEquals(44 + 2 * 1000, wav.length());
        assertEquals("{}\n", new String(Files.readAllBytes(json.toPath()), StandardCharsets.UTF_8));

        assertTrue(WavAudioSaver.deleteAudioFile(rep.getAbsolutePath()));
        assertFalse(rep.exists());
        assertFalse(wav.exists());
        assertFalse(json.exists());
    }

    @Test
    public void emptyAudioIsNotSaved() throws Exception {
        File rep = tmp.newFile("rec_2.wav");
        assertNull(WavAudioSaver.saveRawSessionSibling(rep.getAbsolutePath(), audio(0), "{}"));
        assertNull(WavAudioSaver.saveRawSessionSibling(null, audio(10), "{}"));
    }
}
