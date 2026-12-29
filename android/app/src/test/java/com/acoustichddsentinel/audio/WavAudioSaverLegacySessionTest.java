package com.acoustichddsentinel.audio;

import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.io.File;

/** Usunięcie wpisu historii usuwa też surową sesję zapisaną przez starszą wersję aplikacji. */
public class WavAudioSaverLegacySessionTest {

    @Rule
    public TemporaryFolder tmp = new TemporaryFolder();

    @Test
    public void deleteRemovesLegacySessionFiles() throws Exception {
        File rep = tmp.newFile("rec_1_normal.wav");
        File wav = tmp.newFile("rec_1_normal.session_raw.wav");
        File json = tmp.newFile("rec_1_normal.session_raw.json");
        File other = tmp.newFile("rec_2_normal.session_raw.wav");

        assertTrue(WavAudioSaver.deleteAudioFile(rep.getAbsolutePath()));

        assertFalse(rep.exists());
        assertFalse(wav.exists());
        assertFalse(json.exists());
        assertTrue(other.exists());
    }
}
