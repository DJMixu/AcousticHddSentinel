package com.acoustichddsentinel.ui;

import android.app.Activity;
import android.content.Intent;
import android.net.Uri;
import android.text.InputType;
import android.util.Log;
import android.view.ViewGroup;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.RadioButton;
import android.widget.RadioGroup;
import android.widget.TextView;
import android.widget.Toast;

import androidx.core.content.FileProvider;

import com.acoustichddsentinel.audio.SessionExporter;
import com.acoustichddsentinel.audio.SessionLabelStore;
import com.acoustichddsentinel.audio.WavAudioSaver;
import com.google.android.material.dialog.MaterialAlertDialogBuilder;

import java.io.File;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * UI zbierania holdoutu z telefonu (TODO 2026-12-21): etykieta użytkownika surowej sesji i eksport ZIP.
 * Werdykt modelu nie jest etykietą; etykietę podaje użytkownik, który zna stan dysku.
 */
final class SessionUiHelper {

    private static final String TAG = "SessionUiHelper";
    static final String EXPORT_SUBDIR = SessionExporter.EXPORT_SUBDIR;

    private static final String[] LABEL_TITLES = {
            "Sprawny", "Klikanie", "Tarcie", "Pikanie", "Nie wiem"};
    private static final String[] MIC_TITLES = {
            "Mikrofon telefonu", "Mikrofon kontaktowy", "Mikrofon zewnętrzny"};

    private final Activity activity;
    private final ExecutorService io = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "SessionIo");
        t.setDaemon(true);
        return t;
    });

    SessionUiHelper(Activity activity) {
        this.activity = activity;
    }

    void shutdown() {
        io.shutdown(); // zlecone zapisy etykiet mają się dokończyć
    }

    void showLabelDialog(String representativeWavPath) {
        File meta = SessionLabelStore.metadataFile(representativeWavPath);
        if (meta == null) {
            toast("Ta diagnoza nie ma zapisanej surowej sesji.");
            return;
        }
        io.execute(() -> {
            try {
                String json = SessionLabelStore.read(meta);
                activity.runOnUiThread(() -> buildDialog(meta, json));
            } catch (Exception e) {
                Log.e(TAG, "Odczyt metadanych sesji", e);
                activity.runOnUiThread(() -> toast("Nie udało się odczytać metadanych sesji."));
            }
        });
    }

    private void buildDialog(File meta, String json) {
        if (activity.isFinishing() || activity.isDestroyed()) {
            return;
        }
        int pad = (int) (20 * activity.getResources().getDisplayMetrics().density);
        LinearLayout root = new LinearLayout(activity);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(pad, pad / 2, pad, 0);

        TextView verdict = new TextView(activity);
        verdict.setText("Werdykt modelu: " + SessionLabelStore.readField(json, "model_verdict")
                + " (nie jest etykietą)");
        root.addView(verdict);

        TextView labelHeader = new TextView(activity);
        labelHeader.setText("Stan dysku (wg Ciebie):");
        labelHeader.setPadding(0, pad / 2, 0, 0);
        root.addView(labelHeader);
        RadioGroup labels = radioGroup(LABEL_TITLES, SessionLabelStore.USER_LABELS,
                SessionLabelStore.readField(json, "user_label"));
        root.addView(labels);

        EditText drive = new EditText(activity);
        drive.setHint("Identyfikator dysku (np. wd_blue_1tb_A)");
        drive.setInputType(InputType.TYPE_CLASS_TEXT);
        String driveId = SessionLabelStore.readField(json, "drive_id");
        if (driveId != null) {
            drive.setText(driveId);
        }
        root.addView(drive, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT));

        TextView micHeader = new TextView(activity);
        micHeader.setText("Mikrofon:");
        micHeader.setPadding(0, pad / 2, 0, 0);
        root.addView(micHeader);
        RadioGroup mics = radioGroup(MIC_TITLES, SessionLabelStore.MIC_TYPES,
                SessionLabelStore.readField(json, "mic_type"));
        root.addView(mics);

        new MaterialAlertDialogBuilder(activity)
                .setTitle("Etykieta nagrania")
                .setView(root)
                .setNegativeButton("Anuluj", null)
                .setPositiveButton("Zapisz", (d, w) -> {
                    String label = selected(labels, SessionLabelStore.USER_LABELS);
                    String mic = selected(mics, SessionLabelStore.MIC_TYPES);
                    String drv = drive.getText().toString();
                    io.execute(() -> {
                        try {
                            String current = SessionLabelStore.read(meta);
                            SessionLabelStore.write(meta, SessionLabelStore.withLabels(current, label, drv, mic));
                            activity.runOnUiThread(() -> toast("Zapisano etykietę nagrania."));
                        } catch (Exception e) {
                            Log.e(TAG, "Zapis etykiety sesji", e);
                            activity.runOnUiThread(() -> toast("Nie udało się zapisać etykiety."));
                        }
                    });
                })
                .show();
    }

    private RadioGroup radioGroup(String[] titles, List<String> values, String current) {
        RadioGroup g = new RadioGroup(activity);
        for (int i = 0; i < titles.length; i++) {
            RadioButton b = new RadioButton(activity);
            b.setId(View_ID_BASE + i);
            b.setText(titles[i]);
            g.addView(b);
            if (values.get(i).equals(current)) {
                b.setChecked(true);
            }
        }
        return g;
    }

    private static final int View_ID_BASE = 0x5E5510;

    private static String selected(RadioGroup g, List<String> values) {
        int idx = g.getCheckedRadioButtonId() - View_ID_BASE;
        return (idx >= 0 && idx < values.size()) ? values.get(idx) : null;
    }

    void exportSessions() {
        File recordings = WavAudioSaver.getRecordingsDirectory(activity);
        io.execute(() -> {
            try {
                int sessions = SessionExporter.countSessions(recordings);
                if (sessions == 0) {
                    activity.runOnUiThread(() -> toast("Brak zapisanych sesji do eksportu."));
                    return;
                }
                File dir = new File(activity.getCacheDir(), EXPORT_SUBDIR);
                String stamp = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
                File zip = new File(dir, "hdd_sessions_" + stamp + ".zip");
                SessionExporter.exportZip(recordings, zip);
                SessionExporter.cleanOldExports(dir, zip);
                Uri uri = FileProvider.getUriForFile(activity, activity.getPackageName() + ".sessionexport", zip);
                Intent send = new Intent(Intent.ACTION_SEND)
                        .setType("application/zip")
                        .putExtra(Intent.EXTRA_STREAM, uri)
                        .putExtra(Intent.EXTRA_SUBJECT, "Nagrania sesji HDD (" + sessions + ")")
                        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
                activity.runOnUiThread(() -> {
                    if (!activity.isFinishing()) {
                        activity.startActivity(Intent.createChooser(send, "Eksport " + sessions + " sesji"));
                    }
                });
            } catch (Exception e) {
                Log.e(TAG, "Eksport sesji", e);
                activity.runOnUiThread(() -> toast("Eksport nie powiódł się: " + e.getMessage()));
            }
        });
    }

    private void toast(String msg) {
        Toast.makeText(activity, msg, Toast.LENGTH_SHORT).show();
    }
}
