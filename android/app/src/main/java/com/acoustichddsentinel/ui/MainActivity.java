package com.acoustichddsentinel.ui;

import android.Manifest;
import android.animation.AnimatorSet;
import android.animation.ObjectAnimator;
import android.animation.ValueAnimator;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.view.View;
import android.view.animation.DecelerateInterpolator;
import android.view.animation.OvershootInterpolator;
import android.widget.Toast;

import androidx.activity.OnBackPressedCallback;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.content.ContextCompat;
import androidx.core.view.GravityCompat;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.lifecycle.ViewModelProvider;
import androidx.recyclerview.widget.LinearLayoutManager;

import com.acoustichddsentinel.R;
import com.acoustichddsentinel.audio.AudioPlaybackHelper;
import com.acoustichddsentinel.data.DiagnosticModel;
import com.acoustichddsentinel.databinding.ActivityMainBinding;
import com.acoustichddsentinel.dsp.DspConstants;
import com.acoustichddsentinel.dsp.SpectrogramImageSaver;
import com.acoustichddsentinel.ml.ClassificationResult;
import com.acoustichddsentinel.ml.ModelType;
import com.google.android.material.dialog.MaterialAlertDialogBuilder;

import java.util.Locale;
import java.util.Map;

/**
 * Główna aktywność aplikacji diagnostycznej (Widok w MVVM).
 * Obsługuje interakcję z użytkownikiem, uprawnienia systemowe RECORD_AUDIO i WRITE_EXTERNAL_STORAGE (SDK < Q),
 * adaptacyjny nasłuch 3.0–9.0 s, wizualizację spektrogramu oraz historię badań w SQLite.
 */
public class MainActivity extends AppCompatActivity {

    private boolean alternativeModelAvailable = false;

    private ActivityMainBinding binding;
    private MainViewModel viewModel;
    private DiagnosticAdapter adapter;
    private AudioPlaybackHelper playbackHelper;
    private SessionUiHelper sessionUi;
    private DiagnosticUiState.Status lastRenderedStatus;
    private boolean heroShowsStop = false;

    private final ActivityResultLauncher<String> requestPermissionLauncher =
            registerForActivityResult(new ActivityResultContracts.RequestPermission(), isGranted -> {
                if (isGranted) {
                    startRecordingFromUi();
                } else {
                    Toast.makeText(this, "Uprawnienie do mikrofonu jest niezbędne do analizy dźwięku HDD.", Toast.LENGTH_LONG).show();
                }
            });

    private Runnable pendingGalleryExport;
    private final ActivityResultLauncher<String> requestStoragePermissionLauncher =
            registerForActivityResult(new ActivityResultContracts.RequestPermission(), isGranted -> {
                Runnable action = pendingGalleryExport;
                pendingGalleryExport = null;
                if (isGranted && action != null) {
                    action.run();
                } else if (!isGranted) {
                    Toast.makeText(this, "Uprawnienie do zapisu w pamięci jest wymagane, aby wyeksportować spektrogram do Galerii.", Toast.LENGTH_LONG).show();
                }
            });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        binding = ActivityMainBinding.inflate(getLayoutInflater());
        setContentView(binding.getRoot());

        playbackHelper = new AudioPlaybackHelper();
        sessionUi = new SessionUiHelper(this);
        viewModel = new ViewModelProvider(this).get(MainViewModel.class);

        setupViews();
        setupNavigationDrawer();
        observeViewModel();
    }

    private void setupViews() {
        // Interakcja jednym dotknięciem - pojedynczy przycisk Hero
        binding.btnHeroRadar.setOnClickListener(v -> handleHeroClick());
        binding.btnScanAgain.setOnClickListener(v -> handleHeroClick());

        // Zwijane sekcje: ustawienia zaawansowane i szczegóły techniczne wyniku
        binding.btnToggleAdvanced.setOnClickListener(v ->
                toggleSection(binding.layoutAdvancedSettings, binding.btnToggleAdvanced));
        binding.btnToggleTechDetails.setOnClickListener(v ->
                toggleSection(binding.layoutTechDetails, binding.btnToggleTechDetails));

        // Przycisk czyszczenia historii
        binding.btnClearHistory.setOnClickListener(v -> showClearHistoryConfirmationDialog());

        // Konfiguracja listy historii (RecyclerView) z obsługą odtwarzania audio i rozwijanych detali
        adapter = new DiagnosticAdapter(new DiagnosticAdapter.OnItemActionListener() {
            @Override
            public void onDeleteClick(DiagnosticModel item) {
                if (playbackHelper != null && playbackHelper.isPlaying(item.getAudioPath())) {
                    playbackHelper.stop();
                }
                viewModel.deleteHistoryItem(item, () ->
                        Toast.makeText(MainActivity.this, "Usunięto wpis diagnozy.", Toast.LENGTH_SHORT).show());
            }

            @Override
            public void onItemClick(DiagnosticModel item) {
                // Kliknięcie elementu rozwija sekcję szczegółów wewnątrz ViewHolder
            }

            @Override
            public void onSessionLabelClick(DiagnosticModel item) {
                if (item != null) {
                    sessionUi.showLabelDialog(item.getAudioPath());
                }
            }

            @Override
            public void onExportSpectrogramClick(DiagnosticModel item) {
                if (item == null || item.getSpectrogramPath() == null) {
                    return;
                }
                runWithGalleryPermission(() -> {
                    Uri uri = SpectrogramImageSaver.exportSpectrogramToGalleryFromPath(
                            MainActivity.this,
                            item.getSpectrogramPath(),
                            "spec_" + item.getHddName() + "_" + item.getPredictedClass()
                    );
                    if (uri != null) {
                        Toast.makeText(MainActivity.this, "Zapisano spektrogram w Galerii (Pictures/AcousticHddSentinel)", Toast.LENGTH_SHORT).show();
                    } else {
                        Toast.makeText(MainActivity.this, "Nie udało się zapisać spektrogramu w Galerii", Toast.LENGTH_SHORT).show();
                    }
                });
            }
        }, playbackHelper);

        binding.rvHistory.setLayoutManager(new LinearLayoutManager(this));
        binding.rvHistory.setAdapter(adapter);

        setupModelSelectionToggle();
        setupRawAudioToggle();
    }

    private void setupNavigationDrawer() {
        // Szuflada rysuje się pod paskiem stanu; NavigationView nie odsuwa własnego nagłówka, więc robimy to sami.
        View drawerHeader = binding.navigationView.getHeaderView(0);
        int headerPaddingTop = drawerHeader.getPaddingTop();
        ViewCompat.setOnApplyWindowInsetsListener(drawerHeader, (v, insets) -> {
            int top = insets.getInsets(WindowInsetsCompat.Type.systemBars()
                    | WindowInsetsCompat.Type.displayCutout()).top;
            v.setPadding(v.getPaddingLeft(), headerPaddingTop + top, v.getPaddingRight(), v.getPaddingBottom());
            return insets;
        });

        binding.btnOpenDrawer.setOnClickListener(v -> {
            if (binding.drawerLayout.isDrawerOpen(GravityCompat.START)) {
                binding.drawerLayout.closeDrawer(GravityCompat.START);
            } else {
                binding.drawerLayout.openDrawer(GravityCompat.START);
            }
        });

        binding.navigationView.setNavigationItemSelectedListener(item -> {
            int itemId = item.getItemId();
            binding.drawerLayout.closeDrawer(GravityCompat.START);

            if (itemId == R.id.nav_diagnosis) {
                binding.nestedScrollView.smoothScrollTo(0, 0);
                return true;
            } else if (itemId == R.id.nav_archive) {
                binding.nestedScrollView.post(() -> {
                    int targetY = binding.layoutHistoryHeader.getTop() - 24;
                    binding.nestedScrollView.smoothScrollTo(0, Math.max(0, targetY));
                });
                return true;
            } else if (itemId == R.id.nav_faq) {
                FaqBottomSheetDialog faqDialog = FaqBottomSheetDialog.newInstance();
                faqDialog.show(getSupportFragmentManager(), FaqBottomSheetDialog.TAG);
                return true;
            } else if (itemId == R.id.nav_export_sessions) {
                sessionUi.exportSessions();
                return true;
            } else if (itemId == R.id.nav_specs) {
                SystemSpecsBottomSheetDialog specsDialog = SystemSpecsBottomSheetDialog.newInstance();
                specsDialog.show(getSupportFragmentManager(), SystemSpecsBottomSheetDialog.TAG);
                return true;
            }
            return false;
        });

        getOnBackPressedDispatcher().addCallback(this, new OnBackPressedCallback(true) {
            @Override
            public void handleOnBackPressed() {
                if (binding.drawerLayout.isDrawerOpen(GravityCompat.START)) {
                    binding.drawerLayout.closeDrawer(GravityCompat.START);
                } else {
                    setEnabled(false);
                    getOnBackPressedDispatcher().onBackPressed();
                }
            }
        });
    }

    private void setupModelSelectionToggle() {
        // Model alternatywny (SMPC) wymaga pliku best_smpc_model*.onnx w assets; bez niego przycisk jest wyłączony,
        // zamiast prowadzić do błędu ładowania i powrotu do modelu domyślnego.
        alternativeModelAvailable = viewModel.getModelStrategyManager().isAlternativeModelAvailable();
        binding.btnModelAlternative.setEnabled(alternativeModelAvailable);
        binding.toggleGroupModel.addOnButtonCheckedListener((group, checkedId, isChecked) -> {
            if (!isChecked) {
                return;
            }
            if (checkedId == R.id.btnModelAlternative && !alternativeModelAvailable) {
                binding.toggleGroupModel.check(R.id.btnModelLegacy);
                return;
            }
            ModelType targetType = (checkedId == R.id.btnModelAlternative) ? ModelType.ALTERNATIVE : ModelType.LEGACY;
            // Podczas nagrywania/przetwarzania ViewModel ignoruje zmianę modelu: cofamy zaznaczenie
            // do aktywnego modelu (ponowne wywołanie listenera trafi w activeType == targetType, bez pętli).
            DiagnosticUiState busyState = viewModel.getUiState().getValue();
            if (busyState != null && (busyState.getStatus() == DiagnosticUiState.Status.RECORDING
                    || busyState.getStatus() == DiagnosticUiState.Status.PROCESSING)) {
                ModelType activeType = viewModel.getActiveModelType();
                if (activeType != targetType) {
                    binding.toggleGroupModel.check(activeType == ModelType.ALTERNATIVE
                            ? R.id.btnModelAlternative : R.id.btnModelLegacy);
                }
                return;
            }
            if (viewModel.getActiveModelType() != targetType) {
                viewModel.setModelType(targetType);
                Toast.makeText(this, getString(R.string.toast_model_switched, targetType.getTitle()), Toast.LENGTH_SHORT).show();
            }
        });
    }

    private void setupRawAudioToggle() {
        binding.switchRawAudio.setOnCheckedChangeListener((btn, isChecked) -> {
            if (viewModel.isRawAudioMode() != isChecked) {
                viewModel.setRawAudioMode(isChecked);
                int msgRes = isChecked ? R.string.toast_raw_audio_enabled : R.string.toast_raw_audio_disabled;
                Toast.makeText(this, msgRes, Toast.LENGTH_SHORT).show();
            }
        });
    }

    private void handleHeroClick() {
        DiagnosticUiState currentState = viewModel.getUiState().getValue();
        if (currentState != null && currentState.getStatus() == DiagnosticUiState.Status.PROCESSING) {
            return;
        }
        if (currentState != null && currentState.getStatus() == DiagnosticUiState.Status.RECORDING) {
            // Ponowne kliknięcie podczas słuchania zatrzymuje nagrywanie i natychmiast diagnozuje
            viewModel.stopRecording();
        } else {
            // Start nowego badania - schowaj poprzednią kartę wyniku
            binding.cardResult.setVisibility(View.GONE);
            checkPermissionAndStart();
        }
    }

    private void checkPermissionAndStart() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            startRecordingFromUi();
        } else {
            requestPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO);
        }
    }

    private void startRecordingFromUi() {
        String hddName = binding.etHddName.getText() != null
                ? binding.etHddName.getText().toString().trim()
                : "";
        if (playbackHelper != null) {
            playbackHelper.stop(); // mikrofon nie może nagrywać odtwarzanego nagrania
        }
        // Adaptacyjny tryb akustyczny (Early Stopping po 3.0s lub do 9.0s z głosowaniem konsensusowym)
        viewModel.startDiagnosis(hddName);
    }

    private void observeViewModel() {
        viewModel.getUiState().observe(this, this::renderUiState);
        viewModel.getUserNotice().observe(this, notice -> {
            if (notice != null) {
                Toast.makeText(this, notice, Toast.LENGTH_LONG).show();
                viewModel.consumeUserNotice();
            }
        });

        viewModel.getSelectedModelType().observe(this, modelType -> {
            int targetId = (modelType == ModelType.ALTERNATIVE) ? R.id.btnModelAlternative : R.id.btnModelLegacy;
            if (binding.toggleGroupModel.getCheckedButtonId() != targetId) {
                binding.toggleGroupModel.check(targetId);
            }
        });

        viewModel.getRawAudioMode().observe(this, isRaw -> {
            if (binding.switchRawAudio.isChecked() != isRaw) {
                binding.switchRawAudio.setChecked(isRaw);
            }
        });

        viewModel.getHistoryList().observe(this, list -> {
            adapter.submitList(list);
            if (list == null || list.isEmpty()) {
                binding.tvHistoryEmpty.setVisibility(View.VISIBLE);
                binding.rvHistory.setVisibility(View.GONE);
            } else {
                binding.tvHistoryEmpty.setVisibility(View.GONE);
                binding.rvHistory.setVisibility(View.VISIBLE);
            }
        });
    }

    private AnimatorSet pulseAnimatorSet;

    private void startPulseAnimation() {
        if (pulseAnimatorSet == null) {
            ObjectAnimator scaleX = ObjectAnimator.ofFloat(binding.viewPulseRing, View.SCALE_X, 1.0f, 1.35f);
            ObjectAnimator scaleY = ObjectAnimator.ofFloat(binding.viewPulseRing, View.SCALE_Y, 1.0f, 1.35f);
            ObjectAnimator alpha = ObjectAnimator.ofFloat(binding.viewPulseRing, View.ALPHA, 0.75f, 0.0f);

            scaleX.setRepeatCount(ValueAnimator.INFINITE);
            scaleX.setRepeatMode(ValueAnimator.RESTART);
            scaleY.setRepeatCount(ValueAnimator.INFINITE);
            scaleY.setRepeatMode(ValueAnimator.RESTART);
            alpha.setRepeatCount(ValueAnimator.INFINITE);
            alpha.setRepeatMode(ValueAnimator.RESTART);

            pulseAnimatorSet = new AnimatorSet();
            pulseAnimatorSet.playTogether(scaleX, scaleY, alpha);
            pulseAnimatorSet.setDuration(1200);
            pulseAnimatorSet.setInterpolator(new DecelerateInterpolator());
        }

        binding.viewPulseRing.setScaleX(1.0f);
        binding.viewPulseRing.setScaleY(1.0f);
        binding.viewPulseRing.setAlpha(0.75f);
        binding.viewPulseRing.setVisibility(View.VISIBLE);

        if (!pulseAnimatorSet.isStarted() || !pulseAnimatorSet.isRunning()) {
            pulseAnimatorSet.start();
        }
    }

    private void stopPulseAnimation() {
        if (pulseAnimatorSet != null && (pulseAnimatorSet.isRunning() || pulseAnimatorSet.isStarted())) {
            pulseAnimatorSet.cancel();
        }
        binding.viewPulseRing.setScaleX(1.0f);
        binding.viewPulseRing.setScaleY(1.0f);
        binding.viewPulseRing.setAlpha(0.0f);
        binding.viewPulseRing.setVisibility(View.INVISIBLE);
    }

    private void renderUiState(DiagnosticUiState state) {
        if (state == null) return;

        boolean isBusy = (state.getStatus() == DiagnosticUiState.Status.RECORDING || state.getStatus() == DiagnosticUiState.Status.PROCESSING);
        if (isBusy && playbackHelper != null) {
            playbackHelper.stop();
        }
        binding.toggleGroupModel.setEnabled(!isBusy);
        binding.btnModelLegacy.setEnabled(!isBusy);
        binding.btnModelAlternative.setEnabled(!isBusy && alternativeModelAvailable);
        binding.switchRawAudio.setEnabled(!isBusy);
        binding.etHddName.setEnabled(!isBusy);

        DiagnosticUiState.Status previousStatus = lastRenderedStatus;
        lastRenderedStatus = state.getStatus();
        if (state.getStatus() != DiagnosticUiState.Status.ERROR) {
            binding.tvErrorBanner.setVisibility(View.GONE);
        }

        switch (state.getStatus()) {
            case IDLE:
                stopPulseAnimation();
                setHeroMode(false, true);
                binding.tvHeroHint.setText(R.string.hero_hint_idle);
                binding.layoutProgressSection.setVisibility(View.GONE);
                binding.progressBarAudio.setIndeterminate(false);
                binding.progressBarAudio.setProgress(0);
                binding.levelMeter.reset();
                binding.tvRecordingStatus.setText(R.string.status_idle);
                break;

            case RECORDING: {
                binding.cardResult.setVisibility(View.GONE);
                if (previousStatus != DiagnosticUiState.Status.RECORDING) {
                    binding.levelMeter.reset();
                    // Panel nasłuchu (okno n/5, poziom sygnału) zawsze widoczny na starcie badania
                    binding.nestedScrollView.smoothScrollTo(0, 0);
                }
                startPulseAnimation();
                setHeroMode(true, true);
                binding.tvHeroHint.setText(R.string.hero_hint_recording);
                binding.layoutProgressSection.setVisibility(View.VISIBLE);
                binding.levelMeter.setVisibility(View.VISIBLE);
                binding.progressBarAudio.setIndeterminate(false);

                int elapsedMs = state.getRecordingElapsedMs();
                int totalMs = state.getRecordingTotalMs();
                int progress = totalMs > 0 ? Math.min(100, (elapsedMs * 100) / totalMs) : 0;
                binding.progressBarAudio.setProgress(progress, true);

                binding.tvProgressTime.setText(getString(R.string.elapsed_fmt, elapsedMs / 1000.0f, totalMs / 1000.0f));

                // Numer okna analitycznego (okna 3.0 s co 1.5 s: 3.0 / 4.5 / 6.0 / 7.5 / 9.0 s)
                int windowNo;
                if (elapsedMs < 3000) {
                    windowNo = 1;
                } else if (elapsedMs < 4500) {
                    windowNo = 2;
                } else if (elapsedMs < 6000) {
                    windowNo = 3;
                } else if (elapsedMs < 7500) {
                    windowNo = 4;
                } else {
                    windowNo = 5;
                }
                binding.tvProgressWindow.setText(getString(R.string.window_progress_fmt, windowNo));

                // Poziom sygnału mikrofonu na żywo (to samo mapowanie co dawny VU meter)
                float rms = state.getRecordingRms();
                float level = (float) Math.min(1.0, Math.sqrt(Math.max(0f, rms)) * 2.6);
                binding.levelMeter.push(level);

                int levelColor;
                if (rms < DspConstants.RMS_MIN_BOOSTABLE_THRESHOLD) {
                    binding.tvMicLevelLabel.setText(R.string.level_too_quiet);
                    levelColor = ContextCompat.getColor(this, R.color.status_warning_text);
                } else if (rms < 0.25f) {
                    binding.tvMicLevelLabel.setText(R.string.level_good);
                    levelColor = ContextCompat.getColor(this, R.color.status_normal_text);
                } else {
                    binding.tvMicLevelLabel.setText(R.string.level_loud);
                    levelColor = ContextCompat.getColor(this, R.color.status_danger_text);
                }
                binding.tvMicLevelLabel.setTextColor(levelColor);
                binding.levelMeter.setBarColor(rms < DspConstants.RMS_MIN_BOOSTABLE_THRESHOLD
                        ? levelColor : ContextCompat.getColor(this, R.color.accent));

                if (state.getStatusMessage() != null) {
                    binding.tvRecordingStatus.setText(state.getStatusMessage());
                }
                break;
            }

            case PROCESSING:
                binding.cardResult.setVisibility(View.GONE);
                stopPulseAnimation();
                setHeroMode(false, false);
                binding.tvHeroHint.setText(R.string.hero_hint_processing);
                binding.layoutProgressSection.setVisibility(View.VISIBLE);
                binding.tvProgressWindow.setText(R.string.processing_title);
                binding.tvProgressTime.setText("");
                binding.progressBarAudio.setIndeterminate(true);
                binding.levelMeter.setVisibility(View.GONE);
                binding.tvMicLevelLabel.setText(R.string.processing_subtitle);
                binding.tvMicLevelLabel.setTextColor(ContextCompat.getColor(this, R.color.accent));
                binding.tvRecordingStatus.setText(state.getStatusMessage() != null
                        ? state.getStatusMessage().replace(" (Early Stopping)", "")
                        : "");
                break;

            case SUCCESS:
                stopPulseAnimation();
                setHeroMode(false, true);
                binding.tvHeroHint.setText(R.string.hero_hint_again);
                binding.layoutProgressSection.setVisibility(View.GONE);
                binding.progressBarAudio.setIndeterminate(false);
                binding.levelMeter.setVisibility(View.VISIBLE);
                binding.tvRecordingStatus.setText(R.string.status_ready);

                renderSuccessCard(state, previousStatus != DiagnosticUiState.Status.SUCCESS);
                break;

            case ERROR:
                stopPulseAnimation();
                setHeroMode(false, true);
                binding.tvHeroHint.setText(R.string.hero_hint_error);
                binding.layoutProgressSection.setVisibility(View.GONE);
                binding.progressBarAudio.setIndeterminate(false);
                binding.levelMeter.setVisibility(View.VISIBLE);
                binding.tvRecordingStatus.setText("Błąd: " + state.getErrorMessage());
                // Na banerze bez liczb RMS (pełny komunikat zostaje w tvRecordingStatus)
                String bannerMsg = state.getErrorMessage() != null
                        ? state.getErrorMessage().replaceAll("\\s*\\(RMS:[^)]*\\)", "")
                        : "";
                binding.tvErrorBanner.setText(bannerMsg);
                binding.tvErrorBanner.setVisibility(View.VISIBLE);
                break;
        }
    }

    /** Przełącza wygląd przycisku Hero: mikrofon (start) / czerwony stop (nasłuch). */
    private void setHeroMode(boolean recording, boolean enabled) {
        binding.btnHeroRadar.setEnabled(enabled);
        binding.btnHeroRadar.setAlpha(enabled ? 1.0f : 0.45f);
        if (recording == heroShowsStop) {
            return;
        }
        heroShowsStop = recording;
        binding.btnHeroRadar.setBackgroundResource(recording ? R.drawable.bg_radar_button_stop : R.drawable.bg_radar_button);
        binding.btnHeroRadar.setImageResource(recording ? R.drawable.ic_audio_stop : R.drawable.ic_mic_radar);
        binding.btnHeroRadar.setImageTintList(ColorStateList.valueOf(ContextCompat.getColor(this, R.color.text_primary)));
        binding.btnHeroRadar.setContentDescription(getString(recording ? R.string.hero_hint_recording : R.string.hero_hint_idle));
    }

    private void renderSuccessCard(DiagnosticUiState state, boolean animate) {
        DiagnosticModel model = state.getCompletedDiagnostic();
        ClassificationResult result = state.getClassificationResult();

        if (model == null || result == null) return;

        binding.cardResult.setVisibility(View.VISIBLE);
        binding.tvResultHddName.setText(model.getHddName());

        String recommendation = model.getRecommendation() != null ? model.getRecommendation() : result.getRecommendation();
        boolean shortScan = recommendation != null && recommendation.contains(MainViewModel.SHORT_SCAN_ANNOTATION.trim());

        int verdictColorRes;
        String advice;
        // Ta sama trójdzielna gałąź co wcześniej: awaria -> ambient -> sprawny (bez zmian w logice decyzji)
        if (model.hasAnomaly()) {
            verdictColorRes = R.color.verdict_fault;
            binding.ivResultIcon.setImageResource(R.drawable.ic_warning);
            binding.tvResultBadge.setText(R.string.verdict_fault);
            binding.tvResultClass.setText(getString(R.string.verdict_fault_type_fmt, formatFaultClassName(model.getPredictedClass())));
            binding.layoutResultConfidence.setVisibility(View.VISIBLE);
            binding.tvResultConfidenceLabel.setText(R.string.confidence_fault);
            advice = getString(R.string.advice_fault);
        } else if ("ambient".equalsIgnoreCase(model.getPredictedClass())) {
            verdictColorRes = R.color.verdict_ambient;
            binding.ivResultIcon.setImageResource(R.drawable.ic_info);
            binding.tvResultBadge.setText(R.string.verdict_ambient);
            binding.tvResultClass.setText(R.string.verdict_ambient_subtitle);
            // M6: pewność dla szumu tła (probNormal lub 1.0 przy ciszy) nie ma znaczenia - ukryta
            binding.layoutResultConfidence.setVisibility(View.GONE);
            advice = getString(R.string.advice_ambient);
        } else {
            verdictColorRes = R.color.verdict_normal;
            binding.ivResultIcon.setImageResource(R.drawable.ic_check_circle);
            binding.tvResultBadge.setText(R.string.verdict_normal);
            String rpmInfo = result.getDetectedRpm() != null ? " • " + result.getDetectedRpm() : "";
            boolean unconfirmed = MainViewModel.hasUnconfirmedFault(recommendation);
            binding.tvResultClass.setText(getString(unconfirmed
                    ? R.string.verdict_unconfirmed_subtitle : R.string.verdict_normal_subtitle) + rpmInfo);
            binding.layoutResultConfidence.setVisibility(View.VISIBLE);
            binding.tvResultConfidenceLabel.setText(R.string.confidence_normal);
            advice = getString(unconfirmed ? R.string.advice_unconfirmed : R.string.advice_normal);
        }
        if (shortScan) {
            advice = advice + getString(R.string.advice_short_scan_suffix);
        }
        advice = advice + MainViewModel.qualityWarnings(recommendation);

        int verdictColor = ContextCompat.getColor(this, verdictColorRes);
        binding.layoutVerdictHeader.setBackgroundColor(verdictColor);
        binding.cardResult.setStrokeColor(verdictColor);
        binding.ivResultIcon.setImageTintList(ColorStateList.valueOf(ContextCompat.getColor(this, R.color.verdict_on)));

        int confidencePct = Math.round(Math.max(0f, Math.min(1f, model.getConfidence())) * 100.0f);
        binding.tvResultConfidence.setText(String.format(Locale.US, "%d%%", confidencePct));
        binding.progressResultConfidence.setProgress(animate ? 0 : confidencePct);
        binding.tvResultRecommendation.setText(advice);

        // Średni rozkład prawdopodobieństw z okien (Softmax po strażniku DSP)
        Map<String, Float> probs = result.getProbabilities();
        float probNormal = probs.getOrDefault("normal", 0.0f);
        float probClicking = probs.getOrDefault("clicking", 0.0f);
        float probBeeping = probs.getOrDefault("beeping", 0.0f);
        float probScratching = probs.getOrDefault("scratching", 0.0f);

        bindProbRow(binding.progressNormal, binding.tvProbNormal, probNormal);
        bindProbRow(binding.progressClicking, binding.tvProbClicking, probClicking);
        bindProbRow(binding.progressBeeping, binding.tvProbBeeping, probBeeping);
        bindProbRow(binding.progressScratching, binding.tvProbScratching, probScratching);

        // Szczegóły techniczne (dawniej widoczne na wierzchu)
        StringBuilder tech = new StringBuilder();
        ModelType shownModel = viewModel.getSelectedModelType().getValue();
        tech.append("Model: ").append(shownModel != null ? shownModel.getTitle() : "-").append('\n');
        tech.append(String.format(Locale.US, "Klasa dominująca: %s%n", model.getPredictedClass()));
        tech.append(String.format(Locale.US, "Pewność (surowa): %.1f%%%n", model.getConfidence() * 100.0f));
        tech.append(String.format(Locale.US, "Czas nasłuchu: %.1f s%n", model.getScanDurationS()));
        tech.append(String.format(Locale.US, "Śr. czas inferencji: %d ms%n", result.getInferenceTimeMs()));
        tech.append("Wykryte obroty: ").append(result.getDetectedRpm() != null ? result.getDetectedRpm() : "brak").append('\n');
        tech.append(String.format(Locale.US, "Szczytowe RMS: %.4f%n", model.getPeakRms()));
        tech.append(String.format(Locale.US, "Crest factor: %.2f", model.getCrestFactor()));
        binding.tvTechDetails.setText(tech.toString());
        binding.tvTechRecommendation.setText(recommendation);

        // Podgląd wygenerowanego spektrogramu Mel
        if (state.getSpectrogramBitmap() != null) {
            binding.ivSpectrogramPreview.setImageBitmap(state.getSpectrogramBitmap());
        }
        if (model.getSpectrogramPath() != null) {
            binding.tvSpectrogramPath.setText(model.getSpectrogramPath());
        }

        View.OnClickListener exportSpecListener = v -> runWithGalleryPermission(() -> {
            Bitmap bmp = state.getSpectrogramBitmap();
            Uri uri = null;
            String title = "spec_" + model.getHddName() + "_" + model.getPredictedClass();
            if (bmp != null) {
                uri = SpectrogramImageSaver.saveSpectrogramToGallery(MainActivity.this, bmp, title);
            } else if (model.getSpectrogramPath() != null) {
                uri = SpectrogramImageSaver.exportSpectrogramToGalleryFromPath(
                        MainActivity.this, model.getSpectrogramPath(), title
                );
            }
            if (uri != null) {
                Toast.makeText(MainActivity.this, "Zapisano spektrogram w Galerii (Pictures/AcousticHddSentinel)", Toast.LENGTH_SHORT).show();
            } else {
                Toast.makeText(MainActivity.this, "Nie udało się zapisać spektrogramu w Galerii", Toast.LENGTH_SHORT).show();
            }
        });

        binding.btnExportResultSpectrogram.setOnClickListener(exportSpecListener);
        binding.ivSpectrogramPreview.setOnClickListener(exportSpecListener);

        if (animate) {
            animateResultReveal(confidencePct);
        }
    }

    private void bindProbRow(android.widget.ProgressBar bar, android.widget.TextView label, float prob) {
        int pct = Math.round(Math.max(0f, Math.min(1f, prob)) * 100.0f);
        bar.setProgress(pct);
        label.setText(String.format(Locale.US, "%d%%", pct));
    }

    /** Animacja pojawienia się karty werdyktu + przewinięcie, by wynik był od razu widoczny. */
    private void animateResultReveal(int confidencePct) {
        View card = binding.cardResult;
        card.setAlpha(0f);
        card.setTranslationY(48f * getResources().getDisplayMetrics().density);
        card.animate().alpha(1f).translationY(0f).setDuration(380)
                .setInterpolator(new DecelerateInterpolator()).start();

        binding.ivResultIcon.setScaleX(0.4f);
        binding.ivResultIcon.setScaleY(0.4f);
        binding.ivResultIcon.animate().scaleX(1f).scaleY(1f).setStartDelay(150).setDuration(420)
                .setInterpolator(new OvershootInterpolator(2.2f)).start();

        ObjectAnimator conf = ObjectAnimator.ofInt(binding.progressResultConfidence, "progress", 0, confidencePct);
        conf.setStartDelay(250);
        conf.setDuration(700);
        conf.setInterpolator(new DecelerateInterpolator());
        conf.start();

        binding.nestedScrollView.post(() -> {
            int targetY = binding.cardResult.getTop() - (int) (8 * getResources().getDisplayMetrics().density);
            binding.nestedScrollView.smoothScrollTo(0, Math.max(0, targetY));
        });
    }

    /** Rozwija / zwija sekcję i podmienia strzałkę w nagłówku. */
    private void toggleSection(View section, android.widget.TextView header) {
        boolean expand = section.getVisibility() != View.VISIBLE;
        section.setVisibility(expand ? View.VISIBLE : View.GONE);
        android.graphics.drawable.Drawable arrow = ContextCompat.getDrawable(this,
                expand ? R.drawable.ic_expand_less : R.drawable.ic_expand_more);
        if (arrow != null) {
            arrow = arrow.mutate();
            arrow.setTint(ContextCompat.getColor(this, R.color.text_secondary));
        }
        header.setCompoundDrawablesRelativeWithIntrinsicBounds(null, null, arrow, null);
    }

    private void runWithGalleryPermission(Runnable exportAction) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q
                || ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE) == PackageManager.PERMISSION_GRANTED) {
            exportAction.run();
        } else {
            pendingGalleryExport = exportAction;
            requestStoragePermissionLauncher.launch(Manifest.permission.WRITE_EXTERNAL_STORAGE);
        }
    }

    private void showClearHistoryConfirmationDialog() {
        new MaterialAlertDialogBuilder(this)
                .setTitle("Wyczyścić historię badań?")
                .setMessage("Spowoduje to trwałe usunięcie wszystkich wpisów z lokalnej bazy SQLite oraz powiązanych plików spektrogramów i nagrań audio.")
                .setPositiveButton("Usuń wszystko", (dialog, which) -> {
                    if (playbackHelper != null) {
                        playbackHelper.stop();
                    }
                    viewModel.clearAllHistory();
                })
                .setNegativeButton("Anuluj", null)
                .show();
    }

    @Override
    protected void onResume() {
        super.onResume();
        // Ekran nie wygasa, gdy aplikacja jest na pierwszym planie (pokaz / demonstracja wyniku)
        getWindow().addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }

    @Override
    protected void onPause() {
        super.onPause();
        if (playbackHelper != null) {
            playbackHelper.stop();
        }
    }

    @Override
    protected void onStop() {
        super.onStop();
        // C8: wyjście do tła anuluje sesję bez finalizeDiagnostic() i bez błędu ERROR.
        // Zmiana konfiguracji (obrót, motyw, multi-window) odtwarza aktywność, ale ViewModel
        // (ViewModelProvider) przeżywa, a obserwatorzy LiveData podpinają się ponownie w onCreate()
        // i dostają bieżący stan: sesji nie anulujemy.
        if (viewModel != null && !isChangingConfigurations()) {
            viewModel.cancelRecording();
        }
        if (playbackHelper != null) {
            playbackHelper.stop();
        }
        getWindow().clearFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        pendingGalleryExport = null;
        if (binding != null) {
            binding.rvHistory.setAdapter(null); // odpina adapter: zamyka wątki miniatur (onDetachedFromRecyclerView)
        }
        if (sessionUi != null) {
            sessionUi.shutdown();
        }
        stopPulseAnimation();
        if (pulseAnimatorSet != null) {
            pulseAnimatorSet.cancel();
            pulseAnimatorSet = null;
        }
        if (playbackHelper != null) {
            playbackHelper.release();
            playbackHelper = null;
        }
    }

    private String formatFaultClassName(String rawClass) {
        if (rawClass == null) return getString(R.string.fault_unknown);
        switch (rawClass.toLowerCase(Locale.US)) {
            case "clicking": return getString(R.string.fault_clicking);
            case "beeping": return getString(R.string.fault_beeping);
            case "scratching": return getString(R.string.fault_scratching);
            default: return getString(R.string.fault_unknown);
        }
    }
}
