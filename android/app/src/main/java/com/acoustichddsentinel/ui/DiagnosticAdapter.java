package com.acoustichddsentinel.ui;

import android.app.Activity;
import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.os.Handler;
import android.os.Looper;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.ImageButton;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.collection.LruCache;
import androidx.core.content.ContextCompat;
import androidx.recyclerview.widget.DiffUtil;
import androidx.recyclerview.widget.RecyclerView;

import com.acoustichddsentinel.R;
import com.acoustichddsentinel.audio.AudioPlaybackHelper;
import com.acoustichddsentinel.audio.SessionLabelStore;
import com.acoustichddsentinel.data.DiagnosticModel;

import java.io.File;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;

/**
 * Adapter widoku listy historii diagnoz (RecyclerView.Adapter).
 * Obsługuje:
 * - Odtwarzanie zarejestrowanych wycinków audio (Play/Stop za pomocą AudioPlaybackHelper) z celowanym notifyItemChanged.
 * - Rozwijany panel szczegółów z asynchronicznym dekodowaniem spektrogramów PNG i cache LruCache (tylko dla rozwiniętych kart).
 * - Brak operacji plikowych (File.exists / BitmapFactory.decodeFile) na wątku UI.
 */
public class DiagnosticAdapter extends RecyclerView.Adapter<DiagnosticAdapter.ViewHolder> {

    public interface OnItemActionListener {
        void onDeleteClick(DiagnosticModel item);
        void onItemClick(DiagnosticModel item);
        default void onPlayAudioClick(DiagnosticModel item) {}
        default void onExportSpectrogramClick(DiagnosticModel item) {}
        /** Etykieta użytkownika surowej sesji (holdout z telefonu). */
        default void onSessionLabelClick(DiagnosticModel item) {}
    }

    private final List<DiagnosticModel> items = new ArrayList<>();
    private final Set<Long> expandedItemIds = new HashSet<>();
    private final OnItemActionListener listener;
    private final LruCache<String, Bitmap> spectrogramCache;
    private final Handler mainHandler;
    private AudioPlaybackHelper playbackHelper;
    private ExecutorService bitmapExecutor;
    private String lastPlayingPath;

    public DiagnosticAdapter(OnItemActionListener listener) {
        this(listener, null);
    }

    public DiagnosticAdapter(OnItemActionListener listener, @Nullable AudioPlaybackHelper playbackHelper) {
        this.listener = listener;
        this.playbackHelper = playbackHelper;
        this.spectrogramCache = createSpectrogramCache();
        this.mainHandler = new Handler(Looper.getMainLooper());
    }

    private static LruCache<String, Bitmap> createSpectrogramCache() {
        long maxMemoryKb = Runtime.getRuntime().maxMemory() / 1024L;
        int cacheSizeKb = (int) Math.max(1024L, Math.min(maxMemoryKb / 16L, 8L * 1024L));
        return new LruCache<String, Bitmap>(cacheSizeKb) {
            @Override
            protected int sizeOf(@NonNull String key, @NonNull Bitmap bitmap) {
                return Math.max(1, bitmap.getByteCount() / 1024);
            }
        };
    }

    private synchronized ExecutorService getBitmapExecutor() {
        if (bitmapExecutor == null || bitmapExecutor.isShutdown()) {
            bitmapExecutor = Executors.newFixedThreadPool(2);
        }
        return bitmapExecutor;
    }

    public void setAudioPlaybackHelper(AudioPlaybackHelper playbackHelper) {
        this.playbackHelper = playbackHelper;
        if (lastPlayingPath != null) {
            notifyItemChangedByAudioPath(lastPlayingPath);
            lastPlayingPath = null;
        }
    }

    public void submitList(List<DiagnosticModel> newItems) {
        DiffUtil.DiffResult diffResult = DiffUtil.calculateDiff(new DiffUtil.Callback() {
            @Override
            public int getOldListSize() {
                return items.size();
            }

            @Override
            public int getNewListSize() {
                return newItems != null ? newItems.size() : 0;
            }

            @Override
            public boolean areItemsTheSame(int oldItemPosition, int newItemPosition) {
                return items.get(oldItemPosition).getId() == newItems.get(newItemPosition).getId();
            }

            @Override
            public boolean areContentsTheSame(int oldItemPosition, int newItemPosition) {
                DiagnosticModel oldItem = items.get(oldItemPosition);
                DiagnosticModel newItem = newItems.get(newItemPosition);
                return oldItem.getId() == newItem.getId()
                        && oldItem.getTimestamp() == newItem.getTimestamp()
                        && oldItem.hasAnomaly() == newItem.hasAnomaly()
                        && Float.compare(oldItem.getConfidence(), newItem.getConfidence()) == 0
                        && String.valueOf(oldItem.getAudioPath()).equals(String.valueOf(newItem.getAudioPath()));
            }
        });

        items.clear();
        if (newItems != null) {
            items.addAll(newItems);
        }
        try {
            diffResult.dispatchUpdatesTo(this);
        } catch (NullPointerException ignored) {
            // W środowisku testów jednostkowych JVM bez zainicjalizowanego mObservers
        }
    }

    @NonNull
    @Override
    public ViewHolder onCreateViewHolder(@NonNull ViewGroup parent, int viewType) {
        View view = LayoutInflater.from(parent.getContext())
                .inflate(R.layout.item_diagnostic_history, parent, false);
        return new ViewHolder(view);
    }

    @Override
    public void onBindViewHolder(@NonNull ViewHolder holder, int position) {
        DiagnosticModel item = items.get(position);
        Context context = holder.itemView.getContext();

        holder.tvHddName.setText(item.getHddName());
        holder.tvDate.setText(item.getFormattedDate());

        boolean isAmbient = !item.hasAnomaly() && "ambient".equalsIgnoreCase(item.getPredictedClass());
        if (isAmbient) {
            // M6: nie wyświetlaj mylącego probNormal jako pewności dla szumu tła / braku dysku
            holder.tvConfidence.setVisibility(View.GONE);
        } else {
            holder.tvConfidence.setVisibility(View.VISIBLE);
            holder.tvConfidence.setText(String.format(Locale.US, "• pewność %.0f%%", item.getConfidence() * 100.0f));
        }

        int verdictColorRes;
        int chipBgRes;
        int chipTextRes;
        int iconRes;
        String detail;
        if (item.hasAnomaly()) {
            verdictColorRes = R.color.verdict_fault;
            chipBgRes = R.drawable.bg_chip_fault;
            chipTextRes = R.string.chip_fault;
            iconRes = R.drawable.ic_warning;
            detail = faultTypeLabel(context, item.getPredictedClass());
        } else if (isAmbient) {
            verdictColorRes = R.color.verdict_ambient;
            chipBgRes = R.drawable.bg_chip_ambient;
            chipTextRes = R.string.chip_ambient;
            iconRes = R.drawable.ic_info;
            detail = context.getString(R.string.history_ambient_detail);
        } else {
            verdictColorRes = R.color.verdict_normal;
            chipBgRes = R.drawable.bg_chip_normal;
            chipTextRes = R.string.chip_normal;
            iconRes = R.drawable.ic_check_circle;
            detail = context.getString(MainViewModel.hasUnconfirmedFault(item.getRecommendation())
                    ? R.string.verdict_unconfirmed_subtitle : R.string.verdict_normal_subtitle);
        }
        int verdictColor = ContextCompat.getColor(context, verdictColorRes);
        holder.tvBadge.setText(chipTextRes);
        holder.tvBadge.setBackground(ContextCompat.getDrawable(context, chipBgRes));
        holder.tvBadge.setTextColor(ContextCompat.getColor(context, R.color.verdict_on));
        if (holder.viewStripe != null) {
            holder.viewStripe.setBackgroundColor(verdictColor);
        }
        if (holder.ivIcon != null) {
            holder.ivIcon.setImageResource(iconRes);
            holder.ivIcon.setImageTintList(ColorStateList.valueOf(verdictColor));
        }
        if (holder.tvVerdictDetail != null) {
            holder.tvVerdictDetail.setText(detail);
        }

        // Konfiguracja przycisku odtwarzania audio WAV (bez File.exists() na wątku UI - H11)
        String audioPath = item.getAudioPath();
        boolean hasAudio = audioPath != null && !audioPath.trim().isEmpty();

        if (hasAudio) {
            holder.btnPlayAudio.setVisibility(View.VISIBLE);
            boolean isThisPlaying = playbackHelper != null && playbackHelper.isPlaying(audioPath);
            holder.btnPlayAudio.setImageResource(isThisPlaying ? R.drawable.ic_audio_stop : R.drawable.ic_audio_play);

            holder.btnPlayAudio.setOnClickListener(v -> {
                if (playbackHelper != null) {
                    String prevPath = lastPlayingPath;
                    playbackHelper.togglePlayback(audioPath, new AudioPlaybackHelper.PlaybackEventListener() {
                        @Override
                        public void onPlaybackStarted(String filePath) {
                            String oldPath = lastPlayingPath;
                            lastPlayingPath = filePath;
                            if (oldPath != null && !oldPath.equals(filePath)) {
                                notifyItemChangedByAudioPath(oldPath);
                            }
                            notifyItemChangedByAudioPath(filePath);
                        }

                        @Override
                        public void onPlaybackStopped(String filePath) {
                            if (filePath != null && filePath.equals(lastPlayingPath)) {
                                lastPlayingPath = null;
                            }
                            notifyItemChangedByAudioPath(filePath);
                        }

                        @Override
                        public void onPlaybackCompleted(String filePath) {
                            if (filePath != null && filePath.equals(lastPlayingPath)) {
                                lastPlayingPath = null;
                            }
                            notifyItemChangedByAudioPath(filePath);
                        }

                        @Override
                        public void onPlaybackError(String filePath, String errorMessage) {
                            if (filePath != null && filePath.equals(lastPlayingPath)) {
                                lastPlayingPath = null;
                            }
                            notifyItemChangedByAudioPath(filePath);
                            if (context instanceof Activity) {
                                Toast.makeText(context, errorMessage, Toast.LENGTH_SHORT).show();
                            }
                        }
                    });
                    // Natychmiastowa aktualizacja stanu przygotowania (prepareAsync)
                    if (prevPath != null && !prevPath.equals(audioPath)) {
                        notifyItemChangedByAudioPath(prevPath);
                    }
                    notifyItemChangedByAudioPath(audioPath);
                }
                if (listener != null) {
                    listener.onPlayAudioClick(item);
                }
            });
        } else {
            holder.btnPlayAudio.setVisibility(View.GONE);
            holder.btnPlayAudio.setOnClickListener(null);
        }

        // Rozwijana sekcja szczegółów
        boolean isExpanded = expandedItemIds.contains(item.getId());
        holder.layoutDetails.setVisibility(isExpanded ? View.VISIBLE : View.GONE);

        holder.tvCrestFactor.setText(String.format(Locale.US, "Crest: %.2f", item.getCrestFactor()));
        holder.tvDuration.setText(String.format(Locale.US, "Czas: %.1fs", item.getScanDurationS()));
        holder.tvPeakRms.setText(String.format(Locale.US, "RMS: %.3f", item.getPeakRms()));

        holder.tvProbNormal.setText(String.format(Locale.US, "Sprawny: %.0f%%", item.getProbNormal() * 100.0f));
        holder.tvProbClicking.setText(String.format(Locale.US, "Klikanie: %.0f%%", item.getProbClicking() * 100.0f));
        holder.tvProbBeeping.setText(String.format(Locale.US, "Pikanie: %.0f%%", item.getProbBeeping() * 100.0f));
        holder.tvProbScratching.setText(String.format(Locale.US, "Tarcie: %.0f%%", item.getProbScratching() * 100.0f));

        if (item.getRecommendation() != null && !item.getRecommendation().trim().isEmpty()) {
            holder.tvRecommendation.setVisibility(View.VISIBLE);
            holder.tvRecommendation.setText("Zalecenie: " + item.getRecommendation());
        } else {
            holder.tvRecommendation.setVisibility(View.GONE);
        }

        // Etykieta sesji: tylko gdy istnieje plik metadanych surowej sesji (sprawdzane dla rozwiniętych kart)
        boolean hasSession = isExpanded && SessionLabelStore.metadataFile(item.getAudioPath()) != null;
        holder.btnSessionLabel.setVisibility(hasSession ? View.VISIBLE : View.GONE);
        holder.btnSessionLabel.setOnClickListener(hasSession ? v -> {
            if (listener != null) {
                listener.onSessionLabelClick(item);
            }
        } : null);

        // Konfiguracja podglądu spektrogramu Mel (asynchronicznie z LruCache WYŁĄCZNIE dla rozwiniętych kart - H11)
        bindSpectrogramPreview(holder, item, isExpanded);

        holder.btnDelete.setOnClickListener(v -> {
            if (listener != null) {
                listener.onDeleteClick(item);
            }
        });

        holder.itemView.setOnClickListener(v -> {
            long itemId = item.getId();
            if (expandedItemIds.contains(itemId)) {
                expandedItemIds.remove(itemId);
            } else {
                expandedItemIds.add(itemId);
            }
            int adapterPos = holder.getAdapterPosition();
            if (adapterPos != RecyclerView.NO_POSITION) {
                try {
                    notifyItemChanged(adapterPos);
                } catch (NullPointerException ignored) {
                }
            }

            if (listener != null) {
                listener.onItemClick(item);
            }
        });
    }

    private void bindSpectrogramPreview(@NonNull ViewHolder holder, @NonNull DiagnosticModel item, boolean isExpanded) {
        String specPath = item.getSpectrogramPath();
        if (!isExpanded) {
            holder.ivSpectrogram.setTag(null);
            holder.ivSpectrogram.setImageBitmap(null);
            holder.ivSpectrogram.setVisibility(View.GONE);
            holder.tvNoSpectrogram.setVisibility(View.GONE);
            holder.btnSaveSpectrogram.setVisibility(View.GONE);
            holder.btnSaveSpectrogram.setOnClickListener(null);
            return;
        }

        if (specPath == null || specPath.trim().isEmpty()) {
            holder.ivSpectrogram.setTag(null);
            holder.ivSpectrogram.setImageBitmap(null);
            holder.ivSpectrogram.setVisibility(View.GONE);
            holder.tvNoSpectrogram.setVisibility(View.VISIBLE);
            holder.btnSaveSpectrogram.setVisibility(View.GONE);
            holder.btnSaveSpectrogram.setOnClickListener(null);
            return;
        }

        holder.ivSpectrogram.setTag(specPath);
        holder.btnSaveSpectrogram.setOnClickListener(v -> {
            if (listener != null) {
                listener.onExportSpectrogramClick(item);
            }
        });

        Bitmap cachedBitmap = spectrogramCache.get(specPath);
        if (cachedBitmap != null && !cachedBitmap.isRecycled()) {
            holder.ivSpectrogram.setImageBitmap(cachedBitmap);
            holder.ivSpectrogram.setVisibility(View.VISIBLE);
            holder.tvNoSpectrogram.setVisibility(View.GONE);
            holder.btnSaveSpectrogram.setVisibility(View.VISIBLE);
            return;
        }

        holder.ivSpectrogram.setImageBitmap(null);
        holder.ivSpectrogram.setVisibility(View.GONE);
        holder.tvNoSpectrogram.setVisibility(View.GONE);
        holder.btnSaveSpectrogram.setVisibility(View.GONE);

        try {
            getBitmapExecutor().execute(() -> {
                Bitmap decoded = null;
                File specFile = new File(specPath);
                if (specFile.exists() && specFile.isFile()) {
                    decoded = BitmapFactory.decodeFile(specPath);
                    if (decoded != null) {
                        spectrogramCache.put(specPath, decoded);
                    }
                }
                final Bitmap finalBitmap = decoded;
                mainHandler.post(() -> {
                    if (!specPath.equals(holder.ivSpectrogram.getTag())) {
                        return;
                    }
                    if (finalBitmap != null) {
                        holder.ivSpectrogram.setImageBitmap(finalBitmap);
                        holder.ivSpectrogram.setVisibility(View.VISIBLE);
                        holder.tvNoSpectrogram.setVisibility(View.GONE);
                        holder.btnSaveSpectrogram.setVisibility(View.VISIBLE);
                    } else {
                        holder.ivSpectrogram.setImageBitmap(null);
                        holder.ivSpectrogram.setVisibility(View.GONE);
                        holder.tvNoSpectrogram.setVisibility(View.VISIBLE);
                        holder.btnSaveSpectrogram.setVisibility(View.GONE);
                    }
                });
            });
        } catch (RejectedExecutionException ignored) {
            // Adapter został odłączony w trakcie zlecania dekodowania
        }
    }

    private static String faultTypeLabel(Context context, @Nullable String rawClass) {
        if (rawClass == null) {
            return context.getString(R.string.fault_unknown);
        }
        switch (rawClass.toLowerCase(Locale.US)) {
            case "clicking": return context.getString(R.string.fault_clicking);
            case "beeping": return context.getString(R.string.fault_beeping);
            case "scratching": return context.getString(R.string.fault_scratching);
            default: return context.getString(R.string.fault_unknown);
        }
    }

    int findPositionByAudioPath(@Nullable String filePath) {
        if (filePath == null) {
            return RecyclerView.NO_POSITION;
        }
        for (int i = 0; i < items.size(); i++) {
            if (filePath.equals(items.get(i).getAudioPath())) {
                return i;
            }
        }
        return RecyclerView.NO_POSITION;
    }

    private void notifyItemChangedByAudioPath(@Nullable String filePath) {
        int index = findPositionByAudioPath(filePath);
        if (index != RecyclerView.NO_POSITION) {
            try {
                notifyItemChanged(index);
            } catch (NullPointerException ignored) {
                // W środowisku testów jednostkowych JVM bez zainicjalizowanego mObservers
            }
        }
    }

    LruCache<String, Bitmap> getSpectrogramCache() {
        return spectrogramCache;
    }

    @Override
    public void onViewRecycled(@NonNull ViewHolder holder) {
        super.onViewRecycled(holder);
        holder.btnPlayAudio.setOnClickListener(null);
        holder.btnDelete.setOnClickListener(null);
        holder.itemView.setOnClickListener(null);
        holder.btnSaveSpectrogram.setOnClickListener(null);
        holder.ivSpectrogram.setTag(null);
        holder.ivSpectrogram.setImageBitmap(null);
    }

    @Override
    public void onDetachedFromRecyclerView(@NonNull RecyclerView recyclerView) {
        super.onDetachedFromRecyclerView(recyclerView);
        if (playbackHelper != null) {
            playbackHelper.stop();
        }
        synchronized (this) {
            if (bitmapExecutor != null) {
                bitmapExecutor.shutdownNow();
                bitmapExecutor = null;
            }
        }
        mainHandler.removeCallbacksAndMessages(null);
        spectrogramCache.evictAll();
    }

    @Override
    public int getItemCount() {
        return items.size();
    }

    static class ViewHolder extends RecyclerView.ViewHolder {
        final TextView tvHddName;
        final TextView tvDate;
        final TextView tvConfidence;
        final TextView tvBadge;
        final View viewStripe;
        final ImageView ivIcon;
        final TextView tvVerdictDetail;
        final ImageButton btnPlayAudio;
        final ImageButton btnDelete;

        final View layoutDetails;
        final TextView tvCrestFactor;
        final TextView tvDuration;
        final TextView tvPeakRms;
        final TextView tvProbNormal;
        final TextView tvProbClicking;
        final TextView tvProbBeeping;
        final TextView tvProbScratching;
        final TextView tvRecommendation;
        final ImageView ivSpectrogram;
        final TextView tvNoSpectrogram;
        final View btnSaveSpectrogram;
        final View btnSessionLabel;

        ViewHolder(@NonNull View itemView) {
            super(itemView);
            tvHddName = itemView.findViewById(R.id.tvHistoryHddName);
            tvDate = itemView.findViewById(R.id.tvHistoryDate);
            tvConfidence = itemView.findViewById(R.id.tvHistoryConfidence);
            tvBadge = itemView.findViewById(R.id.tvHistoryBadge);
            viewStripe = itemView.findViewById(R.id.viewHistoryStripe);
            ivIcon = itemView.findViewById(R.id.ivHistoryIcon);
            tvVerdictDetail = itemView.findViewById(R.id.tvHistoryVerdictDetail);
            btnPlayAudio = itemView.findViewById(R.id.btnHistoryPlayAudio);
            btnDelete = itemView.findViewById(R.id.btnHistoryDelete);

            layoutDetails = itemView.findViewById(R.id.layoutHistoryDetails);
            tvCrestFactor = itemView.findViewById(R.id.tvHistoryCrestFactor);
            tvDuration = itemView.findViewById(R.id.tvHistoryDuration);
            tvPeakRms = itemView.findViewById(R.id.tvHistoryPeakRms);
            tvProbNormal = itemView.findViewById(R.id.tvHistoryProbNormal);
            tvProbClicking = itemView.findViewById(R.id.tvHistoryProbClicking);
            tvProbBeeping = itemView.findViewById(R.id.tvHistoryProbBeeping);
            tvProbScratching = itemView.findViewById(R.id.tvHistoryProbScratching);
            tvRecommendation = itemView.findViewById(R.id.tvHistoryRecommendation);
            ivSpectrogram = itemView.findViewById(R.id.ivHistorySpectrogram);
            tvNoSpectrogram = itemView.findViewById(R.id.tvHistoryNoSpectrogram);
            btnSaveSpectrogram = itemView.findViewById(R.id.btnHistorySaveSpectrogram);
            btnSessionLabel = itemView.findViewById(R.id.btnHistorySessionLabel);
        }
    }
}
