package com.acoustichddsentinel.ui;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.View;

import androidx.annotation.Nullable;

/**
 * Lekki wskaźnik poziomu dźwięku na żywo (przewijany "oscylogram" z pionowych słupków).
 * Wyłącznie prezentacja: przyjmuje znormalizowany poziom 0..1, nie wpływa na DSP ani decyzję.
 */
public class LevelMeterView extends View {

    private static final int BAR_COUNT = 48;

    private final float[] levels = new float[BAR_COUNT];
    private int head = 0;
    private final Paint barPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF rect = new RectF();
    private final float density;

    public LevelMeterView(Context context) {
        this(context, null);
    }

    public LevelMeterView(Context context, @Nullable AttributeSet attrs) {
        this(context, attrs, 0);
    }

    public LevelMeterView(Context context, @Nullable AttributeSet attrs, int defStyleAttr) {
        super(context, attrs, defStyleAttr);
        density = context.getResources().getDisplayMetrics().density;
        barPaint.setStyle(Paint.Style.FILL);
        barPaint.setColor(0xFF00E5FF);
        if (isInEditMode()) {
            for (int i = 0; i < BAR_COUNT; i++) {
                push((float) (0.35 + 0.3 * Math.sin(i * 0.5)));
            }
        }
    }

    /** Dodaje nową próbkę poziomu (0..1) i przewija wykres. */
    public void push(float level) {
        levels[head] = Math.max(0f, Math.min(1f, level));
        head = (head + 1) % BAR_COUNT;
        invalidate();
    }

    public void reset() {
        for (int i = 0; i < BAR_COUNT; i++) {
            levels[i] = 0f;
        }
        head = 0;
        invalidate();
    }

    public void setBarColor(int color) {
        if (barPaint.getColor() != color) {
            barPaint.setColor(color);
            invalidate();
        }
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        float w = getWidth() - getPaddingLeft() - getPaddingRight();
        float h = getHeight() - getPaddingTop() - getPaddingBottom();
        if (w <= 0 || h <= 0) {
            return;
        }
        float slot = w / BAR_COUNT;
        float barW = Math.max(2f * density, slot * 0.6f);
        float radius = barW / 2f;
        float minH = 3f * density;
        float centerY = getPaddingTop() + h / 2f;
        int baseAlpha = barPaint.getAlpha();

        for (int i = 0; i < BAR_COUNT; i++) {
            // Najstarsza próbka po lewej, najnowsza po prawej
            float level = levels[(head + i) % BAR_COUNT];
            float barH = Math.max(minH, level * h);
            float left = getPaddingLeft() + i * slot + (slot - barW) / 2f;
            rect.set(left, centerY - barH / 2f, left + barW, centerY + barH / 2f);
            // Starsze słupki lekko wygaszone - efekt przewijania
            barPaint.setAlpha((int) (baseAlpha * (0.35f + 0.65f * (i + 1) / (float) BAR_COUNT)));
            canvas.drawRoundRect(rect, radius, radius, barPaint);
        }
        barPaint.setAlpha(baseAlpha);
    }
}
