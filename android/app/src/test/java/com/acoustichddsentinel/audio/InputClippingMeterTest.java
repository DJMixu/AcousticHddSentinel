package com.acoustichddsentinel.audio;

import org.junit.Test;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

public class InputClippingMeterTest {

    @Test
    public void countsOnlySamplesAtOrAboveClipLevelBothPolarities() {
        InputClippingMeter m = new InputClippingMeter();
        short[] buf = new short[]{0, 32699, 32700, 32767, -32699, -32700, -32768, 1000};
        m.accumulate(buf, buf.length);
        assertEquals(4L, m.getClippedSamples());
        assertEquals(8L, m.getTotalSamples());
    }

    @Test
    public void respectsCountArgument() {
        InputClippingMeter m = new InputClippingMeter();
        m.accumulate(new short[]{32767, 32767, 32767}, 1);
        assertEquals(1L, m.getClippedSamples());
        assertEquals(1L, m.getTotalSamples());
    }

    @Test
    public void warningThresholdIsFractionOfSamples() {
        InputClippingMeter m = new InputClippingMeter();
        short[] quiet = new short[9_990];
        m.accumulate(quiet, quiet.length);
        short[] one = new short[]{32767};
        for (int i = 0; i < 9; i++) {
            m.accumulate(one, 1);
        }
        assertFalse("9/9999 < 0.1%", m.isWarning());
        m.accumulate(one, 1);
        assertTrue("10/10000 >= 0.1%", m.isWarning());
    }

    @Test
    public void emptyMeterHasNoWarning() {
        InputClippingMeter m = new InputClippingMeter();
        assertFalse(m.isWarning());
        assertEquals(0.0f, m.getClippedFraction(), 0.0f);
    }
}
