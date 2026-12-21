package com.acoustichddsentinel.ml;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

import org.junit.Test;

public class ClassOrderValidatorTest {

    private static final String[] ORDER = {"beeping", "clicking", "normal", "scratching"};

    @Test
    public void parsesIndexOrderNotFileOrder() {
        String json = "{\n  \"2\": \"normal\",\n  \"0\": \"beeping\",\n  \"3\": \"scratching\",\n  \"1\": \"clicking\"\n}";
        assertArrayEquals(ORDER, ClassOrderValidator.parseClassesJson(json));
    }

    @Test
    public void matchingOrderPasses() {
        ClassOrderValidator.assertClassOrder(
                "{\"0\":\"beeping\",\"1\":\"clicking\",\"2\":\"normal\",\"3\":\"scratching\"}", ORDER);
    }

    @Test
    public void swappedOrderThrowsWithBothOrders() {
        try {
            ClassOrderValidator.assertClassOrder(
                    "{\"0\":\"clicking\",\"1\":\"beeping\",\"2\":\"normal\",\"3\":\"scratching\"}", ORDER);
            fail("expected IllegalStateException");
        } catch (IllegalStateException e) {
            assertTrue(e.getMessage(), e.getMessage().contains("[clicking, beeping, normal, scratching]"));
            assertTrue(e.getMessage(), e.getMessage().contains("[beeping, clicking, normal, scratching]"));
        }
    }

    @Test(expected = IllegalStateException.class)
    public void extraClassThrows() {
        ClassOrderValidator.assertClassOrder(
                "{\"0\":\"beeping\",\"1\":\"clicking\",\"2\":\"normal\",\"3\":\"scratching\",\"4\":\"other\"}", ORDER);
    }

    @Test(expected = IllegalStateException.class)
    public void gapInIndicesThrows() {
        ClassOrderValidator.parseClassesJson("{\"0\":\"beeping\",\"2\":\"normal\"}");
    }

    @Test(expected = IllegalStateException.class)
    public void duplicateIndexThrows() {
        ClassOrderValidator.parseClassesJson("{\"0\":\"beeping\",\"0\":\"clicking\"}");
    }

    @Test(expected = IllegalStateException.class)
    public void emptyThrows() {
        ClassOrderValidator.parseClassesJson("  ");
    }

    @Test(expected = IllegalStateException.class)
    public void nonIndexedJsonThrows() {
        ClassOrderValidator.parseClassesJson("[\"beeping\", \"clicking\"]");
    }

    /** Shipped asset must match every hardcoded class order (Legacy, AcousticClassifier, Alternative). */
    @Test
    public void shippedAssetMatchesHardcodedOrders() throws IOException {
        Path asset = Paths.get("src/main/assets/classes.json");
        if (!Files.exists(asset)) {
            asset = Paths.get("app/src/main/assets/classes.json");
        }
        String json = new String(Files.readAllBytes(asset), StandardCharsets.UTF_8);
        ClassOrderValidator.assertClassOrder(json, LegacyCnnDetector.CLASS_NAMES);
        ClassOrderValidator.assertClassOrder(json, AcousticClassifier.CLASS_NAMES);
        ClassOrderValidator.assertClassOrder(json, AlternativeCnnDetector.FOUR_CLASSES);
        assertEquals(4, ClassOrderValidator.parseClassesJson(json).length);
    }
}
