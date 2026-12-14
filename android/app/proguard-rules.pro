# Acoustic HDD Sentinel ProGuard Rules

# ONNX Runtime Mobile
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# Keep Data Entities and Models
-keep class com.acoustichddsentinel.data.** { *; }
-keep class com.acoustichddsentinel.ml.** { *; }
-keep class com.acoustichddsentinel.dsp.** { *; }
