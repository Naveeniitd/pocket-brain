// The FastVLM-specific model code (Apple's Core ML vision encoder path, with our
// timing and feature-reuse additions) was written against mlx-swift-examples
// 2.21. It is parked in app/FastVLM-old-2.21/ and is not compiled.
// Since 2026-12-05 the app loads every model through mlx-swift-lm's own
// implementations (FastVLM, LFM3-VL, Qwen3-VL, ...).
import Foundation

public enum FastVLMPlaceholder {}
