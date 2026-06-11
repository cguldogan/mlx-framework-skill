# Project Setup for MLX on iOS / macOS

## Requirements

| Requirement | Value |
|---|---|
| Hardware | Apple Silicon (M-series Mac, A17 Pro+ iPhone recommended for LLMs) |
| iOS / iPadOS | 17.0+ (mlx-swift-lm; example apps use 17.2+) |
| macOS | 14.0+ (Sonoma) |
| visionOS / tvOS | 1.0+ / 17.0+ |
| Wired-memory APIs (`WiredMemoryTicket`) | iOS 18 / macOS 15 |
| iOS Simulator | **Not supported for inference** (Metal GPU family missing) |

## Swift Package dependencies

```swift
// Package.swift
dependencies: [
    .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.31.4"),
    // Only if using language/vision models:
    .package(url: "https://github.com/ml-explore/mlx-swift-lm", from: "3.0.0"),
],
targets: [
    .target(name: "MyApp", dependencies: [
        .product(name: "MLX", package: "mlx-swift"),
        .product(name: "MLXNN", package: "mlx-swift"),
        .product(name: "MLXOptimizers", package: "mlx-swift"),
        .product(name: "MLXLLM", package: "mlx-swift-lm"),
        .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
        .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
    ])
]
```

Product map:

- **mlx-swift**: `MLX` (arrays, ops, FFT/Linalg/Random namespaces, memory APIs), `MLXNN` (layers, losses), `MLXOptimizers` (SGD/Adam/AdamW/Lion/…), `MLXFast` (custom Metal kernels).
- **mlx-swift-lm**: `MLXLMCommon` (ChatSession, ModelContainer, GenerateParameters, KV cache), `MLXLLM` (LLM implementations + `LLMRegistry` + `LoRATrain`), `MLXVLM` (vision models + `VLMRegistry`), `MLXEmbedders`, `MLXHuggingFace` (the `#hubDownloader()` / `#huggingFaceTokenizerLoader()` macros).

Do NOT import `MLXRandom`, `MLXFFT`, or `MLXLinalg` as separate modules — deprecated. `import MLX` provides `MLXRandom.uniform(...)`, `FFT.fft(...)`, `Linalg.inv(...)` namespaces.

## Entitlements (iOS LLM/VLM apps)

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <!-- Essential: lifts the jetsam memory ceiling for model weights -->
    <key>com.apple.developer.kernel.increased-memory-limit</key>
    <true/>
    <key>com.apple.security.app-sandbox</key>
    <true/>
    <!-- Required to download models from Hugging Face -->
    <key>com.apple.security.network.client</key>
    <true/>
</dict>
</plist>
```

Without `increased-memory-limit`, multi-GB model weights will get the process jetsammed on most iPhones. Small models (e.g. MNIST-scale) don't need it.

## iOS Simulator: what works and what doesn't

MLX requires a modern `MTLGPUFamily` that the simulator does not provide. Attempting inference fails with:

```
Dispatch Threads with Non-Uniform Threadgroup Size is not supported on this device
```

Strategies (from Apple's official docs):

1. **Physical device** for anything that evaluates an MLXArray.
2. **"Mac (Designed for iPad)"** run destination — runs the iPad app on macOS with a real Metal GPU. Best day-to-day dev loop.
3. **Multiplatform app** — develop/debug the shared code as a macOS target, test iOS on device.
4. Simulator is fine for **UI-only** work; guard MLX calls so previews/simulator don't execute them.

## App startup configuration

Set the GPU buffer-cache limit once, early (e.g. in `App.init` or before first model load):

```swift
import MLX

MLX.Memory.cacheLimit = 20 * 1024 * 1024   // 20 MB — baseline from Apple's example apps
```

## Model storage location

Downloaded models are multi-GB; put them in caches, not Documents (avoids iCloud backup and storage complaints):

```swift
import Hub  // via the HuggingFace integration

#if os(macOS)
let downloadBase = URL.downloadsDirectory.appending(path: "huggingface")
#else
let downloadBase = URL.cachesDirectory.appending(path: "huggingface")
#endif
```

The `#hubDownloader()` macro uses sensible defaults; customize via `HubClient` when you need a specific location.

## Release builds

- `DEBUG_INFORMATION_FORMAT = dwarf-with-dsym` in Release for crash symbolication.
- Metal shaders compile at runtime — nothing extra to bundle.
- Set your Team on the app target; the increased-memory entitlement requires a real signing identity.
- App Review: model downloads after install are permitted; declare network use. Consider download-on-first-launch UX with progress (see swiftui-patterns.md).
