---
name: mlx-development
description: Build iOS and macOS apps with Apple MLX — on-device ML, LLM/VLM inference, and training on Apple Silicon. Use when adding MLX or mlx-swift to an Xcode/SPM project, loading or running language models with mlx-swift-lm (ChatSession, loadModelContainer, LLMModelFactory), streaming generation into SwiftUI, managing GPU memory on iPhone, fine-tuning with LoRA, or writing MLXArray/MLXNN code.
---

# MLX Development (iOS / macOS)

MLX is Apple's array framework for machine learning on Apple Silicon: NumPy-like lazy arrays, automatic differentiation, and unified CPU/GPU memory. The Swift stack is layered:

```
Your app
 ├─ MLXLLM / MLXVLM / MLXLMCommon / MLXEmbedders   (package: mlx-swift-lm — LLMs, VLMs, ChatSession)
 └─ MLX / MLXNN / MLXOptimizers / MLXFast          (package: mlx-swift — arrays, layers, training)
     └─ Cmlx → Metal                               (C++ core, GPU)
```

## Hard platform facts (check these first)

- **Apple Silicon only.** Minimums: iOS 17, macOS 14 (mlx-swift-lm; example apps target iOS 17.2+/macOS 14.2+, wired-memory APIs need iOS 18/macOS 15).
- **The iOS simulator CANNOT run MLX.** It lacks the required `MTLGPUFamily`; you'll see `Dispatch Threads with Non-Uniform Threadgroup Size is not supported on this device`. Develop UI in the simulator, but run inference on a physical device or use the **"Mac (Designed for iPad)"** run destination.
- LLM apps on iOS need the **`com.apple.developer.kernel.increased-memory-limit`** entitlement, plus `com.apple.security.network.client` (model downloads) and app sandbox.
- Metal shaders compile at runtime; no special build steps. SwiftPM CLI cannot compile Metal — building the MLX *framework itself* from source needs xcodebuild, but consuming it as a package dependency is fine.

## Project setup

SPM dependencies (Package.swift or Xcode → Add Package):

```swift
.package(url: "https://github.com/ml-explore/mlx-swift", from: "0.31.4"),
.package(url: "https://github.com/ml-explore/mlx-swift-lm", from: "3.0.0"),  // only for LLM/VLM
```

Products: `MLX`, `MLXNN`, `MLXOptimizers`, `MLXFast` (from mlx-swift); `MLXLMCommon`, `MLXLLM`, `MLXVLM`, `MLXEmbedders`, `MLXHuggingFace` (from mlx-swift-lm). Note: `MLXRandom`, `MLXFFT`, `MLXLinalg` are deprecated as separate imports — `import MLX` and use the `MLXRandom.`/`FFT.`/`Linalg.` namespaces.

→ Full setup, entitlements XML, and Info.plist details: [references/project-setup.md](references/project-setup.md)

## The two concepts that prevent most MLX bugs

**1. Lazy evaluation.** Every MLX op records a graph node; nothing computes until `eval()` (explicit) or an implicit eval (`.item()`, printing, saving). Call `eval(...)` once per outer-loop iteration (training step, token, frame) — forgetting it grows the graph unboundedly; calling it per-op wastes GPU scheduling. Batch: `eval(model, optimizer)` not separate calls.

**2. `MLXArray` is intentionally NOT `Sendable`.** Never share arrays across Tasks/actors. Create, compute, `eval()`, and extract Sendable values (`.item(Float.self)`, `.asArray(Float.self)`) inside one isolation domain — typically an actor that owns the model.

→ Details and safe patterns: [references/core-api.md](references/core-api.md)

## LLM / VLM quickstart (mlx-swift-lm 3.x — current API)

⚠️ 3.x changed the loading API. Old 2.x calls like `loadModelContainer(configuration:)` (no downloader) or `HubApi` **no longer exist**. The current pattern:

```swift
import MLXLLM
import MLXLMCommon
import MLXHuggingFace

let container = try await loadModelContainer(
    from: #hubDownloader(),                    // Downloader (macro)
    using: #huggingFaceTokenizerLoader(),      // TokenizerLoader (macro)
    configuration: LLMRegistry.gemma3_1B_qat_4bit
)

let session = ChatSession(container, instructions: "You are a helpful assistant")
let answer = try await session.respond(to: "What is Swift?")

for try await chunk in session.streamResponse(to: "Tell me more") {
    print(chunk, terminator: "")
}
```

`ChatSession` keeps history and KV cache across turns. For raw token IDs, stop reasons, tokens/sec, and tool calls use `session.streamDetails(to:)` which yields `Generation` values. VLM: load via `VLMModelFactory.shared.loadContainer(...)` with `VLMRegistry.*` and pass `images: [.url(imageURL)]` / `.ciImage(...)` to `respond`.

→ Full API (registries, GenerateParameters, tool calling, speculative decoding, 2.x→3.x migration table): [references/llm-integration.md](references/llm-integration.md)

## Memory on iOS — non-negotiable for LLM apps

```swift
MLX.Memory.cacheLimit = 20 * 1024 * 1024   // 20 MB buffer cache — the example apps' baseline
```

iOS jetsam kills over-budget processes. Set a small cache limit at startup, prefer 4-bit quantized models (1–4B parameters on iPhone), quantize the KV cache (`GenerateParameters(kvBits: 4)`), and use `Memory.snapshot()` to measure. The older `GPU.set(cacheLimit:)` spelling is deprecated.

→ Wired-memory tickets, memory policies, model sizing: [references/memory-management.md](references/memory-management.md)

## SwiftUI integration

Stream tokens off the main actor, throttle UI updates (~0.25 s), update state on `@MainActor`, support cancellation, and report download progress from `loadContainer`'s progress callback.

→ Complete patterns from the official example apps: [references/swiftui-patterns.md](references/swiftui-patterns.md)

## Training and LoRA

MLXNN supports full on-device training (`valueAndGrad(model:_:)` + `optimizer.update` + `eval(model, optimizer)`), and `LoRATrain` (in MLXLLM) fine-tunes LLMs on-device from JSONL data.

→ Training loops, Module/@ModuleInfo rules, LoRA workflow: [references/training.md](references/training.md)

## Reference index

| File | When to read |
|------|--------------|
| [project-setup.md](references/project-setup.md) | New project, entitlements, deployment targets, simulator workarounds |
| [core-api.md](references/core-api.md) | MLXArray ops, lazy eval, eval discipline, concurrency, compile() |
| [llm-integration.md](references/llm-integration.md) | Loading models, ChatSession, streaming, VLM, tools, 3.x migration |
| [memory-management.md](references/memory-management.md) | Cache/memory limits, wired memory, jetsam avoidance, model sizing |
| [swiftui-patterns.md](references/swiftui-patterns.md) | Chat UI, token streaming, progress, cancellation, model caching |
| [training.md](references/training.md) | MLXNN training loops, optimizers, LoRA fine-tuning |
