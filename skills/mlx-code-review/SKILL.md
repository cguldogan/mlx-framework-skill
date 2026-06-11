---
name: mlx-code-review
description: Review checklist for code using Apple MLX (mlx-swift, mlx-swift-lm) in iOS/macOS apps — eval discipline, memory-limit hygiene, MLXArray Sendable violations, deprecated APIs, obsolete 2.x mlx-swift-lm calls, and iOS-specific pitfalls. Use when reviewing PRs or diffs that touch MLX, MLXArray, MLXNN, ChatSession, model loading, or on-device inference code.
---

# MLX Code Review

Review findings ordered by severity. For each finding, cite the line, explain the consequence, and give the concrete fix.

## 🔴 Correctness / crash bugs

**1. MLXArray crossing isolation domains.** `MLXArray` is not `Sendable` — an array created in one Task/actor and used in another is a data race (and a compile error under strict concurrency, often silenced with `@unchecked Sendable` wrappers; treat those as red flags). Fix: keep arrays inside one actor; pass `[Float]`/scalars across boundaries; for LLMs use `ModelContainer.perform { }`.

**2. Missing `eval()` in loops.** A training/generation/processing loop with no `eval(...)` (or implicit eval) per iteration accumulates the entire compute graph → unbounded memory growth, eventual jetsam/OOM. Look for: `optimizer.update` without a following `eval(model, optimizer)`; accumulating arrays across iterations.

**3. MLX evaluated on the iOS simulator path.** Any code path that can run MLX inference in the simulator (or SwiftUI previews) will crash (`Dispatch Threads with Non-Uniform Threadgroup Size...`). Fix: capability-guard, run on device or "Mac (Designed for iPad)".

**4. Missing `increased-memory-limit` entitlement** in an iOS app loading LLM/VLM weights → jetsam kill on device, works in development on Mac. Check the `.entitlements` file when model loading is added.

**5. 2.x mlx-swift-lm API against a 3.x dependency.** `loadModelContainer(configuration:)` without `from:`/`using:`, `HubApi`, `defaultHubApi`, `loadTokenizer(...)`, `decode(tokens:)`, `preparePrompt` — none exist in 3.x. (If Package.swift pins 2.x, these are fine — check the resolved version first.)

**6. `@ModuleInfo` missing on child modules.** Parameters of un-annotated sub-modules are invisible to `update`/`quantize`/optimizers — model silently doesn't train/quantize those layers.

**7. `.item()` / `.asArray()` on unevaluated shared state in concurrent code**, or `.item()` inside `compile()`-d functions (side effects break compilation purity).

## 🟠 Memory & iOS-specific

**8. No `Memory.cacheLimit` set in an iOS app** doing inference. Baseline: `20 * 1024 * 1024` at startup (32 MB for training). Default limits are Mac-tuned.

**9. Unbounded KV cache in chat.** Long conversations grow the KV cache linearly. Recommend `GenerateParameters(maxKVSize:, kvBits: 4)` on iOS.

**10. Multiple models resident simultaneously** without need (e.g. old container retained while switching models, NSCache with no eviction reaction). Recommend releasing + `Memory.clearCache()` before loading the next model.

**11. Models stored under Documents/** (iCloud backup, storage UI complaints) instead of Caches — and multi-GB downloads with no user-facing progress/consent.

**12. Full-precision (Float32) weights on device** where Float16 or 4-bit quantization is available.

## 🟡 Performance

**13. Per-op or per-token `eval()`** — GPU scheduling overhead dominates; batch to one eval per outer iteration. Conversely `.item()` in hot loops forces sync evals.

**14. UI updated per token.** Streaming UIs should throttle to ~0.25 s batches (`_throttle(for:reducing:)` or accumulate-then-publish). Per-chunk `@MainActor` hops with single characters are a smell.

**15. `valueAndGrad(model:_:)` re-created every step**, or `compile()` applied to closures over models/optimizers (unsupported — only pure array functions).

**16. Blocking the main actor** with model loading or generation (`try await` directly in a button action on `@MainActor` without a detached/service layer is fine *only* because the APIs are async — flag synchronous `eval` of big graphs on the main actor).

**17. No cancellation path** for generation (`Task` not stored / no stop button) — battery + UX issue.

## 🔵 API hygiene (deprecated spellings)

Flag these; they still compile with warnings:

| Found in diff | Should be |
|---|---|
| `import MLXRandom` / `MLXFFT` / `MLXLinalg` | `import MLX` + namespaces |
| `GPU.set(cacheLimit:)` / `GPU.snapshot()` / `GPU.clearCache()` | `Memory.cacheLimit =` / `Memory.snapshot()` / `Memory.clearCache()` |
| `GPU.withWiredLimit` / `Memory.withWiredLimit` | `WiredMemoryTicket.withWiredLimit` |
| `addmm`, `repeat`, `logSoftMax`, `SoftMax`, `LogSoftMax` | `addMM`, `repeated`, `logSoftmax`, `Softmax`, `LogSoftmax` |
| `QuantizedLinear(linear)` | `quantize(model:groupSize:bits:)` |
| `Device.default` / `Device.setDefault` | `Device.defaultDevice()` / `Device.withDefaultDevice {}` |
| `Stream(index:device:)` | `Stream(Device.gpu)` |
| `useExceptionHandler` | `withErrorHandler { }` |

## Review workflow

1. Check `Package.swift` / resolved versions → which API generation applies (mlx-swift-lm 2.x vs 3.x).
2. Scan the diff against 🔴 items — these are bugs, not style.
3. If the diff adds model loading on iOS: entitlements, cache limit, storage location, progress UX (🟠).
4. Loops touching MLX: eval placement, `.item()` usage (🟡 13/15).
5. Grep the diff for the deprecated table (🔵) — mechanical.
6. Tests: does new model code come with tiny-synthetic-model unit tests rather than download-dependent tests? Float assertions with tolerances (`allClose`), not exact equality?
