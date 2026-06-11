# MLX Memory Management (especially iOS)

## Why this matters

iOS enforces per-process memory budgets via **jetsam** — exceed them and the OS kills the app with no catchable error. LLM weights are multi-GB and MLX additionally keeps a buffer cache for recycled GPU allocations. Defaults are tuned for Macs (`memoryLimit` defaults to 1.5× Metal's `recommendedMaxWorkingSetSize`), so iOS apps must configure limits explicitly.

## The Memory API (current spellings)

```swift
import MLX

// Observed values
Memory.activeMemory      // bytes in live MLXArray buffers
Memory.cacheMemory       // recycled buffers held for reuse
Memory.peakMemory        // high-water mark

// Controls
Memory.cacheLimit = 20 * 1024 * 1024   // cap the buffer pool (0 disables caching)
Memory.memoryLimit = ...                // total budget; default 1.5× recommendedMaxWorkingSetSize
Memory.clearCache()                     // free all recycled buffers now

// Measurement
let before = Memory.snapshot()
// ... work ...
let growth = Memory.snapshot().delta(before)   // activeMemory/cacheMemory/peakMemory deltas
```

`GPU.set(cacheLimit:)`, `GPU.snapshot()` etc. are the **deprecated** spellings of the same API — flag them in review, accept them in older codebases.

## Baselines from Apple's example apps

| Scenario | cacheLimit | Notes |
|---|---|---|
| LLM chat (LLMEval, MLXChatExample) | 20 MB | set once at startup |
| LoRA training | 32 MB | training churns more buffers |
| Stable Diffusion, low-RAM device | 1 MB + `memoryLimit` 3 GB + quantized weights | detected via `Memory.memoryLimit < 8 GB` |
| Stable Diffusion, ≥8 GB | 256 MB | |

Apple's docs note small caches (even ~2 MB) often perform as well as unconstrained ones.

## Defense-in-depth checklist for iOS LLM apps

1. `com.apple.developer.kernel.increased-memory-limit` entitlement.
2. `Memory.cacheLimit = 20 MB` at startup.
3. 4-bit quantized model, 1–4B parameters (`LLMRegistry.gemma3_1B_qat_4bit` scale).
4. KV cache quantization + cap: `GenerateParameters(maxKVSize: 4096, kvBits: 4)`.
5. One model in memory at a time; release the `ModelContainer` (and `Memory.clearCache()`) before loading another.
6. Adapt to the device: `if Memory.memoryLimit < 8 * 1024 * 1024 * 1024 { /* smaller model / lower caps */ }`.
7. Respond to `UIApplication.didReceiveMemoryWarningNotification` with `Memory.clearCache()`.

## Wired memory (iOS 18 / macOS 15+, advanced)

For coordinating GPU wired-memory limits across concurrent inference jobs (e.g. several models or requests), use the ticket API — the old `GPU.withWiredLimit` / `Memory.withWiredLimit` are deprecated:

```swift
let policy = WiredSumPolicy()                       // limit = baseline + Σ active sizes
// also: WiredMaxPolicy (max of active), and in MLXLMCommon: WiredFixedPolicy, WiredBudgetPolicy

let weights = policy.ticket(size: weightBytes, kind: .reservation)  // admission only
_ = await weights.start()

let inference = policy.ticket(size: kvCacheBytes, kind: .active)    // raises limit while running
try await inference.withWiredLimit {
    // run generation
}
_ = await weights.end()
```

Measuring sizes:

```swift
// Actual weight bytes
let weightBytes = context.model.parameters().flattened().reduce(0) { $0 + $1.1.nbytes }

// Empirical KV/workspace measurement (MLXLMCommon)
let measured = try await WiredMemoryUtils.tune(model: model, input: input, parameters: params)
```

Skip wired memory entirely for single-model apps — the checklist above is sufficient.
