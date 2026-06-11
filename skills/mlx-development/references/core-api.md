# Core MLX API: Lazy Evaluation, Arrays, Concurrency

## Lazy evaluation — the central mental model

Every MLX operation records a node in a compute graph. **Nothing executes** until:

- explicit `eval(...)` / `asyncEval(...)`
- implicit eval: `.item(...)`, printing an array, `.asArray(...)`, saving to disk

```swift
let a = MLXArray([1.0, 2.0, 3.0])
let b = a * 2 + 1          // no computation yet — graph only
eval(b)                     // GPU executes here
let first = b[0].item(Float.self)  // .item() would also have forced eval
```

### Eval discipline

- **Once per outer-loop iteration** (training step, generated token, processed frame). Tens-to-thousands of ops per eval is the sweet spot.
- **Too few evals** → graph grows unboundedly → memory blow-up and giant stalls.
- **Too many evals** (per-op) → GPU scheduling overhead dominates.
- **Batch targets**: `eval(model, optimizer)` or `eval(x, y, z)` — one call, many roots. `eval` accepts arrays, collections, Modules, and nested structures.
- `try checkedEval(...)` throws instead of fataling on backend errors.
- `asyncEval(...)` schedules evaluation without blocking — useful to pipeline the next step while consuming the previous one.
- Avoid `.item()` in hot loops and in control flow (`if (loss < t).item(Bool.self)`) — each one forces a synchronous partial eval.

## Array essentials

```swift
// Creation
MLXArray([1, 2, 3])                       // from Swift literals
MLXArray(0 ..< 12, [3, 4])                // shaped
MLX.zeros([2, 3]); MLX.ones([4]); MLXArray.eye(3)
MLXRandom.uniform(low: -1, high: 1, [8, 8])
MLXRandom.normal([16])

// Shape
x.reshaped([2, 6]); x.transposed(); x.squeezed(); x[.newAxis, .ellipsis]

// Math (broadcasting like NumPy)
matmul(a, b)  // or a.matmul(b)
sum(x, axis: -1); mean(x); x.max()

// Extraction (forces eval)
x.item(Float.self)          // scalar arrays only
x.asArray(Float.self)       // flat Swift array
```

Types: `Float32` default; prefer `Float16`/`BFloat16` or quantization for weights on device.

## Concurrency rules (strict-concurrency safe)

**`MLXArray` is NOT `Sendable` — by design.** It references mutable graph state.

```swift
// ❌ WRONG — crosses isolation domains; compile error under strict concurrency
let x = MLXArray([1, 2, 3])
Task.detached { print(x) }

// ✅ RIGHT — arrays live and die inside one isolation domain
actor Inference {
    private let model: MyModel

    func predict(_ input: [Float]) -> [Float] {   // Sendable in, Sendable out
        let x = MLXArray(input)
        let y = model(x)
        eval(y)
        return y.asArray(Float.self)
    }
}
```

- All `eval()` calls are serialized by a global `NSRecursiveLock` (evalLock) — evaluation is thread-safe, but **building** graphs on a shared array from two threads is not.
- Safe-to-share (`Sendable`) types: `Stream`, `Device`, `MLXFastKernel`.
- For LLMs, `ModelContainer` (mlx-swift-lm) is the sanctioned `Sendable` wrapper — use `container.perform { context in ... }` for exclusive access.

## Streams and devices

```swift
let s = Stream(.gpu)
let r = matmul(a, b, stream: s)

Device.withDefaultDevice(.cpu) {
    // ops here run on CPU
}
```

GPU is the default device on Apple Silicon. `Device.setDefault` and `Stream(index:device:)` are deprecated spellings.

## compile()

`compile(...)` fuses a **pure** `[MLXArray] -> [MLXArray]` function into an optimized kernel graph:

```swift
let fast = compile { (xs: [MLXArray]) in [xs[0] * xs[1] + xs[2]] }
```

Constraints: pure array functions only — not closures over Modules/optimizers, no side effects, no `.item()` inside. Shapes are specialized; recompiles on new shapes.

## Error handling

`withErrorHandler { ... }` (replaces deprecated `useExceptionHandler`) intercepts Metal/C++ backend errors; `try checkedEval` for recoverable eval failures.

## Deprecated APIs — do not generate these

| Deprecated | Use instead |
|---|---|
| `import MLXRandom` / `MLXFFT` / `MLXLinalg` | `import MLX`, namespaces `MLXRandom.` / `FFT.` / `Linalg.` |
| `GPU.set(cacheLimit:)`, `GPU.set(memoryLimit:)`, `GPU.snapshot()`, `GPU.clearCache()` | `Memory.cacheLimit =`, `Memory.memoryLimit =`, `Memory.snapshot()`, `Memory.clearCache()` |
| `GPU.withWiredLimit` / `Memory.withWiredLimit` | `WiredMemoryTicket(...).withWiredLimit { }` |
| `addmm` | `addMM` |
| `repeat(...)` | `repeated(...)` |
| `SoftMax` / `LogSoftMax` / `logSoftMax` | `Softmax` / `LogSoftmax` / `logSoftmax` |
| `QuantizedLinear(linear)` direct wrap | `quantize(model:groupSize:bits:)` |
| `Device.default` / `Device.setDefault` | `Device.defaultDevice()` / `Device.withDefaultDevice {}` |
| `Stream(index:device:)` | `Stream(Device.gpu)` |
| `useExceptionHandler` | `withErrorHandler { }` |
| `array.strides` | `array.asData(access: .copy).strides` |
