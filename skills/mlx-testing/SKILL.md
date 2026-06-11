---
name: mlx-testing
description: Write and run tests for MLX-based iOS/macOS code — unit tests with tiny synthetic models, MLXArray assertions with tolerances (allClose), deterministic random seeding, integration tests that download real LLMs, and CI setup for Apple Silicon. Use when testing MLX, mlx-swift, or mlx-swift-lm code, asserting on model outputs, or configuring CI for an MLX project.
---

# Testing MLX Code

## Ground rules

1. **GPU tests need Apple Silicon hardware.** The iOS simulator cannot evaluate MLX arrays at all; Linux CI runs CPU-only. Plan the test pyramid around where each tier can run.
2. **Float comparisons need tolerances** — GPU math is not bit-exact. Never `XCTAssertEqual` two float arrays element-for-element.
3. **Tiny synthetic models for unit tests, real downloads only in integration tests** — this is how the official repos do it.

## Asserting on MLXArrays

The pattern used throughout mlx-swift's own tests:

```swift
func assertEqual(
    _ a: MLXArray, _ b: MLXArray,
    rtol: Double = 1e-5, atol: Double = 1e-8,
    file: StaticString = #filePath, line: UInt = #line
) {
    XCTAssertEqual(a.shape, b.shape, "shapes differ", file: file, line: line)
    XCTAssertTrue(
        a.allClose(b, rtol: rtol, atol: atol).item(Bool.self),
        "\(a) != \(b)", file: file, line: line)
}
```

(Swift Testing equivalent: `#expect(a.allClose(b, rtol: 1e-5, atol: 1e-8).item(Bool.self))` after a shape check.)

- `allClose` returns a lazy scalar MLXArray — `.item(Bool.self)` forces eval.
- Loosen tolerances for `Float16`/quantized paths (`rtol: 1e-3` is common).
- For scalars: `XCTAssertEqual(x.item(Float.self), expected, accuracy: 1e-5)`.

## Determinism

```swift
override func setUp() {
    MLXRandom.seed(42)            // global seed — reset per test, not per class
}
```

Seeding makes `MLXRandom.uniform/normal` reproducible. Temperature-0 generation (`GenerateParameters(temperature: 0)`) makes LLM output greedy/deterministic for a fixed model + prompt — still assert on *properties* (contains a keyword, non-empty, token count bounds) rather than exact strings, since model updates change outputs.

## Unit testing model code: tiny synthetic models

Never download weights in unit tests. Instantiate architectures with toy dimensions — from the official MLXLMTests:

```swift
func testLlamaEval() throws {
    let config = LlamaConfiguration(hiddenSize: 64, hiddenLayers: 4,
                                    intermediateSize: 128, attentionHeads: 4,
                                    rmsNormEps: 1e-5, vocabularySize: 100, kvHeads: 4)
    let model = LlamaModel(config)
    quantize(model: model, groupSize: 64, bits: 4)

    let input = MLXArray([1, 2, 3, 4, 5])[.newAxis, .ellipsis]
    let output = model(input, cache: nil)
    XCTAssertEqual(output.shape, [1, 5, 100])     // shape & dtype, not values
}
```

This pattern also covers LoRA: convert a tiny model, "train" on 3 strings, assert the progress callback iterates — seconds, not minutes.

Good unit-test targets: shapes/dtypes through custom layers, loss decreasing over a few steps on a learnable toy problem, tokenizer round-trips, prompt formatting, tool-call JSON parsing, `UserInput` processing.

## Integration tests (real models)

Mark them so they don't run in default test plans (env-var guard or a separate target). Conventions from mlx-swift-lm's IntegrationTesting:

```swift
@Suite(.serialized)        // serialize — concurrent model downloads/loads thrash memory
struct CoherenceTests {
    @Test func gemmaCoherence() async throws {
        let container = try await loadModelContainer(
            from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
            configuration: LLMRegistry.gemma3_1B_qat_4bit)
        let session = ChatSession(container)
        let reply = try await session.respond(to: "Name the planets in our solar system.")
        #expect(reply.localizedCaseInsensitiveContains("jupiter"))   // property, not exact text
    }
}
```

- Use the smallest model that exercises the path (1B 4-bit).
- First run downloads gigabytes — cache the Hub directory between CI runs.
- Assert coherence properties (keywords, length, stop reason), perf floors (`info.tokensPerSecond > x`) only on known hardware.

## Memory regression tests

```swift
let before = Memory.snapshot()
for _ in 0..<10 { _ = try await session.respond(to: "hi"); session.clear() }
let growth = Memory.snapshot().delta(before)
#expect(growth.activeMemory < 50 * 1024 * 1024)   // catch graph/cache leaks
```

Also useful: assert `eval` happens per iteration by bounding `peakMemory` across a training loop.

## CI setup

| Tier | Where it runs | What |
|---|---|---|
| Pure-Swift unit tests (no MLX eval) | any macOS runner / Linux | parsing, prompt building, view models |
| MLX unit tests (tiny models) | **Apple Silicon macOS runner** (`swift test` / xcodebuild) | shapes, training steps, quantization |
| Integration (model downloads) | Apple Silicon, scheduled/nightly | coherence, tool calls, memory regressions |
| iOS app tests | Apple Silicon via `xcodebuild test` on a **device** or Mac-Catalyst-style destination — never the iOS simulator for inference | UI + smoke |

Notes from the official CI: mlx-swift tests on self-hosted Apple Silicon; Linux jobs build CPU-only; Metal shader compilation requires xcodebuild (not bare `swift build`) when building the framework from source — irrelevant when consuming via SPM.

Single-test invocations: `swift test --filter MyTests/testLlamaEval` or `xcodebuild test -only-testing:MyAppTests/MyTests/testLlamaEval -destination 'platform=macOS'`.
