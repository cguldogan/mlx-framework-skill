# SwiftUI Integration Patterns for MLX

Patterns distilled from Apple's official example apps (LLMEval, VLMEval, MLXChatExample).

## Architecture: service + view model

```
SwiftUI Views  →  @MainActor ViewModel (chat state, cancellation)
                      →  Service / actor (model loading, caching, generation)
                            →  ModelContainer (Sendable; owns the MLX state)
```

Keep `MLXArray` and `ModelContext` out of view models entirely — only Sendable values (String chunks, stats, Progress) cross into UI code.

## Model loading with download progress

```swift
@Observable @MainActor
final class ModelLoader {
    var status = ""
    private var container: ModelContainer?

    func load() async throws -> ModelContainer {
        if let container { return container }
        let config = LLMRegistry.gemma3_1B_qat_4bit
        let container = try await LLMModelFactory.shared.loadContainer(
            from: #hubDownloader(),
            using: #huggingFaceTokenizerLoader(),
            configuration: config
        ) { progress in
            Task { @MainActor in
                self.status = "Downloading \(config.name): \(Int(progress.fractionCompleted * 100))%"
            }
        }
        self.container = container
        return container
    }
}
```

Caching multiple models (chat apps that switch models): `NSCache<NSString, ModelContainer>` keyed by model name — avoids re-loading weights; the on-disk download is cached by the Hub layer regardless.

## Streaming generation into the UI

Update at most every ~0.25 s — per-token UI updates make SwiftUI lag and burn battery. `ChatSession.streamResponse` already yields naturally-batched chunks; accumulate and publish:

```swift
@Observable @MainActor
final class ChatViewModel {
    var output = ""
    var stats = ""
    var isGenerating = false
    private var generateTask: Task<Void, Error>?

    func send(_ prompt: String, session: ChatSession) {
        generateTask = Task {
            isGenerating = true
            defer { isGenerating = false }
            for try await gen in session.streamDetails(to: prompt) {
                if Task.isCancelled { break }
                if let chunk = gen.chunk { output += chunk }
                if let info = gen.info {
                    stats = String(format: "%.1f tok/s", info.tokensPerSecond)
                }
            }
        }
    }

    func cancel() { generateTask?.cancel() }
}
```

When using the lower-level `MLXLMCommon.generate(input:parameters:context:)` stream off the main actor, throttle explicitly (LLMEval pattern):

```swift
for await batch in stream._throttle(for: .seconds(0.25), reducing: Generation.collect) {
    let text = batch.compactMap(\.chunk).joined()
    if !text.isEmpty { Task { @MainActor in self.output += text } }
    if let info = batch.compactMap(\.info).first { /* stats */ }
}
```

## Cancellation

Always store the generation `Task` and expose a stop button. Generation checks cancellation between tokens; cancelling mid-stream leaves the `ChatSession` usable (history contains the partial response).

## Images and video (VLM apps)

- iOS: `PhotosPicker` for images/videos; macOS: `.fileImporter`.
- Platform image types differ — `#if os(iOS) UIImage #else NSImage #endif`, or stay in `CIImage`/URL space and pass `UserInput.Image.url(...)` / `.ciImage(...)` directly.
- For files from `fileImporter`, wrap access in `url.startAccessingSecurityScopedResource()` / `stopAccessing...`.

## First-launch UX checklist

- [ ] Explain the one-time model download (size!) before starting it; Wi-Fi recommendation for multi-GB models.
- [ ] Show determinate progress (`Progress.fractionCompleted`).
- [ ] Handle network failure distinctly from inference failure.
- [ ] Disable input while loading/generating (`isGenerating`).
- [ ] Don't run MLX in SwiftUI previews or the simulator — guard with a capability check so previews render.
