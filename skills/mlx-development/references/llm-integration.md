# LLM / VLM Integration with mlx-swift-lm 3.x

> ⚠️ **Version check first.** mlx-swift-lm `main` is **3.x** with breaking changes. The older API lives on in `mlx-swift-examples`' bundled libraries (2.x) and in most training data. If the project pins 2.x, the old calls are correct — otherwise use everything below.

## Loading a model

Imports: `MLXLLM` (or `MLXVLM`), `MLXLMCommon`, `MLXHuggingFace`.

```swift
// A. Registry configuration (preferred — known-good models)
let container = try await loadModelContainer(
    from: #hubDownloader(),
    using: #huggingFaceTokenizerLoader(),
    configuration: LLMRegistry.gemma3_1B_qat_4bit
)

// B. Any Hugging Face model id
let container = try await loadModelContainer(
    from: #hubDownloader(),
    using: #huggingFaceTokenizerLoader(),
    id: "mlx-community/Qwen3-4B-4bit"
)

// C. Local directory (bundled or pre-downloaded model)
let container = try await loadModelContainer(
    from: modelDirectoryURL,
    using: #huggingFaceTokenizerLoader()
)

// D. One-macro convenience
let container = try await #huggingFaceLoadModelContainer(
    configuration: LLMRegistry.gemma3_1B_qat_4bit
)
```

Explicit factories when you need the type distinction: `LLMModelFactory.shared.loadContainer(from:using:configuration:)`, `VLMModelFactory.shared`, `EmbedderModelFactory.shared`. A progress callback parameter reports download progress (`Progress.fractionCompleted`).

`ModelContainer` is `Sendable` and wraps a `ModelContext` (`configuration`, `model`, `processor`, `tokenizer`); use `await container.perform { context in ... }` for direct, exclusive access.

### Model registries (selected, all 4-bit quantized)

| Registry entry | HF id | Notes |
|---|---|---|
| `LLMRegistry.gemma3_1B_qat_4bit` | mlx-community/gemma-3-1b-it-qat-4bit | good iPhone default |
| `LLMRegistry.llama3_2_1B_4bit` | mlx-community/Llama-3.2-1B-Instruct-4bit | small |
| `LLMRegistry.qwen3_4b_4bit` | mlx-community/Qwen3-4B-4bit | mid-size |
| `LLMRegistry.mistral7B4bit` | mlx-community/Mistral-7B-Instruct-v0.3-4bit | Mac-class |
| `VLMRegistry.qwen2VL2BInstruct4Bit` | mlx-community/Qwen2-VL-2B-Instruct-4bit | vision |
| `VLMRegistry.gemma3_4B_qat_4bit` | mlx-community/gemma-3-4b-it-qat-4bit | vision |
| `EmbedderRegistry.minilm_l6` | sentence-transformers/all-MiniLM-L6-v2 | embeddings |

Custom: `ModelConfiguration(id: "org/model")` works for any compatible safetensors model on the Hub.

## ChatSession — the high-level API

```swift
let session = ChatSession(
    container,
    instructions: "You are a helpful assistant",          // system prompt
    generateParameters: GenerateParameters(maxTokens: 512, temperature: 0.7)
)

// One-shot / multi-turn (history + KV cache persist across calls)
let a1 = try await session.respond(to: "What is 2+2?")
let a2 = try await session.respond(to: "Multiply that by 3")

// Streaming text
for try await chunk in session.streamResponse(to: prompt) {
    print(chunk, terminator: "")
}

// Streaming with details (token ids, tool calls, stop reason, perf)
for try await gen in session.streamDetails(to: prompt) {
    if let chunk = gen.chunk { render(chunk) }
    if let call = gen.toolCall { try await handle(call) }
    if let info = gen.info { stats = "\(info.tokensPerSecond) tok/s" }
}

session.clear()   // reset history + KV cache
```

Prefix caching: `session.saveCache(to:)` / `ChatSession(container, cache: loadedKVCache)`.

## GenerateParameters

```swift
GenerateParameters(
    prefillStepSize: 512,
    maxTokens: 1024,
    maxKVSize: 4096,        // rotating KV cache — caps memory for long chats
    kvBits: 4,              // quantize KV cache (≈4× memory reduction)
    kvGroupSize: 64,
    quantizedKVStart: 100,
    temperature: 0.6, topP: 0.9, topK: 40,
    repetitionPenalty: 1.1
)
```

On iOS, `kvBits: 4` plus a `maxKVSize` is the standard memory defense for long conversations.

## VLM (images / video / audio)

```swift
let container = try await VLMModelFactory.shared.loadContainer(
    from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
    configuration: VLMRegistry.gemma3_4B_qat_4bit)

let session = ChatSession(container)
let answer = try await session.respond(
    to: "Describe this image",
    image: .url(imageURL))                 // also .ciImage(CIImage), .array(MLXArray)

// Video: .url(URL), .avAsset(AVAsset), .frames([VideoFrame])
// Constrain pixel budget for memory:
let session = ChatSession(container,
    processing: .init(resize: CGSize(width: 512, height: 512)))
```

## Tool calling

```swift
let session = ChatSession(container, tools: toolSpecs) { toolCall in
    // execute and return the result string; appended to history automatically
    try await runTool(toolCall)
}
```

Or handle `gen.toolCall` manually from `streamDetails`.

## Speculative decoding (2–3× speedup)

```swift
let draft = try await LLMModelFactory.shared.loadContainer(
    from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
    configuration: LLMRegistry.llama3_2_1B_4bit)

let session = ChatSession(mainContainer,
    speculativeDecoding: .init(draftModel: draft, numDraftTokens: 5))
```

Costs the draft model's memory — usually a Mac-only technique.

## 2.x → 3.x migration table (catch these in old code and your own output)

| 2.x (obsolete) | 3.x (current) |
|---|---|
| `loadModelContainer(configuration:)` | `loadModelContainer(from:using:configuration:)` |
| `loadModelContainer(directory: url)` | `loadModelContainer(from: url, using:)` |
| `hub: HubApi()` / `HubApi` type | `from: #hubDownloader()` / `HubClient` |
| `defaultHubApi` | removed — `#hubDownloader()` or `HubClient.default` |
| `loadTokenizer(configuration:hub:)` | integrated into model loading; `AutoTokenizer.from(directory:)` if needed |
| `tokenizerId` / `overrideTokenizer` | `tokenizerSource: TokenizerSource?` (`.id(...)` / `.directory(...)`) |
| `decode(tokens:)` | `decode(tokenIds:)` |
| `preparePrompt(...)` | removed — chat templates via `UserInput`/`Chat.Message` |
| MLXEmbedders own `ModelConfiguration` | `EmbedderRegistry` + `EmbedderModelFactory.shared.loadContainer` |

Rule of thumb: any call mentioning `HubApi` or loading a model without an explicit `Downloader` is 2.x code.
