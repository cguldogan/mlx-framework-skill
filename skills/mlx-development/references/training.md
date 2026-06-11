# On-Device Training: MLXNN and LoRA

## Defining models

```swift
import MLX
import MLXNN

class MLP: Module, UnaryLayer {
    @ModuleInfo var fc1: Linear        // sub-modules MUST use @ModuleInfo
    @ModuleInfo var fc2: Linear
    let scale = MLXArray(2.0)          // plain parameters: discovered via reflection

    init(inDim: Int, hidden: Int, outDim: Int) {
        self._fc1.wrappedValue = Linear(inDim, hidden)
        self._fc2.wrappedValue = Linear(hidden, outDim)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(relu(fc1(x)))
    }
}
```

`@ModuleInfo` is required on child modules for parameter updates and quantization to find them. Layers available: `Linear`, `Conv1d/2d/3d`, `LayerNorm`, `RMSNorm`, `BatchNorm`, `MultiHeadAttention`, `RNN/LSTM/GRU`, `Embedding`, `Dropout`, `Sequential { }`. Losses: `crossEntropy`, `mseLoss`, `l1Loss`, `binaryCrossEntropy`, `smoothL1Loss`, `klDivLoss`, `hingeLoss`.

## The canonical training step

```swift
import MLXOptimizers

func loss(model: MLP, x: MLXArray, y: MLXArray) -> MLXArray {
    crossEntropy(logits: model(x), targets: y, reduction: .mean)
}

let model = MLP(inDim: 784, hidden: 128, outDim: 10)
eval(model)                                    // materialize initial params

let optimizer = Adam(learningRate: 1e-3)
let lossAndGrad = valueAndGrad(model: model, loss)   // returns a FUNCTION

for (x, y) in batches {
    let (lossValue, grads) = lossAndGrad(model, x, y)
    optimizer.update(model: model, gradients: grads)
    eval(model, optimizer)                     // ONE eval per step, batched
}
```

Rules:

- `valueAndGrad(model:_:)` returns a function — call it each step; don't recreate it per step.
- `eval(model, optimizer)` once per iteration. Skipping it accumulates the whole training graph; per-op evals kill throughput.
- `model.train(true)` / `model.train(false)` toggles Dropout/BatchNorm behavior; check `model.training`.
- Freezing: `model.freeze()`, `model.freeze(keys: ["encoder"])`, `model.unfreeze()`; `trainableParameters()` respects it.
- `compile()` does not accept model/optimizer closures — only pure array functions.
- Optimizers: `SGD`, `Adam`, `AdamW`, `RMSprop`, `AdaGrad`, `AdaDelta`, `Adamax`, `Lion`, `Adafactor`.

## Quantizing a trained/loaded model

```swift
quantize(model: model, groupSize: 64, bits: 4)   // replaces Linear layers in place
```

(Direct `QuantizedLinear(linear)` wrapping is deprecated.)

## LoRA fine-tuning of LLMs (MLXLLM.LoRATrain)

Fine-tunes a quantized base model on-device from JSONL data (`{"text": "..."}` lines). Memory: budget ~4 GB+ for a 7B 4-bit base; raise the cache limit to ~32 MB for training.

```swift
import MLXLLM
import MLXLMCommon

let container = try await loadModelContainer(
    from: #hubDownloader(), using: #huggingFaceTokenizerLoader(),
    configuration: LLMRegistry.mistral7B4bit)

// 1. Inject LoRA adapters into the last N transformer layers
await container.perform { context in
    LoRATrain.convert(model: context.model, layers: loraLayers(model: context.model))
}

// 2. Train
let params = LoRATrain.Parameters(batchSize: 4, iterations: 1000)  // also: stepsPerEval, saveEvery, adapterURL
try await container.perform { context in
    try LoRATrain.train(
        model: context.model,
        train: trainData, validate: validData,
        optimizer: Adam(learningRate: 1e-5),
        tokenizer: context.tokenizer,
        parameters: params
    ) { progress in
        // .train(iteration, ...) / .validation — report to UI via @MainActor Task
        return .more                       // or .stop to end early
    }
}

// 3. Evaluate + persist adapters
let testLoss = await container.perform { context in
    LoRATrain.evaluate(model: context.model, dataset: testData,
                       tokenizer: context.tokenizer, batchSize: 1, batchCount: 0)
}
// LoRATrain.saveLoRAWeights(model:url:) / loadLoRAWeights(model:url:)
```

After training, generate through the same container — adapters are live in the model.
