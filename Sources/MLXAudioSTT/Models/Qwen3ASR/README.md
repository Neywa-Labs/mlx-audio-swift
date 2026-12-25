# Qwen3-ASR & Qwen3-ForcedAligner

Speech-to-text and forced-alignment models based on Qwen3 ASR architecture.

## Supported Models

ASR (1.7B):

- [mlx-community/Qwen3-ASR-1.7B-bf16](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-bf16)
- [mlx-community/Qwen3-ASR-1.7B-8bit](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-8bit)
- [mlx-community/Qwen3-ASR-1.7B-6bit](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-6bit)
- [mlx-community/Qwen3-ASR-1.7B-4bit](https://huggingface.co/mlx-community/Qwen3-ASR-1.7B-4bit)

ASR (0.6B):

- [mlx-community/Qwen3-ASR-0.6B-bf16](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-bf16)
- [mlx-community/Qwen3-ASR-0.6B-8bit](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-8bit)
- [mlx-community/Qwen3-ASR-0.6B-6bit](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-6bit)
- [mlx-community/Qwen3-ASR-0.6B-4bit](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-4bit)

Forced Alignment (0.6B):

- [mlx-community/Qwen3-ForcedAligner-0.6B-bf16](https://huggingface.co/mlx-community/Qwen3-ForcedAligner-0.6B-bf16)
- [mlx-community/Qwen3-ForcedAligner-0.6B-8bit](https://huggingface.co/mlx-community/Qwen3-ForcedAligner-0.6B-8bit)
- [mlx-community/Qwen3-ForcedAligner-0.6B-6bit](https://huggingface.co/mlx-community/Qwen3-ForcedAligner-0.6B-6bit)
- [mlx-community/Qwen3-ForcedAligner-0.6B-4bit](https://huggingface.co/mlx-community/Qwen3-ForcedAligner-0.6B-4bit)

## Swift Example (ASR)

```swift
import MLXAudioCore
import MLXAudioSTT

let (sampleRate, audio) = try loadAudioArray(from: audioURL)
_ = sampleRate

let model = try await Qwen3ASRModel.fromPretrained("mlx-community/Qwen3-ASR-0.6B-4bit")
let output = model.generate(audio: audio, language: "English")
print(output.text)
```

## Streaming Example (ASR)

```swift
for try await event in model.generateStream(audio: audio, language: "English") {
    switch event {
    case .token(let token):
        print(token, terminator: "")
    case .result(let result):
        print("\nFinal text: \(result.text)")
    case .info:
        break
    }
}
```

## Swift Example (Forced Alignment)

```swift
import MLXAudioCore
import MLXAudioSTT

let (sampleRate, audio) = try loadAudioArray(from: audioURL)
_ = sampleRate

let model = try await Qwen3ForcedAlignerModel.fromPretrained("mlx-community/Qwen3-ForcedAligner-0.6B-4bit")
let result = model.generate(
    audio: audio,
    text: "The transcript to align",
    language: "English"
)

for item in result.items {
    print("[\(item.startTime)s - \(item.endTime)s] \(item.text)")
}
```

## Long-Form Audio

`generate` and `generateStream` split long recordings at low-energy boundaries into `60`-second chunks by default (`chunkDuration: 60.0`). Because the audio encoder emits ~13 tokens/s and the text decoder's fp16/bf16 KV cache scales linearly with prompt length independently of weight quantization, multi-minute chunks substantially increase peak KV memory and per-token attention bandwidth (e.g., ~91 MB active / ~117 MB step-allocated prompt KV for 60 s vs. ~1.8 GB for 1200 s on the 1.7B model). Pass `chunkDuration:` explicitly if your workload needs shorter or longer windows.
