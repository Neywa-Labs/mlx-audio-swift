# Cohere Transcribe 2

Swift support for Cohere Transcribe 2 (`cohere_asr_v2`) in `MLXAudioSTT`. It differs from
[Cohere Transcribe 03-2026](../CohereTranscribe/README.md): the Conformer encoder uses RoPE and
RMSNorm, and the decoder has grouped-query self-attention, with q/k RMSNorm throughout.

## Supported Models

- [`mlx-community/cohere-transcribe-2.0-8bit`](https://huggingface.co/mlx-community/cohere-transcribe-2.0-8bit) (2B)
- [`mlx-community/cohere-transcribe-2.0-nano-8bit`](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit)

Languages: ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh, or `auto` (the default).

## Swift Example

```swift
import MLXAudioCore
import MLXAudioSTT

let (_, audio) = try loadAudioArray(from: audioURL, sampleRate: 16000)

let model = try await CohereTranscribe2Model.fromPretrained("mlx-community/cohere-transcribe-2.0-8bit")
let output = model.generate(
    audio: audio,
    generationParameters: STTGenerateParameters(maxTokens: 1024, temperature: 0, language: "zh")
)
print(output.text)
```

`STT.loadModel(modelRepo:)` picks this model from the checkpoint's `model_type`.
`generateStream` yields the text as it is decoded, then the result.

## Notes

- Input audio should be mono 16 kHz.
- Audio longer than 35 s is cut at the quietest 0.1 s in the 5 s before each 35 s mark, and the
  pieces are transcribed in turn; their text is joined with spaces, or without for Chinese and
  Japanese.
- The checkpoints' word-timestamp heads are not loaded: this port transcribes text only.
