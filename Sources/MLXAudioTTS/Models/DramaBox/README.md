# DramaBox

Resemble AI [DramaBox](https://huggingface.co/ResembleAI/Dramabox) as a `SpeechGenerationModel`: a scene prompt is encoded by a **headless Gemma 3 12B** backbone (all hidden states, no chat template), then an LTX flow-matching DiT, audio VAE, and BigVGAN+BWE vocoder render **48 kHz stereo**.

## Weights

DramaBox needs two checkpoints: the audio stack (DiT, audio VAE, vocoder and text connector) and a Gemma 3 12B text encoder. Two conversions of the audio stack load:

| Audio stack | Text encoder it loads by default |
|-------------|----------------------------------|
| [`mlx-community/ResembleAI-Dramabox`](https://huggingface.co/mlx-community/ResembleAI-Dramabox) (default) | [`mlx-community/gemma-3-12b-it-8bit`](https://huggingface.co/mlx-community/gemma-3-12b-it-8bit) |
| [`appautomaton/dramabox-tts-3.3b-bf16-mlx`](https://huggingface.co/appautomaton/dramabox-tts-3.3b-bf16-mlx) | [`appautomaton/gemma-3-12b-it-backbone-4bit-mlx`](https://huggingface.co/appautomaton/gemma-3-12b-it-backbone-4bit-mlx) |

Both hold the same weights. The mlx-community conversion, made by mlx-audio's `convert.py`, renames the tensors and stores convolutions in MLX layout; the loader reads either. The encoder comes from the audio repo's `config.json` (`text_encoder`) for the mlx-community conversion. Pass `gemmaRepo:` to use a different one. The appautomaton encoder is text-only and 4-bit, so it is about half the download of the 8-bit one.

Loaders accept a local directory or a Hugging Face repo id.

## License

DramaBox weights are under the **LTX-2 Community License**. The Gemma 3 backbone is under Google Gemma terms. Do not relicense either as MIT.

RE-USE / SEMamba voice-ref denoising (`denoiseRef = true`) is **out of scope for v1**.

## Memory

mlx-speech documents ~15.7 GB persistent / ~17.3 GB peak with the 4-bit appautomaton encoder; the 8-bit encoder adds about 6 GB. Target: macOS Apple Silicon with ~32 GB unified memory. English only. 48 kHz stereo, shape (frames, 2).

## Prompt style

Stage directions outside quotes; spoken text inside quotes:

```
A woman speaks clearly, "The weather today will be sunny."
```

Optional ~10 s voice reference for cloning.

## Swift

```swift
import MLXAudioTTS

let model = try await TTS.loadModel(
    modelRepo: "mlx-community/ResembleAI-Dramabox"
)

let audio = try await model.generate(
    text: #"A woman speaks clearly, "The weather today will be sunny.""#,
    voice: nil,
    refAudio: nil,
    refText: nil,
    language: "English",
    generationParameters: GenerateParameters()
)
// Stereo samples, shape (frames, 2), at model.sampleRate (48,000 Hz).
```

Rich path on the concrete type:

```swift
let model = try await DramaBoxModel.fromPretrained()
let result = try await model.generate(
    prompt: #"A woman speaks clearly, "The weather today will be sunny.""#,
    referenceAudio: nil,
    config: DramaBoxGenerateConfig(durationSeconds: 5.0)
)
```

DramaBox renders a fixed-length clip, so the length has to fit the speech. Without `durationSeconds`, it is estimated from the text in double quotes, as mlx-audio does; `TTS.loadModel` and the CLI always estimate. Text without double quotes falls back to single quotes or the text after a colon, which can underestimate.

The appautomaton pair, or local directories:

```swift
let model = try await DramaBoxModel.fromPretrained("appautomaton/dramabox-tts-3.3b-bf16-mlx")
let local = try await DramaBoxModel.fromModelDirectory(audioDir, gemmaDir: gemmaDir)
```

### Defaults (match mlx-speech)

| Knob | Default |
|------|---------|
| `durationSeconds` | `nil` = estimated from the quoted speech and cues, × `durationMultiplier` (1.1) |
| `cfgScale` | 2.5 |
| `stgScale` | 1.5 (block 29; `0` skips the extra forward) |
| `rescaleScale` | `nil` = auto → 0.3 when cfg=2.5 |
| `modalityScale` | 1.0 |
| `steps` | 30 |
| `seed` | 42 |
| `denoiseRef` | false |
| output | 48 kHz stereo |

`GenerateParameters` AR fields (`maxTokens`, `temperature`, `topP`, …) are ignored. Do not overload `maxTokens` as duration.

## CLI

```bash
swift run mlx-audio-swift-tts \
  --model mlx-community/ResembleAI-Dramabox \
  --text 'A woman speaks clearly, "The weather today will be sunny."' \
  --output dramabox.wav
```
