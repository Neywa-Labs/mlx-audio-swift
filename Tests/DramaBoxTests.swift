import AVFoundation
import Foundation
import HuggingFace
import MLX
import MLXNN
import Testing

@testable import MLXAudioCore
@testable import MLXAudioTTS

@Suite("DramaBox")
struct DramaBoxTests {
    @Test func defaultReposAndModelType() {
        #expect(dramaBoxDefaultAudioRepository == "mlx-community/ResembleAI-Dramabox")
        #expect(dramaBoxDefaultGemmaRepository == "mlx-community/gemma-3-12b-it-8bit")
        #expect(TTS.resolveModelType(modelRepo: dramaBoxDefaultAudioRepository) == "dramabox")
        #expect(Repo.ID(rawValue: "dramabox") == nil)
        #expect(
            TTS.resolveModelType(modelRepo: "appautomaton/dramabox-tts-3.3b-bf16-mlx") == "dramabox"
        )
        #expect(TTS.resolveModelType(modelRepo: "dramabox-tts") == "dramabox")
    }

    @Test func autoRescaleSchedule() {
        #expect(dramaBoxAutoRescaleForCfg(1.0) == 0)
        #expect(dramaBoxAutoRescaleForCfg(2.0) == 0)
        #expect(abs(dramaBoxAutoRescaleForCfg(2.5) - 0.30) < 1e-6)
        #expect(abs(dramaBoxAutoRescaleForCfg(3.0) - 0.60) < 1e-6)
        #expect(abs(dramaBoxAutoRescaleForCfg(4.0) - 0.80) < 1e-6)
        #expect(abs(dramaBoxAutoRescaleForCfg(8.0) - 0.80) < 1e-6)
        #expect(abs(dramaBoxAutoRescaleForCfg(10.0) - 1.0) < 1e-6)
    }

    @Test func gemmaConfigLayerTypesFor12B() throws {
        let cfg = DramaBoxGemmaTextConfig(
            hiddenSize: 3840,
            intermediateSize: 15_360,
            numHiddenLayers: 48,
            numAttentionHeads: 16,
            numKeyValueHeads: 8,
            headDim: 256,
            vocabSize: 262_208,
            slidingWindowPattern: 6
        )
        let types = cfg.layerTypes()
        let full = types.enumerated().compactMap { $0.element == "full_attention" ? $0.offset : nil }
        #expect(full == [5, 11, 17, 23, 29, 35, 41, 47])
        #expect(cfg.hiddenStateCount == 49)
        #expect(abs(cfg.attentionScale - pow(256.0, -0.5)) < 1e-6)
    }

    @Test func gemmaConfigParsesWrappedJSON() throws {
        let payload: [String: Any] = [
            "text_config": [
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "vocab_size": 50,
            ],
            "quantization": ["group_size": 64, "bits": 4, "mode": "affine"],
        ]
        let cfg = try DramaBoxGemmaTextConfig.fromJSONObject(payload)
        #expect(cfg.hiddenSize == 32)
        #expect(cfg.headDim == 8)
        #expect(cfg.quantization?.groupSize == 64)
        #expect(cfg.quantization?.bits == 4)
    }

    @Test func tokenizerLeftPadsAndStripsWithoutChatTemplate() {
        let vocab: [String: Int] = [
            "<pad>": 0, "<eos>": 1, "hello": 3, "world": 4,
        ]
        let tokenizer = LTXVGemmaTokenizer(padTokenId: 0, eosTokenId: 1) { text in
            #expect(!text.contains("<start_of_turn>"))
            return text.split(separator: " ").compactMap { vocab[String($0)] }
        }

        let (ids, mask) = tokenizer.encode("hello", maxLength: 8)
        #expect(ids.shape == [1, 8])
        #expect(mask.shape == [1, 8])
        #expect(ids.dtype == .int32)
        #expect(mask.dtype == .int32)
        let maskVals = mask.asArray(Int32.self)
        #expect(maskVals.last == 1)
        #expect(maskVals.first == 0)

        let (a, _) = tokenizer.encode("hello world", maxLength: 16)
        let (b, _) = tokenizer.encode("   hello world   ", maxLength: 16)
        #expect(a.asArray(Int32.self) == b.asArray(Int32.self))

        let long = Array(repeating: "hello", count: 40).joined(separator: " ")
        let (_, longMask) = tokenizer.encode(long, maxLength: 8)
        #expect(Int(longMask.sum().item(Int32.self)) == 8)
    }

    @Test func tokenizerDoesNotWrapWithGemmaChatTemplate() {
        let tokenizer = LTXVGemmaTokenizer(padTokenId: 0, eosTokenId: 1) { text in
            #expect(!text.contains("<start_of_turn>"))
            #expect(!text.contains("<end_of_turn>"))
            return [7, 8, 9]
        }
        _ = tokenizer.encode(
            #"A woman speaks clearly, "The weather today will be sunny.""#,
            maxLength: 16
        )
    }

    @Test func bfloat16AttentionFillIsFinite() {
        let fill = MLXArray(dramaBoxFinfoMin(.bfloat16), dtype: .bfloat16)
        #expect(MLX.all(MLX.isFinite(fill)).item(Bool.self))
        #expect(Float.greatestFiniteMagnitude != dramaBoxFinfoMax(.bfloat16))
    }

    @Test func gemmaRMSNormZeroWeightIsUnitNorm() {
        let x = MLXArray([1.0, 2.0, 2.0, 4.0] as [Float]).reshaped([1, 4])
        let w = MLXArray.zeros([4])
        let y = dramaBoxGemmaRMSNorm(x, weight: w, eps: 1e-6)
        let rms = MLX.sqrt(MLX.mean(x * x, axis: -1, keepDims: true))
        let expected = x / rms
        #expect(MLX.allClose(y, expected, atol: 1e-5).item(Bool.self))
    }

    @Test func gemmaRMSNormNegativeOneWeightIsZero() {
        let x = MLXArray([1.0, 2.0, 3.0, 4.0] as [Float]).reshaped([1, 4])
        let w = -MLXArray.ones([4])
        let y = dramaBoxGemmaRMSNorm(x, weight: w, eps: 1e-6)
        #expect(MLX.allClose(y, MLXArray.zeros(like: y), atol: 1e-6).item(Bool.self))
    }

    @Test func tinyBackboneReturnsFullHiddenStack() {
        let cfg = DramaBoxGemmaTextConfig(
            hiddenSize: 16,
            intermediateSize: 32,
            numHiddenLayers: 4,
            numAttentionHeads: 4,
            numKeyValueHeads: 2,
            headDim: 4,
            vocabSize: 32,
            slidingWindow: 8,
            slidingWindowPattern: 2,
            queryPreAttnScalar: 4
        )
        let model = DramaBoxGemma3TextBackbone(cfg)
        let inputIds = MLXArray([Int32(1), 2, 3, 4, 5]).reshaped([1, 5])
        let mask = MLXArray.ones([1, 5], type: Int32.self)
        let out = model(inputIds, attentionMask: mask)
        #expect(out.hiddenStates.count == cfg.hiddenStateCount)
        for hidden in out.hiddenStates {
            #expect(hidden.shape == [1, 5, cfg.hiddenSize])
        }
        #expect(out.lastHiddenState.shape == [1, 5, cfg.hiddenSize])
        #expect(MLX.all(MLX.isFinite(out.lastHiddenState)).item(Bool.self))
    }

    @Test func tinyBackboneLeftPadMaskIsFinite() {
        let cfg = DramaBoxGemmaTextConfig(
            hiddenSize: 16,
            intermediateSize: 32,
            numHiddenLayers: 2,
            numAttentionHeads: 4,
            numKeyValueHeads: 2,
            headDim: 4,
            vocabSize: 32,
            queryPreAttnScalar: 4
        )
        let model = DramaBoxGemma3TextBackbone(cfg)
        let inputIds = MLXArray([Int32(0), 0, 0, 7, 8]).reshaped([1, 5])
        let mask = MLXArray([Int32(0), 0, 0, 1, 1]).reshaped([1, 5])
        let out = model(inputIds, attentionMask: mask)
        let last = out.lastHiddenState[0, 3...]
        #expect(MLX.all(MLX.isFinite(last)).item(Bool.self))
    }

    @Test func embedScaleAppliedToFirstHiddenState() {
        let cfg = DramaBoxGemmaTextConfig(
            hiddenSize: 16,
            intermediateSize: 32,
            numHiddenLayers: 1,
            numAttentionHeads: 4,
            numKeyValueHeads: 2,
            headDim: 4,
            vocabSize: 32,
            queryPreAttnScalar: 4
        )
        let model = DramaBoxGemma3TextBackbone(cfg)
        let ids = MLXArray([Int32(1), 2, 3]).reshaped([1, 3])
        let raw = model.embedTokens(ids)
        let out = model(ids, attentionMask: nil)
        let expected = raw * Float(sqrt(Double(cfg.hiddenSize)))
        #expect(MLX.allClose(out.hiddenStates[0], expected, atol: 1e-4).item(Bool.self))
    }

    private static func makeCheckpointDirectory(files: [String], config: String = "{}") throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("dramabox-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(config.utf8).write(to: directory.appendingPathComponent("config.json"))
        for name in files {
            try Data([1, 2, 3]).write(to: directory.appendingPathComponent(name))
        }
        return directory
    }

    @Test func detectsOriginalLayout() throws {
        let directory = try Self.makeCheckpointDirectory(
            files: [dramaBoxDiTWeightFile, dramaBoxAudioComponentsFile]
        )
        defer { try? FileManager.default.removeItem(at: directory) }

        #expect(DramaBoxWeights.isLocalCheckpointDirectory(directory))
        #expect(DramaBoxCheckpointLayout.detect(in: directory) == .original)
        #expect(
            DramaBoxWeights.gemmaRepository(for: directory, layout: .original)
                == dramaBoxAppAutomatonGemmaRepository
        )
    }

    @Test func detectsMLXAudioLayoutAndReadsItsTextEncoder() throws {
        let directory = try Self.makeCheckpointDirectory(
            files: ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
            config: #"{"model_type": "dramabox-tts", "text_encoder": "mlx-community/gemma-3-12b-it-4bit"}"#
        )
        defer { try? FileManager.default.removeItem(at: directory) }

        #expect(DramaBoxCheckpointLayout.detect(in: directory) == .mlxAudio)
        #expect(
            DramaBoxWeights.gemmaRepository(for: directory, layout: .mlxAudio)
                == "mlx-community/gemma-3-12b-it-4bit"
        )
    }

    @Test func mlxAudioLayoutFallsBackToDefaultTextEncoder() throws {
        let directory = try Self.makeCheckpointDirectory(files: ["model.safetensors"])
        defer { try? FileManager.default.removeItem(at: directory) }

        #expect(DramaBoxCheckpointLayout.detect(in: directory) == .mlxAudio)
        #expect(
            DramaBoxWeights.gemmaRepository(for: directory, layout: .mlxAudio)
                == dramaBoxDefaultGemmaRepository
        )
    }

    @Test func directoryWithoutWeightsHasNoLayout() throws {
        let directory = try Self.makeCheckpointDirectory(files: [])
        defer { try? FileManager.default.removeItem(at: directory) }

        #expect(!DramaBoxWeights.isLocalCheckpointDirectory(directory))
        #expect(DramaBoxCheckpointLayout.detect(in: directory) == nil)
    }

    /// The inverse of `_rename_key` in mlx-audio's `dramabox/convert.py`.
    @Test func mlxAudioKeysMapToOriginalNames() {
        let cases: [(String, String?)] = [
            (
                "transformer.audio_adaln_single.emb.timestep_embedder.linear_1.bias",
                "model.diffusion_model.audio_adaln_single.emb.timestep_embedder.linear_1.bias"
            ),
            (
                "text_conditioner.audio_connector.transformer_1d_blocks.0.attn1.to_q.weight",
                "model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight"
            ),
            (
                "text_conditioner.feature_extractor.audio_aggregate_embed.weight",
                "text_embedding_projection.audio_aggregate_embed.weight"
            ),
            (
                "text_conditioner.text_embedding_projection.aggregate_embed.weight",
                "text_embedding_projection.aggregate_embed.weight"
            ),
            (
                "audio_vae.decoder.per_channel_statistics.mean_of_means",
                "audio_vae.per_channel_statistics.mean_of_means"
            ),
            ("audio_vae.encoder.per_channel_statistics.std_of_means", nil),
            ("audio_vae.decoder.conv_in.conv.weight", "audio_vae.decoder.conv_in.conv.weight"),
            ("vocoder.vocoder.conv_pre.weight", "vocoder.vocoder.conv_pre.weight"),
        ]
        for (key, expected) in cases {
            #expect(DramaBoxWeights.originalKey(forMLXAudioKey: key) == expected, "\(key)")
        }
    }

    @Test func fullGemmaCheckpointKeepsOnlyTheTextModel() {
        let one = MLXArray([Float(1)])
        let full: [String: MLXArray] = [
            "language_model.model.embed_tokens.weight": one,
            "language_model.model.layers.0.self_attn.q_proj.scales": one,
            "language_model.model.norm.weight": one,
            "vision_tower.vision_model.embeddings.patch_embedding.weight": one,
            "multi_modal_projector.mm_soft_emb_norm.weight": one,
        ]
        let text = DramaBoxWeights.gemmaTextWeights(full)
        #expect(Set(text.keys) == ["embed_tokens.weight", "layers.0.self_attn.q_proj.scales", "norm.weight"])

        let backbone: [String: MLXArray] = ["embed_tokens.weight": one, "norm.weight": one]
        #expect(Set(DramaBoxWeights.gemmaTextWeights(backbone).keys) == Set(backbone.keys))
    }

    /// `mlx-community/gemma-3-12b-it-8bit` only lists values that differ from the
    /// transformers defaults.
    @Test func gemmaConfigFillsTransformersDefaults() throws {
        let payload: [String: Any] = [
            "quantization": ["group_size": 64, "bits": 8],
            "text_config": [
                "hidden_size": 3840,
                "intermediate_size": 15360,
                "model_type": "gemma3_text",
                "num_attention_heads": 16,
                "num_hidden_layers": 48,
                "num_key_value_heads": 8,
                "rope_scaling": ["factor": 8.0, "rope_type": "linear"],
                "sliding_window": 1024,
            ],
        ]
        let cfg = try DramaBoxGemmaTextConfig.fromJSONObject(payload)
        #expect(cfg.headDim == 256)
        #expect(cfg.vocabSize == 262_208)
        #expect(cfg.queryPreAttnScalar == 256)
        #expect(cfg.slidingWindowPattern == 6)
        #expect(cfg.quantization?.bits == 8)
        #expect(cfg.quantization?.groupSize == 64)
    }

    @Test func melWindowIsPeriodicHann() {
        let size = 8
        let window = DramaBoxAudioProcessor().window.asArray(Float.self)
        #expect(window.count == 1024)
        let small = hanningWindow(size: size, periodic: true).asArray(Float.self)
        for n in 0..<size {
            let expected = 0.5 - 0.5 * cos(2 * Float.pi * Float(n) / Float(size))
            #expect(abs(small[n] - expected) < 1e-6)
        }
    }

    /// Loads a real audio checkpoint, in either layout, into every DramaBox module.
    /// Set `MLXAUDIO_DRAMABOX_MODEL_DIR` to a local copy of either repo.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["MLXAUDIO_DRAMABOX_MODEL_DIR"] != nil))
    func realCheckpointLoadsIntoEveryModule() throws {
        let directory = URL(
            fileURLWithPath: ProcessInfo.processInfo.environment["MLXAUDIO_DRAMABOX_MODEL_DIR"]!
        )
        let checkpoint = try DramaBoxWeights.loadAudioCheckpoint(from: directory)
        try loadDramaBoxFeatureExtractorWeights(DramaBoxFeatureExtractor(), state: checkpoint.state)
        try loadDramaBoxConnectorWeights(DramaBoxEmbeddings1DConnector(), state: checkpoint.state)
        try loadDramaBoxDiTWeights(DramaBoxLTXModel(), state: checkpoint.state)
        try loadDramaBoxAudioVAEWeights(
            DramaBoxAudioVAE(),
            state: checkpoint.state,
            transposeConvWeights: checkpoint.convWeightsNeedTranspose
        )
        try loadDramaBoxVocoderWeights(
            DramaBoxVocoderWithBWE(),
            state: checkpoint.state,
            transposeConvWeights: checkpoint.convWeightsNeedTranspose
        )
    }

    /// Generates a short clip from local checkpoints. Set `MLXAUDIO_DRAMABOX_MODEL_DIR`
    /// and `MLXAUDIO_DRAMABOX_GEMMA_DIR`; `MLXAUDIO_DRAMABOX_OUTPUT` also writes a WAV.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["MLXAUDIO_DRAMABOX_MODEL_DIR"] != nil
        && ProcessInfo.processInfo.environment["MLXAUDIO_DRAMABOX_GEMMA_DIR"] != nil))
    func realCheckpointGeneratesStereo() async throws {
        let environment = ProcessInfo.processInfo.environment
        let model = try await DramaBoxModel.fromModelDirectory(
            URL(fileURLWithPath: environment["MLXAUDIO_DRAMABOX_MODEL_DIR"]!),
            gemmaDir: URL(fileURLWithPath: environment["MLXAUDIO_DRAMABOX_GEMMA_DIR"]!)
        )
        var config = DramaBoxGenerateConfig.default
        config.durationSeconds = 3
        let result = try await model.generate(
            prompt: #"A woman speaks clearly, "The weather today will be sunny.""#,
            referenceAudio: nil,
            config: config
        )
        let audio = result.waveform
        #expect(audio.ndim == 2)
        #expect(audio.dim(1) == 2)
        #expect(audio.dim(0) > 48_000 * 2)
        let peak = MLX.abs(audio).max().item(Float.self)
        #expect(peak > 0.01 && peak <= 1.0001)

        if let output = environment["MLXAUDIO_DRAMABOX_OUTPUT"] {
            let frames = audio.dim(0)
            let interleaved = audio.asArray(Float.self)
            let format = try #require(AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: 48_000, channels: 2, interleaved: false
            ))
            let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)))
            buffer.frameLength = AVAudioFrameCount(frames)
            let channels = try #require(buffer.floatChannelData)
            for frame in 0..<frames {
                channels[0][frame] = interleaved[frame * 2]
                channels[1][frame] = interleaved[frame * 2 + 1]
            }
            let file = try AVAudioFile(forWriting: URL(fileURLWithPath: output), settings: format.settings)
            try file.write(from: buffer)
        }
    }

    /// Expected values come from mlx-audio's `dramabox/duration.py`:
    /// `estimate_speech_duration` and `resolve_generation_duration`.
    @Test func durationEstimateMatchesMLXAudio() {
        let cases: [(String, Float, Float)] = [
            (#"A woman speaks clearly, "The weather today will be sunny.""#, 6.1, 6.7),
            (
                #"A man laughs heartily, then sighs and pauses, "Hahaha, you really got me there. I did not see that coming at all.""#,
                11.8, 13.0
            ),
            ("Narrator: Once upon a time there was a fox.", 6.2, 6.8),
            ("Hi.", 3.0, 3.3),
            (
                "It's six in the morning and the sky isn't very bright yet. Xiao Lin carries his surfboard and walks slowly down to the sea.",
                6.3, 6.9
            ),
        ]
        for (prompt, estimate, resolved) in cases {
            #expect(abs(DramaBoxDuration.estimateSpeechDuration(prompt) - estimate) < 1e-4, "\(prompt)")
            #expect(abs(DramaBoxDuration.resolve(prompt: prompt, requested: nil) - resolved) < 1e-4, "\(prompt)")
        }
    }

    @Test func requestedDurationOverridesEstimate() {
        #expect(DramaBoxDuration.resolve(prompt: "Hi.", requested: 12) == 12)
        #expect(DramaBoxDuration.resolve(prompt: "Hi.", requested: 0) == 3.3)
    }

    @Test func targetShapeFiveSecondsIs129Frames() {
        let shape = dramaBoxTargetShapeFromDuration(5.0)
        #expect(shape.batch == 1)
        #expect(shape.channels == 8)
        #expect(shape.frames == 129)
        #expect(shape.melBins == 16)
    }

    @Test func targetShapeAlignsToEightPlusOne() {
        for duration in [1.0, 2.0, 3.0, 5.0, 7.5, 10.0] as [Float] {
            let shape = dramaBoxTargetShapeFromDuration(duration)
            #expect((shape.frames - 1) % 8 == 0)
        }
    }

    @Test func patchifyUnpatchifyRoundtrip() {
        let B = 1, C = 8, T = 5, F = 16
        let latent = MLXArray(Array(0..<(B * C * T * F)).map { Float($0) }).reshaped(B, C, T, F)
        let patched = DramaBoxAudioPatchifier.patchify(latent)
        #expect(patched.shape == [B, T, C * F])
        let restored = DramaBoxAudioPatchifier.unpatchify(patched, channels: C, melBins: F)
        #expect(allClose(restored, latent, atol: 1e-6).item(Bool.self))
        #expect(patched[0, 0].asArray(Float.self).prefix(3).map { $0 } == [0, 1, 2])
    }

    @Test func schedulerLastNonzeroIsTerminal() {
        let sigmas = DramaBoxLTX2Scheduler().execute(steps: 30, tokens: 128)
        #expect(sigmas.shape == [31])
        #expect(sigmas.asArray(Float.self).last == 0)
        #expect(abs(sigmas.asArray(Float.self)[29] - 0.1) < 1e-5)
    }

    @Test func guiderCfgOnly() {
        let g = DramaBoxMultiModalGuider(
            params: DramaBoxGuiderParams(cfgScale: 2, stgScale: 0, rescaleScale: 0, modalityScale: 1)
        )
        let cond = MLXArray([1.0, 2.0, 3.0] as [Float]).reshaped([1, 1, 3])
        let uncond = MLXArray([0.5, 1.0, 1.5] as [Float]).reshaped([1, 1, 3])
        let pred = g(cond: cond, uncond: uncond)
        #expect(allClose(pred, 2 * cond - uncond, atol: 1e-6).item(Bool.self))
    }

    @Test func silencePriorNoOpWhenShort() {
        let latent = MLXRandom.normal([1, 8, 100, 16])
        let out = dramaBoxSilencePriorFix(latent)
        #expect(allClose(out, latent, atol: 0).item(Bool.self))
    }

    @Test func vaeResnetShortcutUsesCheckpointName() {
        let changed = DramaBoxVAEResnetBlock(inChannels: 4, outChannels: 8)
        let changedKeys = Set(changed.parameters().flattened().map(\.0))
        #expect(changedKeys.contains("nin_shortcut.conv.weight"))
        #expect(changedKeys.contains("nin_shortcut.conv.bias"))
        #expect(!changedKeys.contains("ninShortcut.conv.weight"))

        let same = DramaBoxVAEResnetBlock(inChannels: 4, outChannels: 4)
        let sameKeys = Set(same.parameters().flattened().map(\.0))
        #expect(!sameKeys.contains("nin_shortcut.conv.weight"))
    }

    @Test func ltxAttentionAndFFNMatchCheckpointKeyLayout() {
        let attn = DramaBoxLTXAttention(
            queryDim: 8, heads: 2, dimHead: 4, applyGatedAttention: true
        )
        let attnKeys = Set(attn.parameters().flattened().map(\.0))
        #expect(attnKeys.contains("to_out.0.weight"))
        #expect(attnKeys.contains("to_out.0.bias"))
        #expect(!attnKeys.contains("to_out.0.0.weight"))

        let ff = DramaBoxLTXFeedForward(8, dimOut: 8, mult: 4)
        let ffKeys = Set(ff.parameters().flattened().map(\.0))
        #expect(ffKeys.contains("net.0.proj.weight"))
        #expect(ffKeys.contains("net.0.proj.bias"))
        #expect(ffKeys.contains("net.2.weight"))
        #expect(ffKeys.contains("net.2.bias"))
        #expect(!ffKeys.contains("net.0.0.proj.weight"))
    }

    @Test func stgSkipDiffersFromFullAttention() {
        MLXRandom.seed(2)
        let attn = DramaBoxLTXAttention(
            queryDim: 8, heads: 2, dimHead: 4, applyGatedAttention: true
        )
        let x = MLXRandom.normal([1, 6, 8])
        let full = attn(x)
        let skip = attn(x, skipSelfAttn: true)
        #expect(!allClose(skip, full, atol: 1e-4).item(Bool.self))
    }

    @Test func generateConfigDefaultsMatchWarmServer() {
        let config = DramaBoxGenerateConfig()
        #expect(config.durationSeconds == nil)
        #expect(config.durationMultiplier == 1.1)
        #expect(config.cfgScale == 2.5)
        #expect(config.stgScale == 1.5)
        #expect(config.steps == 30)
        #expect(config.seed == 42)
        #expect(config.denoiseRef == false)
        #expect(abs(config.resolvedRescaleScale - 0.3) < 1e-6)
    }

    @Test func stgDisabledGuiderDoesNotNeedPtb() {
        let params = DramaBoxGuiderParams(cfgScale: 2.5, stgScale: 0, rescaleScale: 0.3)
        #expect(!params.needsPtb)
        #expect(params.needsUncond)
        let g = DramaBoxMultiModalGuider(params: params)
        let cond = MLXArray.ones([1, 4, 8])
        let uncond = MLXArray.zeros([1, 4, 8])
        let pred = g(cond: cond, uncond: uncond, ptb: nil)
        #expect(MLX.all(MLX.isFinite(pred)).item(Bool.self))
    }

    @Test func realGemmaTokenizerFromHubCacheHasNoChatTemplate() async throws {
        let mlxAudioCache = HubCache.default.cacheDirectory.appendingPathComponent("mlx-audio")
        let candidates = [dramaBoxDefaultGemmaRepository, dramaBoxAppAutomatonGemmaRepository].map {
            mlxAudioCache.appendingPathComponent($0.replacingOccurrences(of: "/", with: "_"))
        }
        guard let gemmaDir = candidates.first(where: {
            DramaBoxWeights.fileExistsAndNonEmpty($0.appendingPathComponent("tokenizer.json"))
        }) else {
            return
        }
        let tokenizer = try await LTXVGemmaTokenizer.fromDirectory(gemmaDir)
        let prompt = #"A woman speaks clearly, "The weather today will be sunny.""#
        let (ids, mask) = tokenizer.encode(prompt, maxLength: 1024)
        #expect(ids.shape == [1, 1024])
        #expect(mask.shape == [1, 1024])
        #expect(mask.asArray(Int32.self).first == 0)
        #expect(mask.asArray(Int32.self).last == 1)
        let tokenCount = Int(mask.sum().item(Int32.self))
        #expect(tokenCount > 0)
        #expect(tokenCount < 1024)
    }
}
