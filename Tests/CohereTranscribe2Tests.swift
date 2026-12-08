import Foundation
import MLX
import MLXAudioCore
import MLXNN
import Testing

@testable import MLXAudioSTT

private let tinyCohere2ConfigJSON = #"""
    {"model_type":"cohere_asr_v2","vocab_size":32,"tie_word_embeddings":true,"eos_token_id":3,
     "decoder_start_token_id":5,
     "encoder_config":{"hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,"intermediate_size":32,
       "attention_bias":false,"mlp_bias":true,"rms_norm_eps":1e-6,
       "rope_parameters":{"rope_type":"default","rope_theta":10000.0},"convolution_bias":true,
       "conv_kernel_size":3,"subsampling_factor":8,"subsampling_conv_channels":4,
       "subsampling_conv_kernel_size":3,"subsampling_conv_stride":2,"num_mel_bins":16},
     "decoder_config":{"vocab_size":32,"hidden_size":8,"num_hidden_layers":2,"num_attention_heads":2,
       "num_key_value_heads":1,"head_dim":4,"intermediate_size":16,"attention_bias":false,"mlp_bias":false,
       "rms_norm_eps":1e-6,"rope_parameters":{"rope_type":"default","rope_theta":10000.0},
       "max_position_embeddings":64,"encoder_hidden_size":16},
     "quantization":{"group_size":64,"bits":8,"mode":"affine"}}
    """#

private func tinyCohere2Config() throws -> CohereTranscribe2Config {
    try JSONDecoder().decode(CohereTranscribe2Config.self, from: Data(tinyCohere2ConfigJSON.utf8))
}

struct CohereTranscribe2Tests {
    private func precisionReference() throws -> [String: MLXArray] {
        let url = try #require(Bundle.module.url(
            forResource: "cohere2_precision", withExtension: "safetensors", subdirectory: "media"))
        return try MLX.loadArrays(url: url)
    }

    @Test func ditherMatchesPythonPreciseInverseErf() throws {
        let reference = try precisionReference()
        let expected = try #require(reference["noise"])
        let actual = CohereTranscribe2AudioMath.normal(count: expected.size)
        #expect(MLX.all(actual .== expected).item(Bool.self))
    }

    @Test func frontendMatchesPythonExactlyThroughNormalization() throws {
        // Synthetic one-second waveform; metadata records the formula and Python revision.
        // Checks float32 values before BF16 rounding, including precise log, power and sqrt.
        let reference = try precisionReference()
        let (actual, valid) = CohereTranscribe2Audio.features(
            try #require(reference["audio"]), filters: CohereTranscribe2Audio.melFilterbank(numMels: 128))
        #expect(valid == 100)
        #expect(MLX.all(actual .== (try #require(reference["features"]))).item(Bool.self))
    }

    @Test func decoderPrefillProjectionMatchesPython() throws {
        let reference = try precisionReference()
        let weight = try #require(reference["projection_weight"])
        let hidden = try #require(reference["projection_hidden"])
        let expected = try #require(reference["projection_logits"])
        // The last-position-only GEMV differs from the reference prefill GEMM by > 1e-3.
        for tied in [true, false] {
            var config = try tinyCohere2Config()
            config.tieWordEmbeddings = tied
            let model = CohereTranscribe2Model(config)
            if tied {
                try model.model.decoder.embedTokens.update(parameters: ModuleParameters.unflattened([("weight", weight)]), verify: .all)
            } else {
                try #require(model.projOut).update(parameters: ModuleParameters.unflattened([("weight", weight)]), verify: .all)
            }
            #expect(MLX.all(model.decoderLogits(hidden) .== expected).item(Bool.self))
        }
    }

    @Test func configDecoding() throws {
        let config = try tinyCohere2Config()
        #expect(config.modelType == "cohere_asr_v2")
        #expect(config.decoderStartTokenId == 5)
        #expect(config.encoder.headDim == 8)
        #expect(config.encoder.ropeTheta == 10000)
        #expect(config.decoder.numKeyValueHeads == 1)
        #expect(config.decoder.encoderHiddenSize == 16)
        #expect(config.perLayerQuantization?.quantization?.bits == 8)
    }

    @Test func modelTypeFromRepository() {
        #expect(STT.inferModelType(from: "mlx-community/cohere-transcribe-2.0-8bit") == "cohere_asr_v2")
        #expect(STT.inferModelType(from: "mlx-community/cohere-transcribe-2.0-nano-8bit") == "cohere_asr_v2")
        #expect(STT.inferModelType(from: "beshkenadze/cohere-transcribe-03-2026-mlx-fp16") == "cohere_asr")
    }

    @Test func featuresNormalizeTheCompleteFramesAndZeroTheRest() {
        let audio = MLXRandom.normal([16_050], key: MLXRandom.key(7)) * 0.1
        let filters = CohereTranscribe2Audio.melFilterbank(numMels: 16)
        let (features, valid) = CohereTranscribe2Audio.features(audio, filters: filters)
        // A centered STFT has one more frame than complete hops.
        #expect(features.shape == [1, 101, 16])
        #expect(valid == 100)
        let head = features[0, ..<valid]
        #expect(MLX.abs(head.mean(axis: 0)).max().item(Float.self) < 1e-4)
        let std = MLX.sqrt(head.variance(axis: 0, ddof: 1))
        #expect(MLX.abs(std - 1).max().item(Float.self) < 1e-3)
        #expect(MLX.abs(features[0, valid...]).max().item(Float.self) == 0)
    }

    @Test func frontendMatchesPythonReferenceBeforeBF16Rounding() throws {
        // Synthetic audio and features from mlx-audio 972abd5 / MLX 0.32.4.
        // Covers the window, mel-filter precision and reduction layout that affect CTC boundaries.
        let url = try #require(Bundle.module.url(forResource: "cohere2_frontend", withExtension: "safetensors", subdirectory: "media"))
        let reference = try MLX.loadArrays(url: url)
        let (features, valid) = CohereTranscribe2Audio.features(
            try #require(reference["audio"]), filters: CohereTranscribe2Audio.melFilterbank(numMels: 128))
        let expected = try #require(reference["features"])
        #expect(valid == 5)
        #expect(MLX.abs(features - expected).max().item(Float.self) < 1e-5)
        #expect(MLX.all(features.asType(.bfloat16) .== expected.asType(.bfloat16)).item(Bool.self))
    }

    @Test func subsamplerLengthsUseFloorDivision() throws {
        let config = try tinyCohere2Config()
        let subsampler = CohereTranscribe2Subsampler(config.encoder)
        // 101 frames, 100 valid: 100 → 50 → 25 → 13, while the output has 13 frames.
        let (out, lengths) = subsampler(MLXArray.ones([1, 101, 16]), lengths: MLXArray([Int32(100)]))
        #expect(out.shape == [1, 13, 16])
        #expect(lengths.asArray(Int32.self) == [13])
        // 96 valid: 96 → 48 → 24 → 12, where exact division would keep a 13th frame.
        #expect(subsampler(MLXArray.ones([1, 101, 16]), lengths: MLXArray([Int32(96)])).1.asArray(Int32.self) == [12])
    }

    @Test func decoderCacheMatchesAFullPass() throws {
        let config = try tinyCohere2Config()
        let model = CohereTranscribe2Model(config)
        model.train(false)
        let features = MLXRandom.normal([1, 81, 16], key: MLXRandom.key(1))
        let (encoded, valid) = model.model.encoder(features, lengths: MLXArray([Int32(80)]))
        #expect(encoded.shape == [1, 11, 16])
        let memory = model.model.decoder.proj(encoded)
        let mask = valid[0..., .newAxis, .newAxis, 0...]
        let ids: [Int32] = [5, 7, 9, 11, 13]
        let layers = model.model.decoder.layers

        let full = model.model.decoder(
            MLXArray(ids).reshaped(1, -1), memory: memory, memoryMask: mask,
            cache: layers.map { _ in KVCacheSimple() }, crossCache: layers.map { _ in CohereTranscribe2CrossCache() })

        let cache: [KVCache] = layers.map { _ in KVCacheSimple() }
        let crossCache = layers.map { _ in CohereTranscribe2CrossCache() }
        var stepped = model.model.decoder(
            MLXArray(Array(ids[..<3])).reshaped(1, -1), memory: memory, memoryMask: mask,
            cache: cache, crossCache: crossCache)
        for id in ids[3...] {
            stepped = model.model.decoder(
                MLXArray([id]).reshaped(1, 1), memory: memory, memoryMask: mask, cache: cache, crossCache: crossCache)
        }
        // The cached steps see the same history as one pass, up to the attention kernels' rounding...
        #expect(MLX.abs(full[0, -1] - stepped[0, -1]).max().item(Float.self) < 1e-2)
        // ...and far from a step that has none.
        let alone = model.model.decoder(
            MLXArray([ids[4]]).reshaped(1, 1), memory: memory, memoryMask: mask,
            cache: layers.map { _ in KVCacheSimple() }, crossCache: layers.map { _ in CohereTranscribe2CrossCache() })
        #expect(MLX.abs(full[0, -1] - alone[0, -1]).max().item(Float.self) > 0.1)
        #expect(model.model.decoder.embedTokens.asLinear(full).shape == [1, 5, 32])
    }

    @Test func longAudioIsCutAtTheQuietestPointBefore35Seconds() {
        var samples = [Float](repeating: 0.5, count: 50 * 16000)
        let quiet = 32 * 16000
        for i in quiet ..< quiet + 1600 { samples[i] = 0 }
        let waveform = MLXArray(samples)
        #expect(CohereTranscribe2Model.chunkEnd(waveform, from: 0) == quiet)
        #expect(CohereTranscribe2Model.chunkEnd(waveform, from: quiet) == 50 * 16000)
    }

    @Test func chineseAndJapaneseJoinWithoutSpaces() {
        #expect(CohereTranscribe2Model.join(["你好", "世界"], language: "zh") == "你好世界")
        #expect(CohereTranscribe2Model.join(["Hello", "world"], language: "en") == "Hello world")
        #expect(CohereTranscribe2Model.join(["大家好，今天我们讨论定价", "OK"], language: "auto") == "大家好，今天我们讨论定价OK")
        #expect(CohereTranscribe2Model.join(["我要去这个", "university"], language: "auto") == "我要去这个 university")
        #expect(CohereTranscribe2Model.join(["Hello", "world"], language: "auto") == "Hello world")
    }

    @Test func sanitizePreservesFloat32AlignmentHeadsAndMapsOriginalConvolutions() {
        let weights: [String: MLXArray] = [
            "model.decoder.norm.weight": .ones([8]),
            "aux_ctc.boundary_head.out.weight": .ones([2, 4, 1], dtype: .bfloat16),
            "aux_ctc.heads.8.net.1.weight": .ones([4, 4, 1], dtype: .bfloat16),
            "encoder.pre_encode.conv.0.weight": .ones([4, 1, 3, 3]),
            "preprocessor.featurizer.window": .ones([400]),
            "proj_out.weight": .ones([32, 8]),
        ]
        let output = CohereTranscribe2Model.sanitize(weights, tieWordEmbeddings: true, expectedShapes: [
            "word_boundary_head.classifier.weight": [2, 1, 4],
            "word_timestamp_head.8.weight": [4, 1, 4],
            "model.encoder.subsampler.layers.0.weight": [4, 3, 3, 1],
        ])
        #expect(output.count == 4)
        #expect(output["word_boundary_head.classifier.weight"]?.shape == [2, 1, 4])
        #expect(output["word_timestamp_head.8.weight"]?.dtype == .float32)
        #expect(output["model.encoder.subsampler.layers.0.weight"]?.shape == [4, 3, 3, 1])
    }

    @Test func alignmentConfigurationAndHeadShapes() throws {
        var config = try tinyCohere2Config()
        config.alignment = try JSONDecoder().decode(CohereTranscribe2AlignmentConfig.self, from: Data(#"{"word_timestamp_layer":0,"word_boundary_layer":1,"vocab_size":20,"hidden_size":8}"#.utf8))
        let model = CohereTranscribe2Model(config)
        let shapes = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        #expect(shapes["word_timestamp_head.0.weight"] == [20, 1, 16])
        #expect(shapes["word_boundary_head.subframe_embeddings"] == [8, 8])
        let features = MLXRandom.normal([1, 81, 16], key: MLXRandom.key(3))
        let (_, _, states) = model.model.encoder.encode(features, lengths: MLXArray([Int32(80)]), capture: [0, 1])
        let head = try #require(model.wordBoundaryHead)
        let boundary = head(try #require(states[1]), features: features[0..., ..<80, 0...])
        #expect(boundary.shape == [1, 80, 2])
        #expect(MLX.isNaN(boundary).any().item(Bool.self) == false)
    }

    @Test func alignmentNormalizationMatchesReference() {
        #expect(CohereTranscribe2WordAligner.normalizeText("Straße İΣς K ﬃ １２.３!") == "strasse i̇σσ k ffi 12.3")
        #expect(CohereTranscribe2WordAligner.normalizeText("你好 世界。", language: "zh") == "你好世界")
        #expect(CohereTranscribe2WordAligner.normalizeText("一.二 ¹.²") == "一二 1.2")
        #expect(CohereTranscribe2WordAligner.normalizePiece("▁HELLO!") == "▁hello")
        #expect(CohereTranscribe2WordAligner.normalizePiece("<0xE2>") == "<0xE2>")
        #expect(CohereTranscribe2WordAligner.normalizePiece("▁!?") == "")
    }

    @Test func ctcRepeatedLabelsAndTiesMatchReference() throws {
        let zeros = [Float](repeating: 0, count: 16)
        let repeated = try CohereTranscribe2WordAligner.ctcSpans(logits: zeros, classes: 4, labels: [1, 1], blank: 3)
        #expect(repeated.map { [$0.0, $0.1] } == [[0, 1], [2, 3]])
        let distinct = try CohereTranscribe2WordAligner.ctcSpans(logits: zeros, classes: 4, labels: [1, 2], blank: 3)
        #expect(distinct.map { [$0.0, $0.1] } == [[0, 1], [1, 2]])
        #expect(throws: (any Error).self) {
            try CohereTranscribe2WordAligner.ctcSpans(logits: Array(zeros.prefix(8)), classes: 4, labels: [1, 1], blank: 3)
        }
    }

    @Test func boundaryRefinementMatchesReferenceAndRejectsImpossibleDurations() throws {
        var starts = [Double](repeating: -10, count: 32), ends = starts
        starts[3] = 0; starts[17] = 0; ends[12] = 0; ends[26] = 0
        let result = try CohereTranscribe2WordAligner.placeBoundaries(
            startScores: starts, endScores: ends, anchors: [(0, 8), (16, 24)])
        #expect(result.map { [$0.0, $0.1] } == [[3, 12], [17, 26]])
        #expect(throws: (any Error).self) {
            try CohereTranscribe2WordAligner.placeBoundaries(startScores: [0, 0], endScores: [0, 0], anchors: [(0, 1)])
        }
    }
}

/// Opt-in: set COHERE_TRANSCRIBE2_MODEL_DIR to a downloaded MLX checkpoint, such as
/// mlx-community/cohere-transcribe-2.0-nano-8bit. Never downloads in CI.
struct CohereTranscribe2CheckpointTests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["COHERE_TRANSCRIBE2_MODEL_DIR"] != nil))
    func transcribesTheTestRecording() async throws {
        let path = try #require(ProcessInfo.processInfo.environment["COHERE_TRANSCRIBE2_MODEL_DIR"])
        let loaded = try await STT.loadModel(modelRepo: path)
        let model = try #require(loaded as? CohereTranscribe2Model)
        #expect(model.supportsWordTimestamps)
        #expect(try model.promptTokens(language: "en") == [13764, 7, 4, 5, 221, 62])
        #expect(try model.promptTokens(language: "auto") == [13764, 7, 4, 5, 221, 21])
        #expect(try model.promptTokens(language: "en", transcriptMode: "clean") != model.promptTokens(language: "en"))

        let url = try #require(Bundle.module.url(forResource: "multi_speaker", withExtension: "wav", subdirectory: "media"))
        let (_, audio) = try loadAudioArray(from: url, sampleRate: model.sampleRate)
        let parameters = STTGenerateParameters(maxTokens: 512, temperature: 0, topP: 1, language: "en")
        let options = CohereTranscribe2Options(wordTimestamps: true)
        let output = try model.generate(audio: audio, generationParameters: parameters, options: options)
        #expect(output.text.contains("This is Diane in New Jersey."))
        #expect(output.text.contains("originally from Chicago"))

        var streamed = ""
        var result: STTOutput?
        for try await event in model.generateStream(audio: audio, generationParameters: parameters, options: options) {
            switch event {
            case .token(let token): streamed += token
            case .result(let output): result = output
            default: break
            }
        }
        #expect(result?.text == output.text)
        #expect(streamed == output.text)
        let words = try #require(output.segments?.first?["words"] as? [[String: Any]])
        #expect(!words.isEmpty)
        let streamedWords = try #require(result?.segments?.first?["words"] as? [[String: Any]])
        #expect(NSDictionary(dictionary: ["words": words]).isEqual(to: ["words": streamedWords]))

        // 90 s: three chunks, cut where the recording repeats.
        let long = try model.generate(audio: MLX.concatenated([audio, audio, audio]), generationParameters: parameters, options: options)
        #expect(long.segments?.count == 3)
        #expect(long.text == [output.text, output.text, output.text].joined(separator: " "))
        for segment in long.segments ?? [] {
            let start = try #require(segment["start"] as? Double)
            let end = try #require(segment["end"] as? Double)
            let words = try #require(segment["words"] as? [[String: Any]])
            var previousEnd = start
            for word in words {
                let wordStart = try #require(word["start"] as? Double)
                let wordEnd = try #require(word["end"] as? Double)
                #expect(wordStart >= previousEnd - 0.001)
                #expect(wordEnd >= wordStart + 0.059)
                #expect(wordEnd <= end + 0.001)
                previousEnd = wordEnd
            }
        }
    }
}
