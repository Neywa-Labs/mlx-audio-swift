import Foundation
import HuggingFace
import MLX
import MLXAudioCore
import MLXNN
import Tokenizers

/// Cohere Transcribe 2 (`cohere_asr_v2`): `CohereLabs/cohere-transcribe-2.0` and its Nano
/// variant, from MLX checkpoints such as `mlx-community/cohere-transcribe-2.0-8bit`.
///
/// Audio longer than 35 s is cut at the quietest point of the last 5 s before each 35 s mark
/// and the pieces are transcribed in turn, as the reference does. `generationParameters.language`
/// is one of `ar de el en es fr it ja ko nl pl pt vi zh`, or `auto` (the default) to detect it.
public final class CohereTranscribe2Model: Module, STTGenerationModel {
    public static let languages = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]

    public let config: CohereTranscribe2Config

    @ModuleInfo(key: "model") var model: CohereTranscribe2Backbone
    @ModuleInfo(key: "proj_out") var projOut: Linear?

    var tokenizer: Tokenizer?
    /// Noise the feature extractor adds before pre-emphasis (`processor_config.json`).
    var dither: Float = 1e-5

    public var defaultGenerationParameters: STTGenerateParameters {
        STTGenerateParameters(maxTokens: 1024, temperature: 0, topP: 1, topK: 0, language: "auto")
    }

    public init(_ config: CohereTranscribe2Config) {
        self.config = config
        _model.wrappedValue = CohereTranscribe2Backbone(config)
        if !config.tieWordEmbeddings {
            _projOut.wrappedValue = Linear(config.decoder.hiddenSize, config.vocabSize, bias: false)
        }
    }

    // MARK: Generation

    public func generate(audio: MLXArray, generationParameters: STTGenerateParameters) -> STTOutput {
        do {
            return try transcribe(audio, parameters: generationParameters, emit: nil)
        } catch {
            preconditionFailure(error.localizedDescription)
        }
    }

    public func generateStream(
        audio: MLXArray, generationParameters: STTGenerateParameters
    ) -> AsyncThrowingStream<STTGeneration, Error> {
        let model = UncheckedSendableBox(self)
        let input = UncheckedSendableBox(audio)
        return makeSTTStream { continuation in
            let result = try model.value.transcribe(input.value, parameters: generationParameters) {
                continuation.yield(.token($0))
            }
            try Task.checkCancellation()
            continuation.yield(.result(result))
        }
    }

    /// The decoder prompt: the start token, then context, transcript, punctuation, mode and language.
    public func promptTokens(language: String = "auto", transcriptMode: String = "verbatim") throws -> [Int] {
        guard let tokenizer else { throw STTError.modelNotInitialized("Cohere Transcribe 2 tokenizer is not loaded") }
        let language = language.lowercased()
        guard language == "auto" || Self.languages.contains(language) else {
            throw STTError.invalidInput("Cohere Transcribe 2 doesn't support language \"\(language)\"")
        }
        guard ["verbatim", "clean"].contains(transcriptMode) else {
            throw STTError.invalidInput("transcriptMode must be verbatim or clean")
        }
        let tags = ["startofcontext", "startoftranscript", "pnc", transcriptMode, language == "auto" ? "unklang" : language]
        return try [config.decoderStartTokenId] + tags.map { tag in
            guard let id = tokenizer.convertTokenToId("<|\(tag)|>") else {
                throw STTError.modelNotInitialized("The tokenizer has no <|\(tag)|> token")
            }
            return id
        }
    }

    func transcribe(
        _ audio: MLXArray, parameters p: STTGenerateParameters, emit: ((String) -> Void)?
    ) throws -> STTOutput {
        guard let tokenizer else { throw STTError.modelNotInitialized("Cohere Transcribe 2 tokenizer is not loaded") }
        let start = Date()
        let waveform = (audio.ndim > 1 ? audio.mean(axis: -1) : audio).asType(.float32)
        let language = (p.language ?? "auto").lowercased()
        let prompt = try promptTokens(language: language)
        let budget = min(p.maxTokens, config.decoder.maxPositionEmbeddings - prompt.count)
        let sampler: any LogitSampler = p.temperature == 0
            ? ArgMaxSampler() : TopPSampler(temperature: p.temperature, topP: p.topP, topK: p.topK)

        var texts: [String] = []
        var segments: [[String: Any]] = []
        var generated = 0
        var emitted = ""
        let total = waveform.dim(0)
        var position = 0
        while position < total && !Task.isCancelled {
            let end = Self.chunkEnd(waveform, from: position)
            var tokens: [Int] = []
            decode(waveform[position ..< end], prompt: prompt, budget: budget, sampler: sampler) { token in
                tokens.append(token)
                guard emit != nil || p.verbose else { return }
                let piece = tokenizer.decode(tokens: tokens, skipSpecialTokens: true)
                let shown = Self.join(texts + [piece.trimmingCharacters(in: .whitespaces)], language: language)
                if let delta = transcriptDelta(from: emitted, to: shown) {
                    emit?(delta)
                    if p.verbose { print(delta, terminator: "") }
                    emitted = shown
                }
            }
            let text = tokenizer.decode(tokens: tokens, skipSpecialTokens: true)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            texts.append(text)
            segments.append([
                "start": Double(position) / Double(sampleRate), "end": Double(end) / Double(sampleRate), "text": text,
            ])
            generated += tokens.count
            position = end
        }
        let text = Self.join(texts, language: language)
        if let tail = transcriptDelta(from: emitted, to: text, complete: true) {
            emit?(tail)
            if p.verbose { print(tail) }
        }
        let elapsed = Date().timeIntervalSince(start)
        let promptCount = prompt.count * texts.count
        Memory.clearCache()
        return STTOutput(
            text: text, segments: segments, language: p.language,
            promptTokens: promptCount, generationTokens: generated, totalTokens: promptCount + generated,
            promptTps: Double(promptCount) / max(elapsed, 0.001),
            generationTps: Double(generated) / max(elapsed, 0.001),
            totalTime: elapsed, peakMemoryUsage: Double(Memory.peakMemory) / 1e9)
    }

    /// Greedy (or sampled) decoding of one chunk; `onToken` gets each token before the end token.
    private func decode(
        _ chunk: MLXArray, prompt: [Int], budget: Int, sampler: any LogitSampler, onToken: (Int) -> Void
    ) {
        guard chunk.dim(0) > 0, budget > 0 else { return }
        let filters = CohereTranscribe2Audio.melFilterbank(numMels: config.encoder.numMelBins)
        let (features, valid) = CohereTranscribe2Audio.features(chunk, filters: filters, dither: dither)
        // The encoder runs in its convolutions' dtype, which quantization leaves alone.
        let dtype = (model.encoder.subsampler.layers[0] as? Conv2d)?.weight.dtype ?? .float32
        let (encoded, mask) = model.encoder(features.asType(dtype), lengths: MLXArray([Int32(valid)]))
        let memory = model.decoder.proj(encoded)
        let memoryMask = mask[0..., .newAxis, .newAxis, 0...]
        let cache: [KVCache] = model.decoder.layers.map { _ in KVCacheSimple() }
        let crossCache = model.decoder.layers.map { _ in CohereTranscribe2CrossCache() }
        var ids = MLXArray(prompt.map(Int32.init)).expandedDimensions(axis: 0)
        for _ in 0 ..< budget {
            if Task.isCancelled { break }
            let hidden = model.decoder(ids, memory: memory, memoryMask: memoryMask, cache: cache, crossCache: crossCache)
            let last = hidden[0..., -1, 0...]
            let logits = projOut.map { $0(last) } ?? model.decoder.embedTokens.asLinear(last)
            let next = sampler.sample(logits: logits.asType(.float32))
            let token = next.item(Int.self)
            if token == config.eosTokenId { break }
            onToken(token)
            ids = MLXArray([Int32(token)]).reshaped(1, 1)
        }
    }

    // MARK: Long audio

    static let chunkSamples = 35 * 16000
    static let searchSamples = 5 * 16000
    static let energyWindow = 1600

    /// Where the chunk starting at `start` ends: 35 s on, or earlier at the quietest 0.1 s of the
    /// last 5 s before that.
    static func chunkEnd(_ waveform: MLXArray, from start: Int) -> Int {
        let total = waveform.dim(0)
        let end = min(start + chunkSamples, total)
        guard end < total else { return end }
        let searchStart = end - searchSamples
        let samples = waveform[searchStart ..< end].asArray(Float.self)
        var best = searchStart
        var lowest = Float.infinity
        for offset in stride(from: 0, to: searchSamples - energyWindow, by: energyWindow) {
            var energy: Float = 0
            for sample in samples[offset ..< offset + energyWindow] { energy += sample * sample }
            energy /= Float(energyWindow)
            if energy < lowest { (lowest, best) = (energy, searchStart + offset) }
        }
        return best
    }

    /// Chinese and Japanese pieces join without spaces; with `auto`, when most letters are theirs.
    static func join(_ texts: [String], language: String) -> String {
        var noSpace = language == "zh" || language == "ja"
        if language == "auto" {
            let letterCategories: Set<Unicode.GeneralCategory> = [
                .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter,
            ]
            let letters = texts.joined().unicodeScalars.filter { letterCategories.contains($0.properties.generalCategory) }
            let cjk = letters.filter(isChineseOrJapanese).count
            noSpace = 2 * cjk > letters.count
        }
        return texts.joined(separator: noSpace ? "" : " ")
    }

    private static func isChineseOrJapanese(_ scalar: Unicode.Scalar) -> Bool {
        let ranges: [ClosedRange<UInt32>] = [
            0x4E00 ... 0x9FFF, 0x3400 ... 0x4DBF, 0x20000 ... 0x2A6DF, 0x2A700 ... 0x2B73F, 0x2B740 ... 0x2B81F,
            0x2B820 ... 0x2CEAF, 0xF900 ... 0xFAFF, 0x2F800 ... 0x2FA1F,
            0x3040 ... 0x309F, 0x30A0 ... 0x30FF, 0x31F0 ... 0x31FF, 0xFF66 ... 0xFF9F,
        ]
        return ranges.contains { $0.contains(scalar.value) }
    }

    // MARK: Loading

    /// Drops what this port doesn't run: the word-timestamp heads, and the tied output projection.
    static func sanitize(_ weights: [String: MLXArray], tieWordEmbeddings: Bool) -> [String: MLXArray] {
        weights.filter { key, _ in
            !key.hasPrefix("word_boundary_head.") && !key.hasPrefix("word_timestamp_head.")
                && !key.hasPrefix("preprocessor.") && !key.hasSuffix("num_batches_tracked")
                && !(tieWordEmbeddings && key.hasPrefix("proj_out."))
        }
    }

    public static func fromPretrained(_ modelRepo: String, cache: HubCache = .default) async throws
        -> CohereTranscribe2Model
    {
        guard let repo = Repo.ID(rawValue: modelRepo) else { throw STTModelError.invalidRepositoryID(modelRepo) }
        let directory = try await ModelUtils.resolveOrDownloadModel(
            repoID: repo, requiredExtension: ".safetensors", cache: cache)
        return try await fromModelDirectory(directory)
    }

    public static func fromModelDirectory(_ directory: URL) async throws -> CohereTranscribe2Model {
        let config = try JSONDecoder().decode(
            CohereTranscribe2Config.self, from: Data(contentsOf: directory.appendingPathComponent("config.json")))
        let model = CohereTranscribe2Model(config)
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }
        guard !files.isEmpty else {
            throw STTError.modelNotInitialized("No Cohere Transcribe 2 safetensors in \(directory.path)")
        }
        var weights: [String: MLXArray] = [:]
        for file in files { weights.merge(try MLX.loadArrays(url: file)) { _, new in new } }
        weights = sanitize(weights, tieWordEmbeddings: config.tieWordEmbeddings)
        if let quantization = config.perLayerQuantization {
            quantize(model: model) { path, _ in
                weights["\(path).scales"] == nil ? nil : quantization.quantization(layer: path)?.asTuple
            }
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        model.tokenizer = try await loadSTTTokenizer(from: directory)
        if let data = try? Data(contentsOf: directory.appendingPathComponent("processor_config.json")),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let extractor = json["feature_extractor"] as? [String: Any],
           let dither = extractor["dither"] as? NSNumber
        {
            model.dither = dither.floatValue
        }
        model.train(false)
        eval(model)
        return model
    }
}
