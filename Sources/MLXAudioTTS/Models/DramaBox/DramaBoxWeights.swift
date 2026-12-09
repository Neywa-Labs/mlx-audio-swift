import Foundation
import HuggingFace
@preconcurrency import MLX
import MLXAudioCore
import MLXNN

/// How a DramaBox audio checkpoint stores its weights.
enum DramaBoxCheckpointLayout: Sendable, Equatable {
    /// Resemble AI's original files, `dramabox-dit-v1.safetensors` and
    /// `dramabox-audio-components.safetensors`, with PyTorch conv layouts
    /// (`appautomaton/dramabox-tts-3.3b-bf16-mlx`).
    case original
    /// The mlx-audio conversion, `model-0000N-of-0000M.safetensors`, with renamed
    /// tensors and MLX conv layouts (`mlx-community/ResembleAI-Dramabox`).
    case mlxAudio

    static func detect(in directory: URL) -> DramaBoxCheckpointLayout? {
        let original = [dramaBoxDiTWeightFile, dramaBoxAudioComponentsFile]
        if original.allSatisfy({ DramaBoxWeights.fileExistsAndNonEmpty(directory.appendingPathComponent($0)) }) {
            return .original
        }
        if !DramaBoxWeights.modelShards(in: directory).isEmpty {
            return .mlxAudio
        }
        return nil
    }

    /// The text encoder each layout was converted against.
    var defaultGemmaRepository: String {
        switch self {
        case .original: dramaBoxAppAutomatonGemmaRepository
        case .mlxAudio: dramaBoxDefaultGemmaRepository
        }
    }
}

/// Audio-stack weights keyed by the original checkpoint names.
struct DramaBoxCheckpoint {
    let layout: DramaBoxCheckpointLayout
    let state: [String: MLXArray]

    /// Original checkpoints keep PyTorch conv layouts; the mlx-audio conversion
    /// already stores them in MLX layout.
    var convWeightsNeedTranspose: Bool { layout == .original }
}

enum DramaBoxWeights {
    static func isLocalCheckpointDirectory(_ url: URL) -> Bool {
        var isDirectory: ObjCBool = false
        let fm = FileManager.default
        guard fm.fileExists(atPath: url.path, isDirectory: &isDirectory), isDirectory.boolValue else {
            return false
        }
        let config = url.appendingPathComponent("config.json")
        guard fm.fileExists(atPath: config.path) else { return false }
        return directoryHasNonEmptySafetensors(url)
    }

    static func fileExistsAndNonEmpty(_ url: URL) -> Bool {
        guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey, .isSymbolicLinkKey]) else {
            return FileManager.default.fileExists(atPath: url.path)
        }
        if values.isRegularFile == true || values.isSymbolicLink == true {
            return (values.fileSize ?? 1) > 0 || FileManager.default.fileExists(atPath: url.path)
        }
        return FileManager.default.fileExists(atPath: url.path)
    }

    static func directoryHasNonEmptySafetensors(_ directory: URL) -> Bool {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.fileSizeKey],
            options: [.skipsHiddenFiles]
        )) ?? []
        return files.contains { file in
            file.pathExtension == "safetensors" && fileExistsAndNonEmpty(file)
        }
    }

    /// `model.safetensors`, or `model-*.safetensors` shards in name order.
    static func modelShards(in directory: URL) -> [URL] {
        let shards = ((try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? [])
            .filter { url in
                let name = url.lastPathComponent
                return name.hasPrefix("model-") && name.hasSuffix(".safetensors") && fileExistsAndNonEmpty(url)
            }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        if !shards.isEmpty { return shards }
        let single = directory.appendingPathComponent("model.safetensors")
        return fileExistsAndNonEmpty(single) ? [single] : []
    }

    /// A local directory, else a Hugging Face repo resolved through `ModelUtils`.
    static func resolveDirectory(
        spec: String,
        additionalMatchingPatterns: [String] = [],
        cache: HubCache,
        hfToken: String?
    ) async throws -> URL {
        let trimmed = spec.trimmingCharacters(in: .whitespacesAndNewlines)
        let localURL = URL(fileURLWithPath: (trimmed as NSString).expandingTildeInPath)
        if isLocalCheckpointDirectory(localURL) {
            return localURL
        }
        guard let repoID = Repo.ID(rawValue: trimmed) else {
            throw DramaBoxError.invalidRepositoryID(spec)
        }
        return try await ModelUtils.resolveOrDownloadModel(
            repoID: repoID,
            requiredExtension: "safetensors",
            additionalMatchingPatterns: additionalMatchingPatterns,
            hfToken: hfToken,
            cache: cache
        )
    }

    static func resolveGemmaDirectory(
        spec: String,
        cache: HubCache,
        hfToken: String?
    ) async throws -> URL {
        let directory = try await resolveDirectory(
            spec: spec,
            additionalMatchingPatterns: ["tokenizer.model"],
            cache: cache,
            hfToken: hfToken
        )
        guard fileExistsAndNonEmpty(directory.appendingPathComponent("tokenizer.json")) else {
            throw DramaBoxError.missingGemmaBackbone("tokenizer.json missing at \(directory.path)")
        }
        return directory
    }

    /// The text encoder named by an mlx-audio `config.json`, else the layout's default.
    static func gemmaRepository(for audioDirectory: URL, layout: DramaBoxCheckpointLayout) -> String {
        if layout == .mlxAudio,
           let data = try? Data(contentsOf: audioDirectory.appendingPathComponent("config.json")),
           let payload = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let encoder = (payload["text_encoder"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
           !encoder.isEmpty
        {
            return encoder
        }
        return layout.defaultGemmaRepository
    }

    static func loadAudioCheckpoint(from directory: URL) throws -> DramaBoxCheckpoint {
        switch DramaBoxCheckpointLayout.detect(in: directory) {
        case .original:
            let state = try loadSafetensors(
                from: directory,
                files: [dramaBoxDiTWeightFile, dramaBoxAudioComponentsFile]
            )
            return DramaBoxCheckpoint(layout: .original, state: state)
        case .mlxAudio:
            var state: [String: MLXArray] = [:]
            for url in modelShards(in: directory) {
                for (key, value) in try MLX.loadArrays(url: url) {
                    if let original = originalKey(forMLXAudioKey: key) {
                        state[original] = value
                    }
                }
            }
            return DramaBoxCheckpoint(layout: .mlxAudio, state: state)
        case nil:
            throw DramaBoxError.missingCheckpoint(
                directory,
                "\(dramaBoxDiTWeightFile) + \(dramaBoxAudioComponentsFile), or model-*.safetensors"
            )
        }
    }

    /// Maps an mlx-audio tensor name back to the original checkpoint name
    /// (the inverse of `_rename_key` in mlx-audio's `dramabox/convert.py`).
    /// Returns nil for tensors the original layout does not have.
    static func originalKey(forMLXAudioKey key: String) -> String? {
        let renames: [(String, String)] = [
            ("text_conditioner.audio_connector.", "model.diffusion_model.audio_embeddings_connector."),
            ("text_conditioner.feature_extractor.", "text_embedding_projection."),
            ("text_conditioner.text_embedding_projection.", "text_embedding_projection."),
            ("transformer.", "model.diffusion_model."),
            // The converter copies the VAE statistics under both halves; one copy is enough.
            ("audio_vae.decoder.per_channel_statistics.", "audio_vae.per_channel_statistics."),
        ]
        if key.hasPrefix("audio_vae.encoder.per_channel_statistics.") {
            return nil
        }
        for (from, to) in renames where key.hasPrefix(from) {
            return to + key.dropFirst(from.count)
        }
        return key
    }

    static func loadSafetensors(from directory: URL, files: [String]) throws -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        for name in files {
            let url = directory.appendingPathComponent(name)
            guard fileExistsAndNonEmpty(url) else {
                throw DramaBoxError.missingCheckpoint(directory, name)
            }
            let loaded = try MLX.loadArrays(url: url)
            weights.merge(loaded) { _, new in new }
        }
        return weights
    }

    /// Text-model weights from a Gemma 3 checkpoint. A full multimodal checkpoint
    /// (`language_model.model.*`) is reduced to its text model; the vision tower
    /// and projector are dropped.
    static func loadGemmaShards(from directory: URL) throws -> [String: MLXArray] {
        let files = modelShards(in: directory)
        guard !files.isEmpty else {
            throw DramaBoxError.missingGemmaBackbone("No safetensors under \(directory.path)")
        }
        var weights: [String: MLXArray] = [:]
        for url in files {
            weights.merge(try MLX.loadArrays(url: url)) { _, new in new }
        }
        return gemmaTextWeights(weights)
    }

    static func gemmaTextWeights(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        let prefix = "language_model.model."
        guard weights.keys.contains(where: { $0.hasPrefix(prefix) }) else {
            return weights
        }
        var text: [String: MLXArray] = [:]
        for (key, value) in weights where key.hasPrefix(prefix) {
            text[String(key.dropFirst(prefix.count))] = value
        }
        return text
    }
}

func dramaBoxFilterPrefix(_ state: [String: MLXArray], prefix: String) -> [String: MLXArray] {
    var out: [String: MLXArray] = [:]
    out.reserveCapacity(state.count)
    for (key, value) in state where key.hasPrefix(prefix) {
        out[String(key.dropFirst(prefix.count))] = value
    }
    return out
}

func dramaBoxLoadModuleWeights(
    _ module: Module,
    state: [String: MLXArray],
    prefix: String,
    remap: ((String) -> String)? = nil,
    transform: ((String, MLXArray) -> MLXArray)? = nil
) throws {
    var sub = dramaBoxFilterPrefix(state, prefix: prefix)
    if let remap {
        sub = Dictionary(uniqueKeysWithValues: sub.map { (remap($0.key), $0.value) })
    }
    if let transform {
        sub = Dictionary(uniqueKeysWithValues: sub.map { ($0.key, transform($0.key, $0.value)) })
    }
    guard !sub.isEmpty else {
        throw DramaBoxError.generationFailed("No weights with prefix \(prefix)")
    }
    try module.update(parameters: ModuleParameters.unflattened(sub), verify: .all)
}
