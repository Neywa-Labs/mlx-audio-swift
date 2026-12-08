import Foundation
import MLX
import MLXAudioCore
import MLXRandom

/// The Cohere Transcribe 2 feature extractor: dither, 0.97 pre-emphasis, a centered 512-point
/// STFT with a symmetric 400-sample Hann window and 160-sample hop, 128 Slaney mel filters,
/// natural log, then per-feature normalization over the complete hop frames (sample variance).
/// Frames past those are zeroed. Matches `CohereAsrFeatureExtractor` as mlx-audio runs it.
enum CohereTranscribe2Audio {
    static let sampleRate = 16000
    static let nFft = 512
    static let winLength = 400
    static let hopLength = 160
    static let preemphasis: Float = 0.97
    static let logGuard: Float = pow(2, -24)
    static let normalizeEps: Float = 1e-5

    static func melFilterbank(numMels: Int) -> MLXArray {
        melFilters(
            sampleRate: sampleRate, nFft: nFft, nMels: numMels, fMin: 0,
            fMax: Float(sampleRate) / 2, norm: "slaney", melScale: .slaney)
    }

    static func window() -> MLXArray {
        let left = (nFft - winLength) / 2
        return MLX.concatenated([
            MLXArray.zeros([left], type: Float.self),
            hanningWindow(size: winLength, periodic: false),
            MLXArray.zeros([nFft - winLength - left], type: Float.self),
        ])
    }

    /// Features `[1, frames, mels]` and the number of valid frames for a mono waveform.
    static func features(_ audio: MLXArray, filters: MLXArray, dither: Float = 1e-5) -> (MLXArray, Int) {
        var x = audio.asType(.float32)
        let count = x.dim(0)
        if dither > 0 {
            // A fixed key per length, as the reference does, so results are reproducible.
            x = x + dither * MLXRandom.normal([count], key: MLXRandom.key(UInt64(count)))
        }
        if count > 1 {
            x = MLX.concatenated([x[0 ..< 1], x[1...] - preemphasis * x[..<(count - 1)]])
        }
        let spectrum = stft(audio: x, window: window(), nFft: nFft, hopLength: hopLength, padMode: .constant)
        var mel = MLX.log(MLX.matmul(MLX.abs(spectrum).square(), filters) + logGuard)
        let frames = mel.dim(0)
        let valid = min(count / hopLength, frames)
        if valid > 0 {
            let head = mel[..<valid]
            let mean = head.mean(axis: 0, keepDims: true)
            let variance = valid > 1
                ? ((head - mean).square().sum(axis: 0, keepDims: true) / Float(valid - 1))
                : MLXArray.zeros(like: mean)
            mel = (mel - mean) / (MLX.sqrt(variance) + normalizeEps)
        }
        if valid < frames {
            let keep = MLXArray(0 ..< Int32(frames)) .< Int32(valid)
            mel = MLX.where(keep.expandedDimensions(axis: 1), mel, MLXArray(Float(0)))
        }
        return (mel.expandedDimensions(axis: 0), valid)
    }
}
