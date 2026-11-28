import Foundation
import MLX
import MLXAudioCore
import Testing

@testable import MLXAudioSTT

@Suite(.serialized)
struct Qwen3ForcedAlignerTests {
    private func smallConfig() -> Qwen3ASRConfig {
        Qwen3ASRConfig(
            audioConfig: Qwen3AudioEncoderConfig(
                numMelBins: 128,
                encoderLayers: 1,
                encoderAttentionHeads: 2,
                encoderFfnDim: 32,
                dModel: 16,
                outputDim: 16,
                downsampleHiddenSize: 4
            ),
            textConfig: Qwen3TextConfig(
                vocabSize: 8,
                hiddenSize: 16,
                intermediateSize: 32,
                numHiddenLayers: 1,
                numAttentionHeads: 2,
                numKeyValueHeads: 1,
                headDim: 8
            ),
            audioTokenId: 2,
            audioStartTokenId: 1,
            audioEndTokenId: 3,
            classifyNum: 4
        )
    }

    @Test func tokenizeSpaceLangSplitsAllWhitespace() {
        let processor = ForceAlignProcessor()
        let (words, _) = processor.encodeTimestamp(
            text: "Hello\nworld\tfoo  bar\r\nbaz",
            language: "English"
        )
        #expect(words == ["Hello", "world", "foo", "bar", "baz"])
    }

    @Test func preprocessAudioMatchesASRSlaneyPeriodicFrontend() {
        let config = smallConfig()
        let asr = Qwen3ASRModel(config)
        let aligner = Qwen3ForcedAlignerModel(config)

        let sampleCount = 16000
        let audio = MLXArray((0..<sampleCount).map { sin(Float($0) * 0.05) })

        let (asrFeatures, asrMask, asrTokens) = asr.preprocessAudio(audio)
        let (alignerFeatures, alignerMask, alignerTokens) = aligner.preprocessAudio(audio)
        eval(asrFeatures, asrMask, alignerFeatures, alignerMask)

        #expect(alignerTokens == asrTokens)
        #expect(alignerFeatures.shape == asrFeatures.shape)
        #expect(alignerMask.asArray(Int32.self) == asrMask.asArray(Int32.self))
        #expect(MLX.abs(alignerFeatures - asrFeatures).max().item(Float.self) < 1e-6)
    }
}
