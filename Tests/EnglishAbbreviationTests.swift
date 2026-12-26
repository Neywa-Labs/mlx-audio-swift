import Foundation
import NaturalLanguage
import Testing
@testable import MLXAudioTTS

/// Tokens with the tags `NLTagger` gives them, so the tests don't depend on its version.
private func tokens(_ words: (String, NLTag, String)...) -> [MToken] {
    let text = words.map { $0.0 + $0.2 }.joined()
    var start = text.startIndex
    return words.map { word, tag, whitespace in
        let end = text.index(start, offsetBy: word.count)
        defer { start = text.index(end, offsetBy: whitespace.count) }
        return MToken(text: word, tokenRange: start..<end, tag: tag, whitespace: whitespace)
    }
}

@Suite("English hyphens and abbreviations")
struct EnglishAbbreviationTests {
    @Test func hyphenInsideACompoundIsNotADash() {
        let compound = tokens(("well", .adverb, ""), ("-", .dash, ""), ("known", .adjective, " "), ("man", .noun, ""))
        #expect(EnglishG2P.joinsWords(compound, at: 1))
        let spaced = tokens(("late", .adverb, " "), ("-", .dash, " "), ("again", .adverb, ""))
        #expect(!EnglishG2P.joinsWords(spaced, at: 1))
        let range = tokens(("3", .number, ""), ("-", .dash, ""), ("4", .number, ""))
        #expect(!EnglishG2P.joinsWords(range, at: 1))
    }

    @Test func saintAndNumber() {
        let saint = tokens(("St", .noun, ""), (".", .sentenceTerminator, " "), ("Clair", .personalName, ""))
        EnglishG2P.expandAbbreviations(saint)
        #expect(saint[0].phonemes == "sənt")
        #expect(saint[1].phonemes == "")

        let number = tokens(("No", .determiner, ""), (".", .sentenceTerminator, " "), ("4", .number, ""))
        EnglishG2P.expandAbbreviations(number)
        #expect(number[0].`_`.alias == "number")

        let refusal = tokens(("No", .interjection, ""), (".", .sentenceTerminator, " "), ("Never", .adverb, ""))
        EnglishG2P.expandAbbreviations(refusal)
        #expect(refusal[0].`_`.alias == nil)
        #expect(refusal[1].phonemes == nil)
    }
}
