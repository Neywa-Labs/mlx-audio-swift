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

@Suite("English words with several pronunciations")
struct EnglishHomographTests {
    private func lexicon() throws -> Lexicon {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("homographs-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let golds = """
            {"read": {"DEFAULT": "ɹˈid", "VBD": "ɹˈɛd", "VBN": "ɹˈɛd"},
             "that": {"DEFAULT": "ðæt", "DT": "ðˈæt"},
             "will": {"DEFAULT": "wɪl", "None": "wˈɪl"},
             "close": {"DEFAULT": "klˈOs", "VERB": "klˈOz"}}
            """
        try Data(golds.utf8).write(to: dir.appendingPathComponent("us_gold.json"))
        try Data("{}".utf8).write(to: dir.appendingPathComponent("us_silver.json"))
        return Lexicon(british: false, directory: dir)
    }

    private func phonemes(_ word: String, _ tag: NLTag, _ ctx: TokenContext) throws -> String? {
        let token = MToken(text: word, tokenRange: word.startIndex..<word.endIndex, tag: tag, whitespace: "")
        return try lexicon().transcribe(token, ctx: ctx).0
    }

    @Test func tenseChoosesTheEntry() throws {
        #expect(try phonemes("read", .verb, TokenContext(futureVowel: false, tense: "VBD")) == "ɹˈɛd")
        #expect(try phonemes("read", .verb, TokenContext(futureVowel: false, tense: "VB")) == "ɹˈid")
    }

    @Test func exactTagComesBeforeItsParent() throws {
        #expect(try phonemes("that", .determiner, TokenContext(futureVowel: false)) == "ðˈæt")
        #expect(try phonemes("close", .verb, TokenContext(futureVowel: false)) == "klˈOz")
    }

    @Test func wordBeforeAPauseUsesItsNoneEntry() throws {
        #expect(try phonemes("will", .verb, TokenContext(futureVowel: nil)) == "wˈɪl")
        #expect(try phonemes("will", .verb, TokenContext(futureVowel: false)) == "wɪl")
    }

    private func tense(_ words: [MToken]) -> String? { VerbTense.tags(for: words).values.first }

    @Test func pastTense() {
        // I read it in a book
        #expect(tense(tokens(("I", .pronoun, " "), ("read", .verb, " "), ("it", .pronoun, ""))) == "VBD")
        // She sat and read
        #expect(tense(tokens(("She", .pronoun, " "), ("sat", .verb, " "), ("and", .conjunction, " "), ("read", .verb, ""))) == "VBD")
        #expect(tense(tokens(("I", .pronoun, " "), ("have", .verb, " "), ("read", .verb, " "), ("it", .pronoun, ""))) == "VBN")
    }

    @Test func baseForm() {
        #expect(tense(tokens(("I", .pronoun, " "), ("will", .verb, " "), ("read", .verb, " "), ("it", .pronoun, ""))) == "VB")
        // to sit and read
        #expect(tense(tokens(("to", .particle, " "), ("sit", .verb, " "), ("and", .conjunction, " "), ("read", .verb, ""))) == "VB")
        // Read it.
        #expect(tense(tokens(("Read", .verb, " "), ("it", .pronoun, ""), (".", .sentenceTerminator, ""))) == "VB")
    }

    @Test func tenseAcrossAClause() {
        let it: (String, NLTag, String) = ("it", .pronoun, "")
        let read: (String, NLTag, String) = ("read", .verb, " ")
        // She opened the book and read it
        #expect(tense(tokens(("She", .pronoun, " "), ("opened", .verb, " "), ("the", .determiner, " "), ("book", .noun, " "), ("and", .conjunction, " "), read, it)) == "VBD")
        // I will wait while he read it
        #expect(tense(tokens(("will", .verb, " "), ("wait", .verb, " "), ("while", .conjunction, " "), ("he", .pronoun, " "), read, it)) == "VBD")
        // "He came, read it" is taken for an order.
        #expect(tense(tokens(("He", .pronoun, " "), ("came", .verb, ""), (",", .punctuation, " "), read, it)) == "VB")
        // ... to me, opened and read it
        #expect(tense(tokens(("to", .particle, " "), ("me", .pronoun, " "), ("opened", .verb, " "), ("and", .conjunction, " "), read, it)) == "VBD")
        // went to the window and read it
        #expect(tense(tokens(("went", .verb, " "), ("to", .preposition, " "), ("the", .determiner, " "), ("window", .noun, " "), ("and", .conjunction, " "), read, it)) == "VBD")
        // In May I read it
        #expect(tense(tokens(("In", .preposition, " "), ("May", .noun, " "), ("I", .pronoun, " "), read, it)) == "VBD")
        // (If you can) read it
        #expect(tense(tokens(("(", .openParenthesis, ""), ("can", .verb, ""), (")", .closeParenthesis, " "), read, it)) == "VB")
    }

    @Test func tenseAfterHelperVerbs() {
        #expect(tense(tokens(("did", .verb, ""), ("n't", .adverb, " "), ("read", .verb, ""))) == "VB")
        #expect(tense(tokens(("sha", .noun, ""), ("n’t", .adverb, " "), ("read", .verb, ""))) == "VB")
        #expect(tense(tokens(("I", .pronoun, ""), ("’ll", .verb, " "), ("read", .verb, ""))) == "VB")
        #expect(tense(tokens(("had", .verb, " "), ("better", .adverb, " "), ("read", .verb, ""))) == "VB")
        #expect(tense(tokens(("had", .verb, " "), ("him", .pronoun, " "), ("read", .verb, ""))) == "VB")
        #expect(tense(tokens(("had", .verb, " "), ("read", .verb, ""))) == "VBN")
        #expect(tense(tokens(("He", .pronoun, " "), ("has", .verb, " "), ("reread", .verb, ""))) == "VBN")
        #expect(tense(tokens(("she", .pronoun, " "), ("wound", .verb, ""))) == "VBD")
    }

    @Test func readOnlyIsNotPast() {
        #expect(tense(tokens(("is", .verb, " "), ("read", .verb, ""), ("-", .dash, ""), ("only", .adverb, ""))) == nil)
        #expect(tense(tokens(("is", .verb, " "), ("read", .verb, ""), ("-", .dash, ""), ("aloud", .adverb, ""))) == "VBN")
    }

    @Test func quotesAreNotPauses() {
        #expect(EnglishG2P.nonQuotePunctuations.isDisjoint(with: "\"“”"))
        #expect(EnglishG2P.nonQuotePunctuations.contains("."))
    }
}
