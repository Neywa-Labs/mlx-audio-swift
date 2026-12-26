import NaturalLanguage

/// Tells apart the tenses of verbs spelled the same in each but said differently, as
/// `NLTagger` only says that a word is a verb.
enum VerbTense {
  private static let words: Set<String> = ["read", "reread", "wound"]
  /// Verbs after these are in their base form.
  private static let beforeBase: Set<String> = [
    "to", "do", "does", "did", "don", "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "ca", "wo", "sha", "'ll", "’ll", "'d", "’d", "let", "lets", "help", "helped", "make", "makes", "made", "cannot",
    "hear", "heard", "see", "saw", "watch", "watched", "please", "dare", "need", "better",
  ]
  private static let alsoNouns: Set<String> = ["may", "might", "help", "need", "watch"]
  /// As in "had him read it".
  private static let objects: Set<String> = ["me", "him", "them", "us"]
  private static let beforeParticiple: Set<String> = [
    "have", "has", "had", "having", "'ve", "’ve", "is", "are", "was", "were", "be", "been", "being", "am", "get", "got",
  ]

  static func tags(for tokens: [MToken]) -> [String.Index: String] {
    var tags: [String.Index: String] = [:]
    for (index, token) in tokens.enumerated() where words.contains(token.text.lowercased()) && token.tag == .verb {
      // "read-only" is always said in the present tense.
      if tokens.dropFirst(index + 1).prefix(2).map({ $0.text.lowercased() }) == ["-", "only"] { continue }
      tags[token.tokenRange.lowerBound] = tag(tokens, index)
    }
    return tags
  }

  private static func tag(_ tokens: [MToken], _ index: Int) -> String {
    if index > 0, objects.contains(tokens[index - 1].text.lowercased()) { return "VB" }
    var joined = false
    var subject = false
    for back in tokens[..<index].reversed() {
      let word = back.text.lowercased()
      // As in "to the window" or "in May".
      let other = back.tag == .preposition || (back.tag == .noun && alsoNouns.contains(word))
      if beforeBase.contains(word), !other { return "VB" }
      if beforeParticiple.contains(word) { return "VBN" }
      switch back.tag {
      case .conjunction?:
        if subject || !["and", "or", "then"].contains(word) { return "VBD" }
        joined = true
      case .verb?:
        // As in "to sit and read"; "sat and read" is past.
        if !joined || word.hasSuffix("ed") { return "VBD" }
        joined = false
      case .adverb?, .particle?, .determiner?, .adjective?, .number?: break
      case .pronoun?, .noun?, .personalName?: subject = true
      case .openQuote?, .sentenceTerminator?, .otherPunctuation?, .punctuation?, .closeQuote?, .dash?, .openParenthesis?, .closeParenthesis?:
        // With nothing before it to do the reading it is an order.
        return subject || joined ? "VBD" : "VB"
      default: return "VBD"
      }
    }
    return subject || joined ? "VBD" : "VB"
  }
}
