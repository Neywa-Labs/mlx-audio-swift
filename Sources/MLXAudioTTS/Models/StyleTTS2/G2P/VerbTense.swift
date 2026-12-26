import NaturalLanguage

/// Tells apart the tenses of verbs spelled the same in each but said differently, as
/// `NLTagger` only says that a word is a verb.
enum VerbTense {
  private static let words: Set<String> = ["read", "reread", "wound"]
  /// Verbs after these are in their base form.
  private static let beforeBase: Set<String> = [
    "to", "do", "does", "did", "don", "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "ca", "wo", "sha", "'ll", "’ll", "'d", "’d", "let", "lets", "help", "helped", "make", "makes", "made", "cannot",
    "hear", "heard", "see", "saw", "watch", "watched", "please", "dare", "need",
  ]
  private static let beforeParticiple: Set<String> = [
    "have", "has", "had", "having", "'ve", "’ve", "is", "are", "was", "were", "be", "been", "being", "am", "get", "got",
  ]

  static func tags(for tokens: [MToken]) -> [String.Index: String] {
    var tags: [String.Index: String] = [:]
    for (index, token) in tokens.enumerated() where words.contains(token.text.lowercased()) && token.tag == .verb {
      tags[token.tokenRange.lowerBound] = tag(tokens, index)
    }
    return tags
  }

  private static func tag(_ tokens: [MToken], _ index: Int) -> String {
    var joined = false
    var subject = false
    for back in tokens[..<index].reversed() {
      let word = back.text.lowercased()
      if beforeBase.contains(word) { return "VB" }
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
      case .openQuote?, .sentenceTerminator?, .otherPunctuation?, .punctuation?, .closeQuote?, .dash?, .openParenthesis?:
        // With nothing before it to do the reading it is an order.
        return subject || joined ? "VBD" : "VB"
      default: return "VBD"
      }
    }
    return subject || joined ? "VBD" : "VB"
  }
}
