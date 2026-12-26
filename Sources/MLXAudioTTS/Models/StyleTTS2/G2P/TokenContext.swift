import Foundation

class TokenContext {
    var futureVowel: Bool?
    var futureTo: Bool
    /// The Penn tag of a verb whose sound its tense decides, such as "read".
    var tense: String?

    init(futureVowel: Bool? = nil, futureTo: Bool = false, tense: String? = nil) {
        self.futureVowel = futureVowel
        self.futureTo = futureTo
        self.tense = tense
    }
}
