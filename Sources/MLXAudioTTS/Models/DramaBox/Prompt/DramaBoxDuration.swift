import Foundation

/// How long DramaBox renders a prompt. DramaBox generates a fixed-length clip, so
/// the duration has to fit the spoken text: too short and the model squeezes or
/// skips words. Ported from mlx-audio's `dramabox/duration.py` and
/// `resolve_generation_duration` in `dramabox/sampling.py`.
enum DramaBoxDuration {
    /// The requested duration if positive, else the estimate times `multiplier`.
    static func resolve(
        prompt: String,
        requested: Float?,
        multiplier: Float = 1.1,
        speed: Float = 1.0
    ) -> Float {
        if let requested, requested > 0 {
            return requested
        }
        return max(3.0, roundToTenth(estimateSpeechDuration(prompt, speed: speed) * multiplier))
    }

    /// Seconds of speech for the quoted text (or the text after a colon, or the
    /// whole prompt), plus time for sentence ends and non-verbal cues.
    static func estimateSpeechDuration(_ text: String, speed: Float = 1.0) -> Float {
        var quotes = captures(#""([^"]+)""#, in: text)
        if quotes.isEmpty {
            quotes = captures(singleQuotePattern, in: text).filter { quote in
                quote.split(whereSeparator: \.isWhitespace).count > 3
            }
        }
        let spoken: String
        if !quotes.isEmpty {
            spoken = quotes.joined(separator: " ")
        } else if let colon = text.firstIndex(of: ":") {
            spoken = text[text.index(after: colon)...].trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            spoken = text
        }

        let length = Float(spoken.unicodeScalars.count)
        var charsPerSecond: Float = 14.0
        if length < 40 {
            charsPerSecond *= 0.6
        } else if length < 80 {
            charsPerSecond *= 0.8
        }
        var duration = length / (charsPerSecond * speed)
        let sentenceEnds = spoken.filter { $0 == "." || $0 == "!" || $0 == "?" }.count
        duration += Float(sentenceEnds) * 0.3
        duration += nonverbalDuration(text)
        return max(3.0, roundToTenth(duration + 2.0))
    }

    private static let singleQuotePattern = #"'((?:[^']|'(?![\s.,!?)\]]))+)'"#

    private static let nonverbalCues: [(String, Float)] = [
        (#"\bsighs?\b"#, 0.8),
        (#"\bshaky breath\b"#, 1.0),
        (#"\bbreathing deeply\b"#, 1.0),
        (#"\bgasps?\b"#, 0.5),
        (#"\bburps?\b"#, 0.5),
        (#"\byawns?\b"#, 1.0),
        (#"\bpants?\b"#, 0.8),
        (#"\bwheezes?\b"#, 0.8),
        (#"\bcoughs?\b"#, 0.8),
        (#"\bsniffles?\b"#, 0.5),
        (#"\bsnorts?\b"#, 0.3),
        (#"\bgroans?\b"#, 0.8),
        (#"\blong pause\b"#, 1.0),
        (#"\bpauses? briefly\b"#, 0.3),
        (#"\bpauses?\b"#, 0.5),
        (#"\bsilence\b"#, 1.0),
        (#"\blets? the .{1,20} hang\b"#, 1.0),
        (#"\blets? .{1,20} sink in\b"#, 1.0),
        (#"\bslams?\b"#, 0.5),
        (#"\bclaps?\b"#, 0.3),
        (#"\bdraws? (?:his|her|a) sword\b"#, 0.5),
        (#"\btakes? a (?:drag|swig|sip|drink)\b"#, 0.5),
        (#"\bwhistles?\b"#, 1.0),
        (#"\bhums?\b"#, 0.8),
        (#"\bmutters?\b"#, 1.5),
        (#"\bmumbles?\b"#, 1.0),
        (#"\bwhispers?\b"#, 0.0),
        (#"\bclears? (?:his|her) throat\b"#, 0.5),
        (#"\bgulps?\b"#, 0.5),
        (#"\bswallows?\b"#, 0.5),
        (#"\bvoice (?:breaks?|cracks?|trembles?|drops?|rises?)\b"#, 0.5),
        (#"\bsteadies? (?:him|her)self\b"#, 1.0),
        (#"\bcatches? (?:his|her) breath\b"#, 1.0),
        (#"\bcomposes? (?:him|her)self\b"#, 0.8),
        (#"\bdemeanor shifts?\b"#, 0.5),
        (#"\bsettles? in\b"#, 0.5),
        (#"\bleans? in\b"#, 0.3),
        (#"\bwipes? (?:his|her) eyes\b"#, 0.5),
    ]

    private static let laughVerbs: [(String, Float)] = [
        (#"\blaugh(?:s|ed|ing)?\b"#, 1.5),
        (#"\bcackl(?:e|es|ed|ing)\b"#, 1.5),
        (#"\bchuckl(?:e|es|ed|ing)\b"#, 1.0),
        (#"\bgiggl(?:e|es|ed|ing)\b"#, 1.0),
        (#"\bsnicker(?:s|ed|ing)?\b"#, 0.8),
        (#"\bcru?el laugh\b"#, 1.5),
    ]

    private static let shortLaughModifier = #"^\s*(?:[a-z]+ly )?(?:briefly|shortly|once|quickly)"#
    private static let longLaughModifier = #"^\s*(?:[a-z]+ly )?(?:maniacally|heartily|uproariously|"#
        + #"uncontrollably|hysterically|darkly|wickedly|evilly|loudly|long)"#
        + #"|^\s*between phrases"#

    static func nonverbalDuration(_ text: String) -> Float {
        var extra: Float = 0
        for (pattern, seconds) in nonverbalCues {
            extra += seconds * Float(matches(pattern, in: text).count)
        }
        return extra + laughDuration(text)
    }

    private static func laughDuration(_ text: String) -> Float {
        let nsText = text as NSString
        var total: Float = 0
        for (pattern, seconds) in laughVerbs {
            for match in matches(pattern, in: text) {
                let end = match.range.location + match.range.length
                let context = nsText.substring(with: NSRange(location: end, length: min(40, nsText.length - end)))
                if !matches(shortLaughModifier, in: context).isEmpty {
                    total += seconds * 0.4
                } else if !matches(longLaughModifier, in: context).isEmpty {
                    total += seconds * 1.2
                } else {
                    total += seconds
                }
            }
        }

        let quoted = captures(#""([^"]+)""#, in: text) + captures(singleQuotePattern, in: text)
        for quote in quoted {
            for run in matches(#"(?:h[ae]){3,}|(?:h[ae][ \-]?){3,}"#, in: quote) {
                let runText = (quote as NSString).substring(with: run.range)
                let syllables = matches("h[ae]", in: runText).count
                total += 0.2 * Float(max(syllables - 2, 0))
            }
        }
        return total
    }

    /// Python's `round(x, 1)`.
    private static func roundToTenth(_ value: Float) -> Float {
        (value * 10).rounded(.toNearestOrEven) / 10
    }

    private static func matches(_ pattern: String, in text: String) -> [NSTextCheckingResult] {
        guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else {
            return []
        }
        return regex.matches(in: text, range: NSRange(location: 0, length: (text as NSString).length))
    }

    private static func captures(_ pattern: String, in text: String) -> [String] {
        let nsText = text as NSString
        return matches(pattern, in: text).compactMap { match in
            let range = match.range(at: 1)
            return range.location == NSNotFound ? nil : nsText.substring(with: range)
        }
    }
}
