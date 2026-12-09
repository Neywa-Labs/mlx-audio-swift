// Copyright © 2023-2024 Prince Canuma and contributors (https://github.com/Blaizzy/mlx-audio)
import Foundation

/// Kaiser-best polyphase FIR, matching scipy.signal.resample_poly with
/// edge extension and the reference's 64-zero, high-attenuation filter.
package func kaiserResampleAudio(_ samples: [Float], from source: Int, to target: Int) -> [Float] {
    guard source != target, !samples.isEmpty else { return samples }
    func gcd(_ a: Int, _ b: Int) -> Int { b == 0 ? a : gcd(b, a % b) }
    func i0(_ value: Double) -> Double {
        var term = 1.0, sum = 1.0
        for i in 1...80 {
            term *= value * value / (4 * Double(i * i)); sum += term
            if term < sum * 1e-16 { break }
        }
        return sum
    }
    let divisor = gcd(source, target), up = target / divisor, down = source / divisor
    let half = 64 * max(up, down), cutoff = 0.9475937167399596 / Double(max(up, down)), beta = 14.769656459379492
    let denominator = i0(beta)
    var filter = (0...(2 * half)).map { i -> Double in
        let offset = Double(i - half), argument = cutoff * offset
        let sinc = argument == 0 ? 1 : sin(Double.pi * argument) / (Double.pi * argument)
        let radius = offset / Double(half)
        return cutoff * sinc * i0(beta * sqrt(max(0, 1 - radius * radius))) / denominator
    }
    let scale = Double(up) / filter.reduce(0, +)
    for i in filter.indices { filter[i] *= scale }
    let count = (samples.count * up + down - 1) / down
    var output = [Float](repeating: 0, count: count)
    for n in 0..<count {
        let center = n * down + half
        let first = Int(ceil(Double(center - 2 * half) / Double(up)))
        let last = center / up
        var value = 0.0
        for k in first...last {
            let tap = center - k * up
            value += Double(samples[min(max(k, 0), samples.count - 1)]) * filter[tap]
        }
        output[n] = Float(value)
    }
    return output
}
