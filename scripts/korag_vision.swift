// 로컬 PNG 경로를 stdin에서 한 줄씩 받아 Apple Vision OCR 결과를 JSONL로 출력한다.
import Foundation
import Vision

func emit(_ object: [String: Any]) throws {
    let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data([10]))
}

func request() -> VNRecognizeTextRequest {
    let job = VNRecognizeTextRequest()
    job.revision = VNRecognizeTextRequestRevision3
    job.recognitionLevel = .accurate
    job.recognitionLanguages = ["ko-KR", "en-US"]
    job.usesLanguageCorrection = false
    return job
}

let job = request()
let languages = try job.supportedRecognitionLanguages()
guard languages.contains("ko-KR") && languages.contains("en-US") else {
    FileHandle.standardError.write(Data("Missing ko-KR or en-US recognition support\n".utf8))
    exit(2)
}
if CommandLine.arguments.contains("--version") {
    try emit(["engine": "Apple Vision VNRecognizeTextRequest", "revision": job.revision,
              "os": ProcessInfo.processInfo.operatingSystemVersionString,
              "languages": job.recognitionLanguages])
} else {
    while let path = readLine() {
        try autoreleasepool {
            let job = request()
            do {
                try VNImageRequestHandler(url: URL(fileURLWithPath: path)).perform([job])
                let lines: [[String: Any]] = (job.results ?? []).compactMap { observation in
                    guard let candidate = observation.topCandidates(1).first else { return nil }
                    let box = observation.boundingBox
                    return ["text": candidate.string, "confidence": Double(candidate.confidence),
                            "bbox": [box.minX, 1.0 - box.maxY, box.maxX, 1.0 - box.minY]]
                }
                try emit(["lines": lines])
            } catch {
                let failure = error as NSError
                try emit(["error": "\(failure.domain):\(failure.code) \(failure.localizedDescription)"])
            }
        }
    }
}
