//
// For licensing see accompanying LICENSE file.
// Copyright (C) 2025 Apple Inc. All Rights Reserved.
//

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXRandom
import MLXHuggingFace
import MLXVLM
import Tokenizers

@Observable
@MainActor
class FastVLMModel {

    public var running = false
    public var modelInfo = ""
    public var output = ""
    public var promptTime: String = ""

    enum LoadState {
        case idle
        case loading(Task<ModelContainer, Error>)
        case loaded(ModelContainer)
    }

    /// parameters controlling the output
    let generateParameters = GenerateParameters(temperature: 0.0)
    /// BRAIN_MAX_TOKENS overrides this (short action answers need about 6).
    let maxTokens = Int(BrainLog.setting("BRAIN_MAX_TOKENS") ?? "") ?? 240

    /// update the display every N tokens -- 4 looks like it updates continuously
    /// and is low overhead.  observed ~15% reduction in tokens/s when updating
    /// on every token
    let displayEveryNTokens = 4

    private var loadState = LoadState.idle
    private var loadError: Error?
    /// The step planned from BRAIN_COMMAND (planned once per launch).
    private var plannedStep: (action: String, target: String, ms: Int)?

    /// Benchmark controls, set from the Mac (see tools/run.sh --env):
    /// BRAIN_WAIT_NOMINAL=1     wait for a cool phone before the first run
    /// BRAIN_MAX_GENERATIONS=N  log "bench_done" and quit after N runs
    private var generationCount = 0
    private var waitedForCool = false
    private var currentTask: Task<Void, Never>?

    enum EvaluationState: String, CaseIterable {
        case idle = "Idle"
        case processingPrompt = "Processing Prompt"
        case generatingResponse = "Generating Response"
    }

    public var evaluationState = EvaluationState.idle

    public init() {}

    /// Model folders found in the app's Documents/models, sorted by name.
    static func installedModels() -> [URL] {
        guard
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
        else { return [] }
        let folders =
            (try? FileManager.default.contentsOfDirectory(
                at: docs.appendingPathComponent("models"), includingPropertiesForKeys: nil)) ?? []
        return folders.filter {
            FileManager.default.fileExists(atPath: $0.appendingPathComponent("config.json").path)
        }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    struct NoModelError: Error {}

    private func _load() async throws -> ModelContainer {
        switch loadState {
        case .loaded(let modelContainer):
            return modelContainer

        case .loading(let task):
            // A load is already running (the view and the first generate both
            // ask for the model at launch). Wait for it; do not start a second.
            return try await task.value

        case .idle:
            // A failed load is not retried: the camera would retry on every frame.
            if let loadError { throw loadError }
            let task = Task { () throws -> ModelContainer in
                // Use the model named by the BRAIN_MODEL setting, or else the
                // first model folder found on the phone.
                let installed = FastVLMModel.installedModels()
                let wanted = BrainLog.setting("BRAIN_MODEL")
                BrainLog.event(
                    "models_found",
                    ["installed": installed.map { $0.lastPathComponent }, "wanted": wanted ?? ""])
                guard
                    let directory = wanted.map({ name in
                        installed.first { $0.lastPathComponent == name }
                    }) ?? installed.first
                else {
                    throw NoModelError()
                }

                // limit the buffer cache
                MLX.GPU.set(cacheLimit: 20 * 1024 * 1024)

                // Load from the folder on the phone; nothing is downloaded.
                let loadStart = Date()
                let modelContainer = try await VLMModelFactory.shared.loadContainer(
                    from: directory, using: #huggingFaceTokenizerLoader())
                BrainLog.event(
                    "model_loaded",
                    [
                        "model": directory.lastPathComponent,
                        "load_ms": Int(Date().timeIntervalSince(loadStart) * 1000),
                        "gpu_cache_limit_mb": 20,
                    ])
                return modelContainer
            }
            loadState = .loading(task)
            do {
                let modelContainer = try await task.value
                self.modelInfo = "Loaded"
                loadState = .loaded(modelContainer)
                return modelContainer
            } catch {
                loadError = error
                BrainLog.event("error", ["where": "model_load", "message": "\(error)"])
                loadState = .idle
                throw error
            }
        }
    }

    public func load() async {
        // Get the text model ready while the vision model loads, so the first
        // command is planned in about 0.3 s instead of 2 s.
        if #available(iOS 26.0, *) { ActionChooser.prewarm() }
        do {
            _ = try await _load()
        } catch {
            self.modelInfo = "Error loading model: \(error.localizedDescription)"
        }
    }

    /// One question about one picture, outside the camera loop (used by RobotEye.swift).
    /// Returns the answer as written and its times.
    public func ask(_ prompt: String, image: CIImage, maxTokens limit: Int = 40) async throws
        -> (output: String, ttftMs: Int, totalMs: Int, promptTokens: Int)
    {
        let container = try await _load()
        let maxPixels = Int(BrainLog.setting("BRAIN_MAX_PIXELS") ?? "") ?? 524_288
        let input = UserInput(
            chat: [.user(prompt, images: [.ciImage(image)])],
            processing: .init(maxPixels: maxPixels),
            additionalContext: ["enable_thinking": false])
        return try await container.perform { context in
            let start = Date()
            let prepared = try await context.processor.prepare(input: input)
            var ttft = 0
            let result = try MLXLMCommon.generate(
                input: prepared, parameters: generateParameters, context: context
            ) { tokens in
                if ttft == 0 { ttft = Int(Date().timeIntervalSince(start) * 1000) }
                return tokens.count >= limit ? .stop : .more
            }
            return (result.output, ttft, Int(Date().timeIntervalSince(start) * 1000), result.promptTokens.count)
        }
    }

    public func generate(_ originalInput: UserInput) async -> Task<Void, Never> {
        // BRAIN_PROMPT replaces the on-screen prompt, for automatic tests.
        var promptText = BrainLog.setting("BRAIN_PROMPT") ?? ""
        if promptText.isEmpty, case .text(let text) = originalInput.prompt { promptText = text }
        // BRAIN_COMMAND: a spoken-style command. The text model turns it into an
        // action and a target once; the vision model is then asked to point at
        // the target in every frame.
        if let command = BrainLog.setting("BRAIN_COMMAND") {
            if plannedStep == nil {
                if #available(iOS 26.0, *) {
                    do {
                        plannedStep = try await ActionChooser.plan(command)
                    } catch {
                        BrainLog.event("error", ["where": "plan", "message": "\(error)"])
                        plannedStep = ("error", "", 0)
                    }
                } else {
                    plannedStep = ("error", "", 0)
                }
                BrainLog.event(
                    "plan",
                    [
                        "command": command, "action": plannedStep!.action,
                        "target": plannedStep!.target, "ms": plannedStep!.ms,
                    ])
            }
            if let step = plannedStep, !step.target.isEmpty {
                promptText =
                    "Point to \(step.target). Answer with JSON only: "
                    + "[{\"point_2d\": [x, y], \"label\": \"name\"}], with x and y from 0 to 1000. "
                    + "If it is not in the image, answer []."
            }
        }
        let step = plannedStep
        // One chat message holding the question and the camera frame. (The new
        // models need the image inside the message, not beside the prompt.)
        // Models with a thinking mode (LFM3-VL) answer directly unless asked.
        // BRAIN_MAX_PIXELS caps the image size given to the model. The model
        // spends about one token per 1024 pixels, and time grows with tokens.
        let maxPixels = Int(BrainLog.setting("BRAIN_MAX_PIXELS") ?? "") ?? 524_288
        let userInput = UserInput(
            chat: [.user(promptText, images: originalInput.images)],
            processing: .init(maxPixels: maxPixels),
            additionalContext: ["enable_thinking": BrainLog.setting("BRAIN_THINKING") != nil])
        if let currentTask, running {
            return currentTask
        }

        running = true
        
        // Cancel any existing task
        currentTask?.cancel()

        // Create new task and store reference
        let task = Task {
            do {
                let modelContainer = try await _load()

                if !waitedForCool {
                    waitedForCool = true
                    if BrainLog.setting("BRAIN_WAIT_NOMINAL") != nil {
                        let waitStart = Date()
                        BrainLog.event("cooling_wait_start", [:])
                        while ProcessInfo.processInfo.thermalState != .nominal {
                            try await Task.sleep(for: .seconds(2))
                        }
                        BrainLog.event(
                            "cooling_wait_end",
                            ["waited_s": Int(Date().timeIntervalSince(waitStart))])
                    }
                }

                // each time you generate you will get something new
                MLXRandom.seed(UInt64(Date.timeIntervalSinceReferenceDate * 1000))
                
                // Check if task was cancelled
                if Task.isCancelled { return }

                let frameIndex = generationCount
                let result = try await modelContainer.perform { context in
                    // Measure the time it takes to prepare the input
                    
                    Task { @MainActor in
                        evaluationState = .processingPrompt
                    }

                    let llmStart = Date()
                    let input = try await context.processor.prepare(input: userInput)
                    
                    var seenFirstToken = false
                    var ttftMs = 0

                    // FastVLM generates the output
                    let result = try MLXLMCommon.generate(
                        input: input, parameters: generateParameters, context: context
                    ) { tokens in
                        // Check if task was cancelled
                        if Task.isCancelled {
                            return .stop
                        }

                        if !seenFirstToken {
                            seenFirstToken = true
                            
                            // produced first token, update the time to first token,
                            // the processing state and start displaying the text
                            let llmDuration = Date().timeIntervalSince(llmStart)
                            ttftMs = Int(llmDuration * 1000)
                            let text = context.tokenizer.decode(tokenIds: tokens)
                            Task { @MainActor in
                                evaluationState = .generatingResponse
                                self.output = text
                                self.promptTime = "\(Int(llmDuration * 1000)) ms"
                            }
                        }

                        // Show the text in the view as it generates
                        if tokens.count % displayEveryNTokens == 0 {
                            let text = context.tokenizer.decode(tokenIds: tokens)
                            Task { @MainActor in
                                self.output = text
                            }
                        }

                        if tokens.count >= maxTokens {
                            return .stop
                        } else {
                            return .more
                        }
                    }
                    
                    let frameFile = BrainLog.saveFrame(
                        try? userInput.images.first?.asCIImage(), index: frameIndex)
                    BrainLog.event(
                        "generate",
                        [
                            "ttft_ms": ttftMs,
                            "total_ms": Int(Date().timeIntervalSince(llmStart) * 1000),
                            "max_pixels": maxPixels,
                            "action": step?.action ?? "",
                            "target": step?.target ?? "",
                            "prompt_tokens": result.promptTokens.count,
                            "gen_tokens": result.tokens.count,
                            "prompt_tok_per_s": (result.promptTokensPerSecond * 10).rounded() / 10,
                            "gen_tok_per_s": (result.tokensPerSecond * 10).rounded() / 10,
                            "cancelled": Task.isCancelled,
                            "frame": frameFile,
                            "prompt": promptText,
                            "output": result.output,
                        ])

                    // Return the duration of the LLM and the result
                    return result
                }
                
                // Check if task was cancelled before updating UI
                if !Task.isCancelled {
                    self.output = result.output
                }

                generationCount += 1
                if let limit = Int(BrainLog.setting("BRAIN_MAX_GENERATIONS") ?? ""),
                    generationCount >= limit
                {
                    BrainLog.event("bench_done", ["generations": generationCount])
                    BrainLog.flush()
                    exit(0)
                }

            } catch {
                if !Task.isCancelled {
                    output = "Failed: \(error.localizedDescription)"
                    if loadError == nil {
                        BrainLog.event("error", ["where": "generate", "message": "\(error)"])
                    }
                }
            }

            if evaluationState == .generatingResponse {
                evaluationState = .idle
            }

            running = false
        }
        
        currentTask = task
        return task
    }
    
    public func cancel() {
        currentTask?.cancel()
        currentTask = nil
        running = false
        output = ""
        promptTime = ""
    }
}
