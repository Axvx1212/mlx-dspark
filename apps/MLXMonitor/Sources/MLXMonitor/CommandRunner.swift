import Darwin
import Foundation

/// Runs short-lived CLI subprocesses off the main thread with a hard timeout.
/// stdin is /dev/null unless `stdin` is given (`claude -p` otherwise waits 3 s for input);
/// stderr is discarded and nothing is logged, so no CLI output (or credential) ever reaches a log.
enum CommandRunner {
    struct Output: Sendable {
        let status: Int32
        let stdout: Data
        let timedOut: Bool
        let launchFailed: Bool

        var ok: Bool { !timedOut && !launchFailed && status == 0 }
    }

    static let maxOutputBytes = 2 * 1_048_576

    static func run(
        _ executable: String,
        _ arguments: [String],
        currentDirectory: String? = nil,
        environment: [String: String]? = nil,
        stdin: Data? = nil,
        timeout: TimeInterval
    ) async -> Output {
        await withCheckedContinuation { (cont: CheckedContinuation<Output, Never>) in
            let job = Job(continuation: cont)
            job.start(
                executable: executable,
                arguments: arguments,
                currentDirectory: currentDirectory,
                environment: environment,
                stdin: stdin,
                timeout: min(15, max(1, timeout))
            )
        }
    }

    private final class Job: @unchecked Sendable {
        private let queue = DispatchQueue(label: "mlxmonitor.command-runner")
        private var continuation: CheckedContinuation<Output, Never>?
        private let process = Process()
        private let outPipe = Pipe()
        private var buffer = Data()
        private var sawEOF = false
        private var exited = false
        private var timedOut = false

        init(continuation: CheckedContinuation<Output, Never>) {
            self.continuation = continuation
        }

        func start(
            executable: String,
            arguments: [String],
            currentDirectory: String?,
            environment: [String: String]?,
            stdin: Data?,
            timeout: TimeInterval
        ) {
            process.executableURL = URL(fileURLWithPath: executable)
            process.arguments = arguments
            if let currentDirectory {
                process.currentDirectoryURL = URL(fileURLWithPath: currentDirectory)
            }
            if let environment {
                process.environment = environment
            }
            process.standardOutput = outPipe
            process.standardError = FileHandle.nullDevice
            let inPipe: Pipe?
            if stdin != nil {
                let p = Pipe()
                process.standardInput = p
                inPipe = p
            } else {
                process.standardInput = FileHandle.nullDevice
                inPipe = nil
            }

            // Strong captures on purpose: nothing else retains the job; `resume` breaks the cycles.
            outPipe.fileHandleForReading.readabilityHandler = { handle in
                let chunk = handle.availableData
                self.queue.async {
                    if chunk.isEmpty {
                        self.sawEOF = true
                        handle.readabilityHandler = nil
                        self.finishIfDone()
                    } else if self.buffer.count < CommandRunner.maxOutputBytes {
                        self.buffer.append(chunk.prefix(CommandRunner.maxOutputBytes - self.buffer.count))
                    }
                }
            }
            process.terminationHandler = { _ in
                self.queue.async {
                    self.exited = true
                    self.finishIfDone()
                    // Children may keep the pipe open after the parent exits; don't wait on them for long.
                    self.queue.asyncAfter(deadline: .now() + 1.0) {
                        self.sawEOF = true
                        self.finishIfDone()
                    }
                }
            }

            do {
                try process.run()
            } catch {
                queue.async {
                    self.outPipe.fileHandleForReading.readabilityHandler = nil
                    self.resume(Output(status: -1, stdout: Data(), timedOut: false, launchFailed: true))
                }
                return
            }

            if let stdin, let inPipe {
                let writer = inPipe.fileHandleForWriting
                DispatchQueue.global(qos: .utility).async {
                    try? writer.write(contentsOf: stdin)
                    try? writer.close()
                }
            }

            queue.asyncAfter(deadline: .now() + timeout) {
                guard self.continuation != nil else { return }
                self.timedOut = true
                if self.process.isRunning {
                    self.process.terminate()
                    let pid = self.process.processIdentifier
                    self.queue.asyncAfter(deadline: .now() + 1.0) {
                        // Still our child (not reaped, so the pid cannot have been reused)?
                        if pid > 0, self.process.isRunning { kill(pid, SIGKILL) }
                    }
                }
                self.outPipe.fileHandleForReading.readabilityHandler = nil
                self.resume(Output(status: -1, stdout: Data(), timedOut: true, launchFailed: false))
            }
        }

        private func finishIfDone() {
            guard exited, sawEOF, continuation != nil else { return }
            outPipe.fileHandleForReading.readabilityHandler = nil
            resume(Output(
                status: process.terminationStatus,
                stdout: buffer,
                timedOut: timedOut,
                launchFailed: false
            ))
        }

        private func resume(_ output: Output) {
            guard let c = continuation else { return }
            continuation = nil
            process.terminationHandler = nil
            outPipe.fileHandleForReading.readabilityHandler = nil
            c.resume(returning: output)
        }
    }
}

// MARK: - Login-Shell PATH & Tool Lookup

/// Resolves CLI tools the way the user's login shell would (fish here), since a LaunchAgent's PATH is minimal.
actor ToolLocator {
    static let shared = ToolLocator()

    private var loginPath: String?
    private var pathTask: Task<String, Never>?
    private var resolved: [String: String] = [:]

    /// The user's login-shell PATH (`$SHELL -l -c 'printenv PATH'`), cached for the app's lifetime.
    /// Concurrent first callers share one shell run.
    func path() async -> String {
        if let loginPath { return loginPath }
        if let pathTask { return await pathTask.value }
        let task = Task { await Self.resolveLoginPath() }
        pathTask = task
        let value = await task.value
        loginPath = value
        return value
    }

    private static func resolveLoginPath() async -> String {
        // LaunchAgents get no $SHELL, so ask the user database for the account's login shell (fish here).
        var shell = "/bin/zsh"
        if let pw = getpwuid(getuid()), let sh = pw.pointee.pw_shell {
            let s = String(cString: sh)
            if FileManager.default.isExecutableFile(atPath: s) { shell = s }
        } else if let env = ProcessInfo.processInfo.environment["SHELL"], !env.isEmpty {
            shell = env
        }
        let out = await CommandRunner.run(shell, ["-l", "-c", "printenv PATH"], timeout: 8)
        var path = ""
        if out.ok, let text = String(data: out.stdout, encoding: .utf8) {
            path = text.split(separator: "\n").last.map(String.init)?.trimmingCharacters(in: .whitespaces) ?? ""
        }
        let home = NSHomeDirectory()
        let fallback = ["\(home)/.local/bin", "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]
        var parts = path.split(separator: ":").map(String.init).filter { $0.hasPrefix("/") }
        for f in fallback where !parts.contains(f) {
            parts.append(f)
        }
        return parts.joined(separator: ":")
    }

    /// Absolute path of `name` on the login PATH (plus well-known fallbacks), or nil.
    func locate(_ name: String) async -> String? {
        if let hit = resolved[name], FileManager.default.isExecutableFile(atPath: hit) {
            return hit
        }
        let home = NSHomeDirectory()
        var candidates = (await path()).split(separator: ":").map { "\($0)/\(name)" }
        candidates.append(contentsOf: ["\(home)/.local/bin/\(name)", "\(home)/.claude/local/\(name)"])
        for c in candidates where FileManager.default.isExecutableFile(atPath: c) {
            resolved[name] = c
            return c
        }
        return nil
    }

    /// Environment for running a located tool: the app's environment with the login PATH.
    func environment() async -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        env["PATH"] = await path()
        env["NO_COLOR"] = "1"
        return env
    }

    func forget(_ name: String) {
        resolved[name] = nil
    }
}
