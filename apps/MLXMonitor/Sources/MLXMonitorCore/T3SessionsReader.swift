import Foundation
import SQLite3

/// Reads T3 Code's in-flight runs and subagent-waiting threads from `statev2.sqlite`, strictly read-only.
public enum T3SessionsReader {
    /// Rows of `T3SessionsQuery.sql` plus `T3SessionsQuery.subagentSQL`, read in one transaction so both see the
    /// same snapshot. Opened with `SQLITE_OPEN_READONLY` and `mode=ro` (never created or written) and a short
    /// busy timeout. Nil on any failure (missing file, SQLITE_BUSY, schema change), so the caller keeps its last
    /// good list; only a missing subagents table or column (older T3) reads as "no subagents".
    public static func read(path: String, busyTimeoutMs: Int32 = 300) -> [T3SessionRow]? {
        guard FileManager.default.fileExists(atPath: path) else { return nil }
        var comps = URLComponents()
        comps.scheme = "file"
        comps.path = path
        comps.queryItems = [URLQueryItem(name: "mode", value: "ro")]
        guard let uri = comps.string else { return nil }

        var db: OpaquePointer?
        let flags = SQLITE_OPEN_READONLY | SQLITE_OPEN_URI | SQLITE_OPEN_NOMUTEX
        guard sqlite3_open_v2(uri, &db, flags, nil) == SQLITE_OK, let db else {
            sqlite3_close(db)
            return nil
        }
        defer { sqlite3_close(db) }
        sqlite3_busy_timeout(db, busyTimeoutMs)

        guard sqlite3_exec(db, "BEGIN", nil, nil, nil) == SQLITE_OK else { return nil }
        defer { sqlite3_exec(db, "COMMIT", nil, nil, nil) }

        guard case .rows(let runs) = query(db, T3SessionsQuery.sql) else { return nil }
        switch query(db, T3SessionsQuery.subagentSQL) {
        case .rows(let subagents): return runs + subagents
        case .unsupported: return runs
        case .failed: return nil
        }
    }

    enum QueryResult {
        case rows([T3SessionRow])
        /// The schema lacks a table or column the query needs.
        case unsupported
        /// Busy, locked, I/O or any other error.
        case failed
    }

    static func query(_ db: OpaquePointer, _ sql: String) -> QueryResult {
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK, let stmt else {
            let message = String(cString: sqlite3_errmsg(db))
            sqlite3_finalize(stmt)
            return message.hasPrefix("no such table") || message.hasPrefix("no such column") ? .unsupported : .failed
        }
        defer { sqlite3_finalize(stmt) }

        var rows: [T3SessionRow] = []
        while true {
            let rc = sqlite3_step(stmt)
            if rc == SQLITE_ROW {
                var cols: [String: String] = [:]
                for i in 0..<sqlite3_column_count(stmt) {
                    guard let namePtr = sqlite3_column_name(stmt, i) else { continue }
                    if let text = sqlite3_column_text(stmt, i) {
                        cols[String(cString: namePtr)] = String(cString: text)
                    }
                }
                rows.append(T3SessionRow(columns: cols))
            } else if rc == SQLITE_DONE {
                return .rows(rows)
            } else {
                return .failed
            }
        }
    }
}

/// When the selected remote host's stats probe is due. Polls run on a fixed cadence from each poll's start
/// (a probe takes ~1–2 s, so timing from its end would stretch a 5 s gap to ~7 s); one at a time, so a slow
/// probe just delays the next. After a failure the wait (at least `retryAfterFailure`) counts from when the
/// failed probe finished, so a probe that hit its 15 s timeout is not retried at once.
public enum RemotePollSchedule {
    public static let retryAfterFailure: TimeInterval = 10
    /// The scheduler ticks every 0.25 s; this slack keeps a 2 s cadence from slipping a tick.
    static let slack: TimeInterval = 0.05

    public static func isDue(
        inFlight: Bool,
        lastAttemptAt: Date?,
        lastFinishedAt: Date?,
        failed: Bool,
        interval: TimeInterval,
        now: Date
    ) -> Bool {
        guard !inFlight else { return false }
        guard let lastAttemptAt else { return true }
        if failed {
            let since = lastFinishedAt ?? lastAttemptAt
            return now.timeIntervalSince(since) >= max(retryAfterFailure, interval) - slack
        }
        return now.timeIntervalSince(lastAttemptAt) >= interval - slack
    }
}
