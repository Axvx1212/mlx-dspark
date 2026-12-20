import Foundation
import IOKit
import MLXMonitorCore

/// Decides once per launch whether this Mac has fans, so the Fans row can be hidden on fanless Macs.
/// Order: SMC `FNum` key (fan count) → IORegistry product name → `hw.model` (see `FanDetection`).
enum FanProbe {
    static func detectHasFans() -> Bool {
        FanDetection.hasFans(
            smcFanCount: smcFanCount(),
            productName: productName(),
            modelIdentifier: HardwareSampler.sysctlString("hw.model")
        )
    }

    /// "MacBook Air (13-inch, M4, 2025)" from `IODeviceTree:/product`.
    static func productName() -> String? {
        let entry = IORegistryEntryFromPath(kIOMainPortDefault, "IODeviceTree:/product")
        guard entry != 0 else { return nil }
        defer { IOObjectRelease(entry) }
        guard let prop = IORegistryEntryCreateCFProperty(entry, "product-name" as CFString, kCFAllocatorDefault, 0)?
            .takeRetainedValue() else { return nil }
        if let data = prop as? Data {
            let trimmed = data.prefix { $0 != 0 }
            return String(data: trimmed, encoding: .utf8)
        }
        return prop as? String
    }

    // MARK: - SMC (read-only key read; no root needed)

    private struct SMCVersion {
        var major: UInt8 = 0
        var minor: UInt8 = 0
        var build: UInt8 = 0
        var reserved: UInt8 = 0
        var release: UInt16 = 0
    }

    private struct SMCPLimitData {
        var version: UInt16 = 0
        var length: UInt16 = 0
        var cpuPLimit: UInt32 = 0
        var gpuPLimit: UInt32 = 0
        var memPLimit: UInt32 = 0
    }

    private struct SMCKeyInfoData {
        var dataSize: UInt32 = 0
        var dataType: UInt32 = 0
        var dataAttributes: UInt8 = 0
    }

    /// Mirrors the kernel's `SMCParamStruct` (80 bytes).
    private struct SMCParam {
        var key: UInt32 = 0
        var vers = SMCVersion()
        var pLimitData = SMCPLimitData()
        var keyInfo = SMCKeyInfoData()
        var padding: UInt16 = 0
        var result: UInt8 = 0
        var status: UInt8 = 0
        var data8: UInt8 = 0
        var data32: UInt32 = 0
        var bytes: (
            UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8,
            UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8,
            UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8,
            UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8
        ) = (
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        )
    }

    private static let kSMCHandleYPCEvent: UInt32 = 2
    private static let kSMCReadKey: UInt8 = 5
    private static let kSMCGetKeyInfo: UInt8 = 9
    private static let kSMCSuccess: UInt8 = 0
    private static let kSMCKeyNotFound: UInt8 = 0x84

    /// Fan count from SMC key `FNum`. `0` when the key does not exist (fanless Macs such as the MacBook Air),
    /// `nil` when the SMC cannot be read at all (fall back to product name / model id).
    static func smcFanCount() -> Int? {
        guard MemoryLayout<SMCParam>.stride == 80 else { return nil }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"))
        guard service != 0 else { return nil }
        defer { IOObjectRelease(service) }

        var conn: io_connect_t = 0
        guard IOServiceOpen(service, mach_task_self_, 0, &conn) == KERN_SUCCESS else { return nil }
        defer { IOServiceClose(conn) }

        let key: UInt32 = "FNum".utf8.reduce(0) { ($0 << 8) | UInt32($1) }

        var infoIn = SMCParam()
        infoIn.key = key
        infoIn.data8 = kSMCGetKeyInfo
        guard let info = call(conn, &infoIn) else { return nil }
        if info.result == kSMCKeyNotFound { return 0 }
        guard info.result == kSMCSuccess, info.keyInfo.dataSize >= 1 else { return nil }

        var readIn = SMCParam()
        readIn.key = key
        readIn.keyInfo.dataSize = info.keyInfo.dataSize
        readIn.data8 = kSMCReadKey
        guard let value = call(conn, &readIn), value.result == kSMCSuccess else { return nil }
        return Int(value.bytes.0)
    }

    private static func call(_ conn: io_connect_t, _ input: inout SMCParam) -> SMCParam? {
        var output = SMCParam()
        var outSize = MemoryLayout<SMCParam>.stride
        let kr = IOConnectCallStructMethod(
            conn,
            kSMCHandleYPCEvent,
            &input,
            MemoryLayout<SMCParam>.stride,
            &output,
            &outSize
        )
        return kr == KERN_SUCCESS ? output : nil
    }
}
