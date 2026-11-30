import Foundation
import OpenClawChatUI
import XCTest
@testable import OpenClaw

final class SettingsAccountCacheTests: XCTestCase {
    func testRestoresOnlyTheSamePairingAndProfileUntilClearCache() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let saved = OpenClawCachedSettingsProfile(
            id: "avery", name: "Avery", detail: nil, avatarRevision: 1, avatar: Data([1]))
        let db = try OpenClawClientDatabases(directoryURL: directory)
        try await db.store(gatewayID: "home").storeSettingsProfile(saved, binding: "pair-a")
        let reopened = try OpenClawClientDatabases(directoryURL: directory)
        let home = reopened.store(gatewayID: "home")
        XCTAssertEqual(try home.settingsProfile(binding: "pair-a", profileID: "avery"), saved)
        XCTAssertEqual(try home.settingsProfile(binding: "pair-a", profileID: nil), saved)
        XCTAssertNil(try home.settingsProfile(binding: "pair-b", profileID: "avery"))
        XCTAssertNil(try home.settingsProfile(binding: "pair-a", profileID: "quinn"))
        XCTAssertNil(try reopened.store(gatewayID: "work").settingsProfile(binding: "pair-a", profileID: nil))
        let usage = try await reopened.gatewayCacheUsage()
        XCTAssertTrue(usage.hasCachedData)
        _ = try await reopened.clearGatewayCache()
        XCTAssertNil(try home.settingsProfile(binding: "pair-a", profileID: nil))
    }
}
