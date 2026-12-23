import XCTest
@testable import Investa

/// Custom URLProtocol to intercept and mock network requests for APIClient testing.
final class MockURLProtocol: URLProtocol {
    typealias RequestHandler = (URLRequest) throws -> (HTTPURLResponse, Data)

    static var requestHandler: RequestHandler?
    static var requestCount = 0

    override class func canInit(with request: URLRequest) -> Bool {
        return true
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest {
        return request
    }

    override func startLoading() {
        Self.requestCount += 1
        guard let handler = Self.requestHandler else {
            client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
            return
        }

        do {
            let (response, data) = try handler(request)
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {}
}

final class APIClientRetryTests: XCTestCase {
    private var testSession: URLSession!
    private var client: APIClient!

    override func setUp() {
        super.setUp()
        MockURLProtocol.requestCount = 0
        MockURLProtocol.requestHandler = nil

        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [MockURLProtocol.self]
        testSession = URLSession(configuration: config)
        client = APIClient(session: testSession)
    }

    override func tearDown() {
        MockURLProtocol.requestHandler = nil
        testSession = nil
        client = nil
        super.tearDown()
    }

    func testSuccessfulGetRequestWithoutRetry() async throws {
        MockURLProtocol.requestHandler = { request in
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: 200,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json"]
            )!
            let data = """
            { "status": "ok", "message": "Success" }
            """.data(using: .utf8)!
            return (response, data)
        }

        let result: StatusResponse = try await client.get("/test")
        XCTAssertEqual(result.status, "ok")
        XCTAssertEqual(MockURLProtocol.requestCount, 1)
    }

    func testRetryOnTransient503SucceedsOnSecondAttempt() async throws {
        var attempts = 0
        MockURLProtocol.requestHandler = { request in
            attempts += 1
            if attempts == 1 {
                let response = HTTPURLResponse(
                    url: request.url!,
                    statusCode: 503,
                    httpVersion: nil,
                    headerFields: ["Content-Type": "application/json"]
                )!
                let data = """
                { "detail": "Service Temporarily Unavailable" }
                """.data(using: .utf8)!
                return (response, data)
            } else {
                let response = HTTPURLResponse(
                    url: request.url!,
                    statusCode: 200,
                    httpVersion: nil,
                    headerFields: ["Content-Type": "application/json"]
                )!
                let data = """
                { "status": "ok" }
                """.data(using: .utf8)!
                return (response, data)
            }
        }

        let result: StatusResponse = try await client.get("/test_retry")
        XCTAssertEqual(result.status, "ok")
        XCTAssertEqual(attempts, 2)
    }

    func testFailFastOnNonRetryable400Error() async throws {
        MockURLProtocol.requestHandler = { request in
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: 400,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json"]
            )!
            let data = """
            { "detail": "Invalid input format" }
            """.data(using: .utf8)!
            return (response, data)
        }

        do {
            let _: StatusResponse = try await client.get("/bad_request")
            XCTFail("Expected 400 error to throw")
        } catch let APIError.http(status, detail) {
            XCTAssertEqual(status, 400)
            XCTAssertEqual(detail, "Invalid input format")
            XCTAssertEqual(MockURLProtocol.requestCount, 1, "Should not retry 400 client error")
        }
    }

    func test401UnauthorizedPostsAuthExpiredNotification() async throws {
        let expectation = expectation(description: "authExpired notification received")
        let cancellable = NotificationCenter.default.publisher(for: .authExpired)
            .sink { _ in
                expectation.fulfill()
            }

        MockURLProtocol.requestHandler = { request in
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: 401,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json"]
            )!
            let data = """
            { "detail": "Token expired" }
            """.data(using: .utf8)!
            return (response, data)
        }

        do {
            let _: StatusResponse = try await client.get("/protected")
            XCTFail("Expected unauthorized error to throw")
        } catch APIError.unauthorized {
            // expected
        }

        await fulfillment(of: [expectation], timeout: 2.0)
        XCTAssertEqual(MockURLProtocol.requestCount, 1)
        _ = cancellable
    }

    func testRetryOnTransientTimeoutError() async throws {
        var attempts = 0
        MockURLProtocol.requestHandler = { request in
            attempts += 1
            if attempts == 1 {
                throw URLError(.timedOut)
            } else {
                let response = HTTPURLResponse(
                    url: request.url!,
                    statusCode: 200,
                    httpVersion: nil,
                    headerFields: ["Content-Type": "application/json"]
                )!
                let data = """
                { "status": "recovered" }
                """.data(using: .utf8)!
                return (response, data)
            }
        }

        let result: StatusResponse = try await client.get("/timeout_test")
        XCTAssertEqual(result.status, "recovered")
        XCTAssertEqual(attempts, 2)
    }

    func testExhaustRetriesOnPersistent503Error() async throws {
        MockURLProtocol.requestHandler = { request in
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: 503,
                httpVersion: nil,
                headerFields: ["Content-Type": "application/json"]
            )!
            let data = """
            { "detail": "Backend unavailable" }
            """.data(using: .utf8)!
            return (response, data)
        }

        do {
            let _: StatusResponse = try await client.get("/persistent_failure")
            XCTFail("Expected persistent 503 error to throw")
        } catch let APIError.http(status, detail) {
            XCTAssertEqual(status, 503)
            XCTAssertEqual(detail, "Backend unavailable")
            XCTAssertEqual(MockURLProtocol.requestCount, 3, "Expected 3 attempts (1 initial + 2 retries)")
        }
    }

    // MARK: - Session restore (`AuthViewModel.restoreSession`)

    /// What `/auth/me` throws for a given answer, through the real client.
    private func authMeError(status: Int, body: String) async -> Error? {
        MockURLProtocol.requestHandler = { request in
            let response = HTTPURLResponse(
                url: request.url!, statusCode: status, httpVersion: nil,
                headerFields: ["Content-Type": "application/json"]
            )!
            return (response, body.data(using: .utf8)!)
        }
        do {
            let _: User = try await client.get("/auth/me")
            return nil
        } catch {
            return error
        }
    }

    /// A launch that cannot reach the server must not cost the saved login:
    /// only the server's own verdict on the token deletes it.
    func testOnlyTheServersVerdictInvalidatesTheSavedSession() async throws {
        // Unreachable backend: the token says nothing wrong.
        MockURLProtocol.requestHandler = { _ in throw URLError(.cannotConnectToHost) }
        do {
            let _: User = try await client.get("/auth/me")
            XCTFail("Expected a transport error")
        } catch {
            guard case APIError.transport = error else { return XCTFail("Expected .transport, got \(error)") }
            XCTAssertFalse(AuthViewModel.invalidatesSession(error))
        }

        // Backend restarting.
        let unavailableAnswer = await authMeError(status: 503, body: #"{"detail": "Backend unavailable"}"#)
        let unavailable = try XCTUnwrap(unavailableAnswer)
        XCTAssertFalse(AuthViewModel.invalidatesSession(unavailable))

        // The server rejects the token outright.
        let rejectedAnswer = await authMeError(status: 401, body: #"{"detail": "Could not validate credentials"}"#)
        let rejected = try XCTUnwrap(rejectedAnswer)
        XCTAssertTrue(AuthViewModel.invalidatesSession(rejected))

        // `/auth/me` answers `200 null` for a token it does not accept.
        let nobodyAnswer = await authMeError(status: 200, body: "null")
        let nobody = try XCTUnwrap(nobodyAnswer)
        XCTAssertTrue(AuthViewModel.invalidatesSession(nobody))

        // Not an API error at all (a cancelled launch task).
        XCTAssertFalse(AuthViewModel.invalidatesSession(CancellationError()))
    }

    /// A 401 ends the session only when it is about the token held now. A
    /// request sent before a new login carries the old one.
    func testA401ForAReplacedTokenDoesNotEndTheNewSession() {
        XCTAssertTrue(AuthViewModel.expiresCurrentSession(rejectedAuthorization: "Bearer new", currentToken: "new"))
        XCTAssertFalse(AuthViewModel.expiresCurrentSession(rejectedAuthorization: "Bearer old", currentToken: "new"))
        // No credential named (an unauthenticated request): as before.
        XCTAssertTrue(AuthViewModel.expiresCurrentSession(rejectedAuthorization: nil, currentToken: "new"))
        XCTAssertTrue(AuthViewModel.expiresCurrentSession(rejectedAuthorization: "Bearer old", currentToken: nil))
    }
}
