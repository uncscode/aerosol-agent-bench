"""The model and its transport are always mocked. No external services required."""

import json
from unittest.mock import Mock

import pytest

from isolation import driver


def test_drive_uses_only_workspace_and_limits_tool_result():
    workspace = Mock(spec=["remaining", "shell"])
    workspace.remaining.side_effect = [20, 19, 12, 11]
    workspace.shell.return_value = 7, "x" * driver.MAX_OUTPUT + "more"
    command = "cat case.json"
    reply = json.dumps({"command": command})

    def complete(messages, timeout):
        if len(messages) == 2:
            assert timeout == 20
            assert messages[0]["role"] == "system"
            for name in ("case.json", "solution.py", "report.json"):
                assert "/work/" + name in messages[0]["content"]
            assert messages[1] == {"role": "user", "content": "public task"}
            return reply
        assert timeout == 12
        assert messages[2] == {"role": "assistant", "content": reply}
        assert json.loads(messages[3]["content"]) == {
            "exit_code": 7,
            "output": "x" * driver.MAX_OUTPUT,
            "truncated": True,
        }
        return '{"submit":true}'

    assert driver.drive(workspace, "public task", complete) == 2
    workspace.shell.assert_called_once_with(command)


@pytest.mark.parametrize(
    "reply",
    [
        "bad json",
        "[]",
        '{"submit":1}',
        '{"command":"echo 1","command":"echo 2"}',
        '{"submit":true,"command":"echo 1"}',
        '{"command":"  "}',
        '{"command":"\\u0000"}',
        '{"command":"\\udfff"}',
        '{"read":"/home"}',
        json.dumps({"command": "á" * (driver.MAX_COMMAND // 2 + 1)}),
        " " * driver.MAX_REPLY + '{"submit":true}',
    ],
)
def test_invalid_action_never_executes(reply):
    workspace = Mock()
    with pytest.raises(RuntimeError):
        driver.drive(workspace, "task", Mock(return_value=reply))
    workspace.shell.assert_not_called()


def test_budgets_fail_closed():
    workspace = Mock()
    workspace.shell.return_value = 0, ""
    complete = Mock(return_value='{"command":"pwd"}')
    with pytest.raises(RuntimeError, match="turn budget"):
        driver.drive(workspace, "task", complete, max_turns=2)
    assert complete.call_count == workspace.shell.call_count == 2
    with pytest.raises(ValueError):
        driver.drive(workspace, "task", complete, max_turns=0)
    workspace.remaining.side_effect = [0.5, TimeoutError]
    with pytest.raises(TimeoutError):
        driver.drive(workspace, "task", Mock(return_value='{"submit":true}'))


@pytest.fixture
def connections(monkeypatch):
    http = Mock()
    https = Mock()
    for connection in http, https:
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(
            {"model": "fixed", "choices": [{"message": {"content": "text"}}]}
        ).encode()
    monkeypatch.setattr(driver.http.client, "HTTPConnection", http)
    monkeypatch.setattr(driver.http.client, "HTTPSConnection", https)
    return http, https


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://example.org/v1",
        "http://localhost.example.org/path",
        "http://127.0.0.1@example.org/path",
        "http://[::]/path",
        "https://user:pw@example.org/v1",
        "https://example.org:0/v1",
        "https://example.org:invalid/v1",
        "https://example.org/path#fragment",
        "file:///etc/hosts",
        "https:///path",
    ],
)
def test_invalid_endpoint(endpoint):
    with pytest.raises(ValueError):
        driver.Chat(endpoint, "fixed")


@pytest.mark.parametrize("host", ["127.0.0.1", "[::1]", "localhost"])
def test_local_chat_no_credentials(connections, host):
    http, https = connections
    chat = driver.Chat(f"http://{host}:8080/v1/chat/completions", "fixed")
    assert chat([], 9) == "text"
    http.assert_called_once_with(
        "::1" if host == "[::1]" else "127.0.0.1", 8080, timeout=9
    )
    assert "Authorization" not in http.return_value.request.call_args.args[3]
    https.assert_not_called()


def test_direct_request(monkeypatch, connections):
    monkeypatch.setenv("HTTPS_PROXY", "https://proxy.invalid")
    http, https = connections
    chat = driver.Chat(
        "https://api.invalid/v1/chat/completions?ver=1", "fixed", "dummy"
    )
    assert chat([], 2.5) == "text"
    http.assert_not_called()
    context = https.call_args.kwargs["context"]
    assert context.check_hostname and context.keylog_filename is None
    https.assert_called_once_with("api.invalid", 443, timeout=2.5, context=context)
    method, path, body, headers = https.return_value.request.call_args.args
    assert (method, path) == ("POST", "/v1/chat/completions?ver=1")
    assert json.loads(body) == {"messages": [], "model": "fixed"}
    assert headers["Authorization"] == "Bearer dummy"
    https.return_value.close.assert_called_once()


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (302, b"dummy"),
        (401, b"dummy"),
        (200, b'{"model":"other","choices":[{"message":{"content":"dummy"}}]}'),
        (
            200,
            b'{"model":"other","model":"fixed","choices":[{"message":{"content":"dummy"}}]}',
        ),
        (200, b"dummy"),
        (200, b"x" * (driver.MAX_RESPONSE + 1)),
    ],
    ids=["redirect", "auth", "wrong-model", "duplicate", "invalid", "oversized"],
)
def test_no_redirect_retry_or_fallback(connections, status, body):
    http, https = connections
    response = https.return_value.getresponse.return_value
    response.status = status
    response.read.return_value = body
    with pytest.raises(RuntimeError) as error:
        driver.Chat("https://api.invalid/chat", "fixed", "dummy")([], 5)
    assert "dummy" not in str(error.value)
    http.assert_not_called()
    https.assert_called_once()
    https.return_value.request.assert_called_once()
    https.return_value.close.assert_called_once()
    if status == 200:
        response.read.assert_called_once_with(driver.MAX_RESPONSE + 1)
    else:
        response.read.assert_not_called()


def test_transport_exception_is_redacted(connections):
    _, https = connections
    https.return_value.request.side_effect = OSError("dummy")
    with pytest.raises(RuntimeError) as error:
        driver.Chat("https://api.invalid/chat", "fixed", "dummy")([], 5)
    assert "dummy" not in str(error.value)
    assert error.value.__suppress_context__
    https.return_value.close.assert_called_once()
