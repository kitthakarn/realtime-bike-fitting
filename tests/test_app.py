import json
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

import pytest

import app
from bikefit.store import Store


@pytest.fixture
def server(tmp_path):
    app.Handler.runner = app.Runner("yolo26n-pose.pt")
    app.Handler.store = Store(tmp_path / "t.db")
    app.Handler.tokens = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def call(port, method, path, body=None, headers=None):
    connection = HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Content-Type": "application/json", **(headers or {})}
    connection.request(method, path, None if body is None else json.dumps(body), headers)
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, data, response.getheader("Set-Cookie")


def test_history_needs_login(server):
    assert call(server, "GET", "/api/sessions")[0] == 401
    assert call(server, "POST", "/api/save", {})[0] == 401


def test_register_then_history_is_empty(server):
    status, _, cookie = call(server, "POST", "/api/register", {"username": "rider01", "password": "long-enough-1"})
    assert status == 200 and "HttpOnly" in cookie
    status, data, _ = call(server, "GET", "/api/sessions", headers={"Cookie": cookie.split(";")[0]})
    assert status == 200 and json.loads(data) == []


def test_other_sites_are_refused(server):
    assert call(server, "GET", "/api/state", headers={"Host": "evil.example"})[0] == 403
    assert call(server, "POST", "/api/stop", {}, {"Content-Type": "text/plain"})[0] == 403


def test_bad_start_and_save_without_data(server):
    assert call(server, "POST", "/api/start", {"source": "C:/secret", "side": "left", "mode": "comfort"})[0] == 400
    _, _, cookie = call(server, "POST", "/api/register", {"username": "rider01", "password": "long-enough-1"})
    assert call(server, "POST", "/api/save", {}, {"Cookie": cookie.split(";")[0]})[0] == 400


def test_page_is_served(server):
    status, data, _ = call(server, "GET", "/")
    assert status == 200 and "Pedal Fit".encode() in data
