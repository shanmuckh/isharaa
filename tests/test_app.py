"""Tests for the web server: who can connect and which files it hands out."""

import http.client
import os
import socket
import sys
import threading
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import app  # noqa: E402


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        quiet = mock.patch.object(app.IshaaraHandler, "log_message")
        quiet.start()
        cls.addClassCleanup(quiet.stop)
        cls.httpd = app.make_server(0)    # 0 = any free port
        cls.addClassCleanup(cls.httpd.server_close)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.httpd.shutdown)

    def assert_status(self, expected, paths):
        for path in paths:
            for method in ("GET", "HEAD"):
                with self.subTest(path=path, method=method):
                    conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_port, timeout=10)
                    try:
                        conn.request(method, path)    # sent exactly as written, ".." included
                        response = conn.getresponse()
                        response.read()
                        self.assertEqual(response.status, expected)
                    finally:
                        conn.close()

    def test_only_this_computer_can_connect(self):
        self.assertEqual(self.httpd.server_address[0], "127.0.0.1")

    def test_page_and_web_files_are_served(self):
        self.assert_status(200, ["/", "/?say=hello", "/index.html", "/static/text2sign/app.js",
                                 "/static/text2sign/sheet.html?signs=HELLO", "/static/vendor/three.module.min.js"])

    def test_rest_of_the_project_is_private(self):
        self.assert_status(404, ["/app.py", "/README.md", "/pyproject.toml", "/src/", "/src/config.json",
                                 "/tests/", "/.git/config", "/pretrained/", "/data/", "/data/train/images/"])

    def test_private_files_cannot_be_reached_through_static(self):
        self.assert_status(404, ["/static/../app.py", "/static/%2e%2e/app.py", "/static/..%2fapp.py",
                                 "/static/text2sign/../../app.py", "/data/wlasl_eval/../../app.py", "//app.py"])

    def test_uses_the_next_port_when_one_is_taken(self):
        with socket.create_server(("127.0.0.1", 0)) as other:
            taken = other.getsockname()[1]
            with app.make_server(taken) as httpd:
                self.assertGreater(httpd.server_port, taken)


if __name__ == "__main__":
    unittest.main()
