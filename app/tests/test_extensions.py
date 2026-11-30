"""What another app may register with this server, and that a bare server is
untouched by the machinery: the route registries the handler dispatches from,
a static folder under its own prefix, the page modules the catalog names, the
filter a re-render passes the reconstruction through, and the export folder.
"""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from plecta_app import server
from plecta_app.settings import CATALOG, Settings


class Registries(unittest.TestCase):
    """Every test leaves the registries as it found them, so the order the
    tests run in cannot leak one extension into another's bare server."""

    def setUp(self):
        self._saved = (dict(server.GET_ROUTES), dict(server.POST_ROUTES),
                       dict(server.STATIC_MOUNTS), list(server.WEB_EXTENSIONS),
                       list(server.RENDER_FILTERS), server.EXPORT_DIR)

    def tearDown(self):
        get, post, static, web, filters, export_dir = self._saved
        server.GET_ROUTES.clear(); server.GET_ROUTES.update(get)
        server.POST_ROUTES.clear(); server.POST_ROUTES.update(post)
        server.STATIC_MOUNTS.clear(); server.STATIC_MOUNTS.update(static)
        server.WEB_EXTENSIONS[:] = web
        server.RENDER_FILTERS[:] = filters
        server.EXPORT_DIR = export_dir


class TestBareServer(Registries):
    def test_the_catalog_names_no_page_modules_until_one_is_registered(self):
        answer = server._catalog({})
        self.assertEqual(set(answer), {"version", "catalog", "defaults"})
        self.assertIs(answer["catalog"], CATALOG)
        self.assertEqual(answer["defaults"], Settings().to_dict())

    def test_the_registries_start_empty(self):
        self.assertEqual(server.STATIC_MOUNTS, {})
        self.assertEqual(server.WEB_EXTENSIONS, [])
        self.assertEqual(server.RENDER_FILTERS, [])
        self.assertEqual(server.EXPORT_DIR, server.ROOT / "exports")


class TestExtend(Registries):
    def test_extend_registers_everything_in_one_call(self):
        get = {"/api/hello": lambda query: {"hello": query.get("name", [""])[0]}}
        post = {"/api/echo": lambda payload: payload}
        folder = Path(tempfile.mkdtemp())
        server.extend(get=get, post=post, static={"/ext/x/": folder},
                      web=["/ext/x/x.js", "/ext/x/x.js"],
                      render_filter=lambda result, payload: result,
                      export_dir=folder / "out")
        self.assertIs(server.GET_ROUTES["/api/hello"], get["/api/hello"])
        self.assertIs(server.POST_ROUTES["/api/echo"], post["/api/echo"])
        self.assertEqual(server.STATIC_MOUNTS, {"/ext/x": folder})
        self.assertEqual(server.WEB_EXTENSIONS, ["/ext/x/x.js"])
        self.assertEqual(len(server.RENDER_FILTERS), 1)
        self.assertEqual(server.EXPORT_DIR, folder / "out")
        self.assertEqual(server._catalog({})["web_extensions"], ["/ext/x/x.js"])

    def test_the_apps_own_routes_are_untouched_by_an_extension(self):
        before = dict(server.GET_ROUTES), dict(server.POST_ROUTES)
        server.extend(get={"/api/more": lambda q: {}}, post={"/api/more": lambda p: {}})
        for name, table in (("get", server.GET_ROUTES), ("post", server.POST_ROUTES)):
            for path, handler in before[0 if name == "get" else 1].items():
                self.assertIs(table[path], handler, f"{name} {path} was replaced")


class TestRenderFilter(Registries):
    def test_a_filter_sees_the_result_and_the_request_before_the_render(self):
        from plecta_app import render_sem

        seen = []
        result = {"instances": [{"id": 1, "z": 3.0}], "scene": {"width": 8, "height": 8}}

        class FakeScene:
            image_path = None

        def render_filter(given, payload):
            seen.append((given, payload))
            changed = dict(given)
            changed["instances"] = [dict(r, z=9.0) for r in given["instances"]]
            return changed

        rendered = []

        def fake_render(given, params, reference=None):
            rendered.append(given)
            return np.zeros((8, 8), dtype=np.float32)

        saved = (server.result_and_scene, render_sem.render)
        server.result_and_scene = lambda payload: (result, FakeScene())
        render_sem.render = fake_render
        try:
            server.RENDER_FILTERS.append(render_filter)
            payload = {"settings": {}, "render": {}, "extra": 1}
            png, metrics = server._render_png(payload)
        finally:
            server.result_and_scene, render_sem.render = saved
        self.assertEqual(seen, [(result, payload)])
        self.assertEqual(rendered[0]["instances"][0]["z"], 9.0)
        self.assertEqual(result["instances"][0]["z"], 3.0, "the filter copied")
        self.assertTrue(png.startswith(b"\x89PNG"))
        self.assertEqual(metrics, {})


class TestOverHttp(Registries):
    """Through the real handler: the dispatch tables, a mounted folder and the
    guard that keeps a request inside it."""

    @classmethod
    def setUpClass(cls):
        cls.folder = Path(tempfile.mkdtemp())
        (cls.folder / "x.js").write_bytes(b"export const x = 1;\n")
        (cls.folder / "x.css").write_bytes(b"body {}\n")
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def fetch(self, path, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.base + path, data=data, method="POST" if data else "GET")
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, response.headers.get("Content-Type"), response.read()
        except urllib.error.HTTPError as error:
            return error.code, error.headers.get("Content-Type"), error.read()

    def test_added_routes_and_a_mounted_folder_are_served(self):
        server.extend(get={"/api/hello": lambda query: {"hello": query.get("name", [""])[0]}},
                      post={"/api/image": lambda payload: server.Raw(
                          b"\x89PNG fake", "image/png", {"X-Extra": json.dumps(payload)})},
                      static={"ext/x": self.folder}, web=["/ext/x/x.js"])
        status, ctype, body = self.fetch("/api/hello?name=dem")
        self.assertEqual((status, json.loads(body)), (200, {"hello": "dem"}))
        status, ctype, body = self.fetch("/api/image", {"n": 2})
        self.assertEqual((status, ctype, body), (200, "image/png", b"\x89PNG fake"))
        status, ctype, body = self.fetch("/ext/x/x.js")
        self.assertEqual((status, ctype), (200, "text/javascript; charset=utf-8"))
        self.assertEqual(body, b"export const x = 1;\n")
        status, ctype, _ = self.fetch("/ext/x/x.css")
        self.assertEqual((status, ctype), (200, "text/css; charset=utf-8"))
        status, _, body = self.fetch("/api/catalog")
        self.assertEqual(json.loads(body)["web_extensions"], ["/ext/x/x.js"])

    def test_a_mount_does_not_reach_outside_its_folder(self):
        server.extend(static={"ext/x": self.folder})
        self.assertEqual(self.fetch("/ext/x/missing.js")[0], 404)
        self.assertEqual(self.fetch("/ext/x/../x.js")[0], 404)
        self.assertEqual(self.fetch("/ext/xy/x.js")[0], 404, "a longer prefix is not this mount")

    def test_the_apps_own_pages_still_come_from_its_web_folder(self):
        server.extend(static={"ext/x": self.folder})
        status, ctype, body = self.fetch("/")
        self.assertEqual((status, ctype), (200, "text/html; charset=utf-8"))
        self.assertEqual(body, (server.WEB_ROOT / "index.html").read_bytes())
        status, _, body = self.fetch("/extensions.js")
        self.assertEqual(status, 200)
        self.assertEqual(body, (server.WEB_ROOT / "extensions.js").read_bytes())


if __name__ == "__main__":
    unittest.main()
