import unittest
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image
from preview_api import LIMIT, app


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        buf = BytesIO()
        Image.new("RGB", (71, 43), "red").save(buf, "PNG")
        self.img = buf.getvalue()

    def send(self, data, kind="image/png"):
        return self.client.post(
            "/preview", content=data, headers={"Content-Type": kind}
        )

    def test_bounds(self):
        self.assertEqual(self.send(b"bad").status_code, 422)
        self.assertEqual(self.send(self.img, "image/jpeg").status_code, 415)
        self.assertEqual(self.send(b"x" * (LIMIT + 1)).status_code, 413)

    def test_odd_size_and_determinism(self):
        raw = self.send(self.img)
        self.assertEqual(raw.status_code, 200)
        self.assertEqual(Image.open(BytesIO(raw.content)).size, (71, 43))
        self.assertEqual(self.send(self.img).content, raw.content)
