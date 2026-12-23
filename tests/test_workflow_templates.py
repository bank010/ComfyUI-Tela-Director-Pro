"""Check the front-end workflow fields that the prompt-only tests cannot see."""

import json
from pathlib import Path
import unittest


TEMPLATES = Path(__file__).resolve().parents[1] / "example_workflows"


class TestWorkflowTemplates(unittest.TestCase):
    def test_frontend_node_metadata(self):
        # Required by the ComfyUI frontend's v0.4 workflow schema, even on
        # loaders and notes. A permissive editor can hide missing fields.
        files = sorted(TEMPLATES.glob("*.json"))
        self.assertTrue(files)
        for path in files:
            workflow = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(workflow["version"], 0.4, path.name)
            self.assertTrue(workflow["nodes"], path.name)
            for node in workflow["nodes"]:
                with self.subTest(template=path.name, node=node["id"]):
                    self.assertIsInstance(node["type"], str)
                    for field in ("flags", "properties"):
                        self.assertIsInstance(node[field], dict)
                    for field in ("order", "mode"):
                        self.assertIs(type(node[field]), int)
                    for field in ("pos", "size"):
                        self.assertEqual(len(node[field]), 2)

    def test_create_video_uses_installed_bit_depth_default(self):
        # CreateVideo.bit_depth changed from INT (8/10) to COMBO ("auto", ...).
        # Only the fps widget is portable. The actual fps comes from the wire.
        for path in sorted(TEMPLATES.glob("*.json")):
            workflow = json.loads(path.read_text(encoding="utf-8"))
            for node in workflow["nodes"]:
                if node["type"] != "CreateVideo":
                    continue
                with self.subTest(template=path.name, node=node["id"]):
                    fps, = node["widgets_values"]
                    self.assertIsInstance(fps, (int, float))
                    self.assertGreater(fps, 0)
                    if "widgets_values_named" in node:
                        self.assertEqual(node["widgets_values_named"], {"fps": fps})
                    port = next(p for p in node["inputs"] if p["name"] == "fps")
                    self.assertEqual(port["widget"]["name"], "fps")
                    self.assertIsNotNone(port["link"])
