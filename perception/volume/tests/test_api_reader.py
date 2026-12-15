"""Unit tests for the OpenAI-compatible Chat Completions API volume reader."""

import base64
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from perception.volume import METHODS, read_volume
from perception.volume import api_reader
from perception.volume.__main__ import main
from perception.volume.evaluate import evaluate
from perception.volume.gpt_reader import _PROMPT as GPT_PROMPT


_FAKE_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIFfake-jpeg-bytes"
_FAKE_PNG = b"\x89PNG\r\n\x1a\nfake-png-bytes"
_FAKE_WEBP = b"RIFF\x12\x00\x00\x00WEBPfake-webp-bytes"


def _mock_response(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class ApiReaderTests(unittest.TestCase):
    def test_api_in_methods(self):
        self.assertIn("api", METHODS)

    def test_chat_completions_request_format_and_bytes_preserved(self):
        for photo, mime in (
            (_FAKE_JPEG, "image/jpeg"),
            (_FAKE_PNG, "image/png"),
            (_FAKE_WEBP, "image/webp"),
        ):
            with self.subTest(mime=mime):
                client = Mock()
                client.chat.completions.create.return_value = _mock_response(
                    '{"status":"ok","volume_ml":23.5}'
                )
                reading = read_volume(photo, "api", client=client, model="test-vlm")
                self.assertEqual((reading.method, reading.status, reading.volume_ml), ("api", "ok", 23.5))

                kwargs = client.chat.completions.create.call_args.kwargs
                self.assertEqual(kwargs["model"], "test-vlm")
                self.assertEqual(kwargs["reasoning_effort"], "medium")
                self.assertFalse(kwargs["stream"])
                self.assertEqual(len(kwargs["messages"]), 1)
                self.assertEqual(kwargs["messages"][0]["role"], "user")
                text_part, image_part = kwargs["messages"][0]["content"]
                self.assertEqual(text_part["type"], "text")
                self.assertIn(GPT_PROMPT, text_part["text"])
                self.assertTrue(text_part["text"].isascii())
                self.assertEqual(image_part["type"], "image_url")
                header, encoded = image_part["image_url"]["url"].split(",", 1)
                self.assertEqual(header, f"data:{mime};base64")
                self.assertEqual(base64.b64decode(encoded), photo)

    def test_response_parsing_variants(self):
        cases = [
            ('{"status": "ok", "volume_ml": 12}', ("ok", 12.0, None)),
            ('```json\n{"status": "ok", "volume_ml": 23.5}\n```', ("ok", 23.5, None)),
            ('<think>Between 20 and 30, looks like 24.0</think>\n{"status": "ok", "volume_ml": 24.0}', ("ok", 24.0, None)),
            ('The meniscus is below 5 mL: {"status": "below_range", "volume_ml": null}', ("below_range", None, None)),
            ('{"status": "above_range", "volume_ml": null}', ("above_range", None, None)),
            ('{"status": "unreadable", "volume_ml": null}', ("unreadable", None, None)),
            ([{"type": "text", "text": '{"status": "ok", "volume_ml": 50}'}], ("ok", 50.0, None)),
            # Invalid responses
            ('{"status": "ok", "volume_ml": 4.5}', ("api_error", None, "invalid_response")),
            ('{"status": "ok", "volume_ml": 50.5}', ("api_error", None, "invalid_response")),
            ('{"status": "ok", "volume_ml": true}', ("api_error", None, "invalid_response")),
            ('{"status": "unreadable", "volume_ml": 10}', ("api_error", None, "invalid_response")),
            ('{"status": "ok", "volume_ml": 10, "extra": 1}', ("api_error", None, "invalid_response")),
            ('not json at all', ("api_error", None, "invalid_response")),
            (None, ("api_error", None, "invalid_response")),
        ]
        for payload, expected in cases:
            with self.subTest(payload=payload):
                client = Mock()
                client.chat.completions.create.return_value = _mock_response(payload)
                reading = read_volume(_FAKE_JPEG, "api", client=client, model="test-vlm")
                self.assertEqual((reading.status, reading.volume_ml, reading.reason), expected)

    def test_empty_choices_and_transport_errors(self):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(choices=[])
        reading = read_volume(_FAKE_JPEG, "api", client=client, model="test-vlm")
        self.assertEqual((reading.status, reading.reason), ("api_error", "invalid_response"))

        client.chat.completions.create.side_effect = TimeoutError()
        reading = read_volume(_FAKE_JPEG, "api", client=client, model="test-vlm")
        self.assertEqual((reading.status, reading.reason), ("api_error", "timeout"))

        client.chat.completions.create.side_effect = ConnectionError()
        reading = read_volume(_FAKE_JPEG, "api", client=client, model="test-vlm")
        self.assertEqual((reading.status, reading.reason), ("api_error", "connection_error"))

    def test_blank_defaults_require_configuration(self):
        self.assertEqual(api_reader.API_BASE_URL, "")
        self.assertEqual(api_reader.API_MODEL, "")
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                api_reader.resolve_api_config()
            with self.assertRaises(ValueError):
                read_volume(_FAKE_JPEG, "api", client=Mock())

    def test_env_var_resolution(self):
        env = {
            "VOLUME_API_KEY": "sk-test",
            "VOLUME_API_BASE_URL": "https://example.invalid/v1",
            "VOLUME_API_MODEL": "cheap-vlm-1",
        }
        with patch.dict(os.environ, env, clear=True):
            url, model = api_reader.resolve_api_config()
            self.assertEqual(url, "https://example.invalid/v1")
            self.assertEqual(model, "cheap-vlm-1")

    def test_debug_image_rejected_for_api(self):
        with self.assertRaises(ValueError):
            read_volume(_FAKE_JPEG, "api", client=Mock(), model="m", debug_image="out.png")

    def test_evaluate_and_cli_with_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            img = folder / "sample.jpg"
            img.write_bytes(_FAKE_JPEG)
            manifest = folder / "samples.csv"
            manifest.write_text("image,reference_ml,color,pose\nsample.jpg,23.5,blue,fixed\n")

            client = Mock()
            client.chat.completions.create.return_value = _mock_response(
                '{"status": "ok", "volume_ml": 23.5}'
            )
            report = evaluate(manifest, ["api"], api_client=client, model="cheap-vlm")
            self.assertEqual(len(report["records"]), 1)
            self.assertEqual(report["records"][0]["method"], "api")
            self.assertEqual(report["records"][0]["volume_ml"], 23.5)
            self.assertEqual(report["summary"]["api"]["overall"]["mean_abs_error_ml"], 0.0)

            with patch.object(api_reader, "create_api_client", return_value=client) as factory:
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = main([
                        "read", str(img), "--method", "api",
                        "--base-url", "https://example.invalid/v1",
                        "--model", "cheap-vlm",
                    ])
                self.assertEqual(code, 0)
                factory.assert_called_once_with(
                    base_url="https://example.invalid/v1",
                    api_key_env="VOLUME_API_KEY",
                )
                record = json.loads(buf.getvalue())
                self.assertEqual(record["method"], "api")
                self.assertEqual(record["status"], "ok")
                self.assertEqual(record["volume_ml"], 23.5)


if __name__ == "__main__":
    unittest.main()
