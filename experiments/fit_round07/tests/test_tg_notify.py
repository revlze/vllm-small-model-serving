import contextlib
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib.error import URLError

from tools import tg_notify


FAKE_TOKEN = "local-" + "telegram-credential"
FAKE_CHAT = "-42424242"
FAKE_HF = "local-" + "hub-credential"
STEP_LINE = (
    '{"event":"step","epoch":1,"step":50,"steps":240,"loss":0.4321,'
    '"grad_norm":0.81,"lr":0.00005,"tok_s":1200,"eta_min":3.5,"utc":"2026-12-05T05:30:00Z"}'
)


class NotifierTests(unittest.TestCase):
    def test_split_preserves_order_and_long_lines(self):
        source = "intro\n" + "Ж" * 8000 + "\nlast\n"
        messages = tg_notify.split_messages(source)
        self.assertGreater(len(messages), 1)
        self.assertTrue(all(0 < len(message) <= 3500 for message in messages))
        self.assertEqual("".join(messages), source)

    def test_split_caps_a_large_burst_and_counts_skipped_lines(self):
        lines = [f"{i:02} " + "x" * 1700 + "\n" for i in range(24)]
        messages = tg_notify.split_messages("".join(lines))
        self.assertEqual(len(messages), 10)
        self.assertEqual("".join(messages[:5]), "".join(lines[:10]))
        self.assertEqual(messages[5], "... 6 lines skipped ...")
        self.assertEqual("".join(messages[6:]), "".join(lines[16:]))

    def test_progress_format_and_fallback(self):
        path = Path("train-granite-350m.log")
        self.assertEqual(
            tg_notify.format_progress(path, STEP_LINE),
            "granite-350m: step 50/240 | loss 0.4321 | 1200 tok/s | ETA 3.5 min",
        )
        self.assertEqual(
            tg_notify.format_progress(path, '{"event":"step","step":2,"steps":3}'),
            "granite-350m: step 2/3",
        )
        for line in ('{"event":"saved"}', "plain output", "null"):
            self.assertEqual(tg_notify.format_progress(path, line), line)

    def test_missing_env_exits_without_requests(self):
        for env in ({}, {"TG_BOT_TOKEN": FAKE_TOKEN}, {"TG_CHAT_ID": FAKE_CHAT}):
            with self.subTest(env_keys=tuple(env)):
                output = io.StringIO()
                with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(output):
                    with mock.patch.object(tg_notify, "build_opener") as opener:
                        self.assertEqual(tg_notify.main([]), 0)
                    opener.assert_not_called()
                self.assertEqual(len(output.getvalue().splitlines()), 1)
                self.assertIn("notifications are off", output.getvalue())

    def test_network_failure_retries_without_logging_url(self):
        telegram = tg_notify.Telegram(FAKE_TOKEN, FAKE_CHAT, "http://127.0.0.1:1")
        error = URLError(telegram.api)
        stderr = io.StringIO()
        with mock.patch.object(telegram.opener, "open", side_effect=error) as send:
            with mock.patch.object(tg_notify.time, "sleep") as sleep, contextlib.redirect_stderr(stderr):
                telegram.send_text("test")
        self.assertEqual(send.call_count, 4)
        self.assertEqual(sleep.call_args_list, [mock.call(1), mock.call(2), mock.call(4)])
        self.assertEqual(stderr.getvalue(), "Telegram sendMessage failed after 4 attempts (network error).\n")

    def test_pgrep_is_anchored_and_escapes_root(self):
        result = mock.Mock(returncode=0)
        with mock.patch.object(tg_notify.subprocess, "run", return_value=result) as run:
            self.assertTrue(tg_notify.fit_is_alive(Path("/tmp/fit.(pod) one")))
            result.returncode = 1
            self.assertFalse(tg_notify.fit_is_alive(Path("/tmp/fit.(pod) one")))
            result.returncode = 3
            self.assertTrue(tg_notify.fit_is_alive(Path("/tmp/fit.(pod) one")))
        self.assertEqual(
            run.call_args.args[0],
            ["pgrep", "-f", r"(^|[[:space:]])/tmp/fit\.\(pod\) one/fit\.py([[:space:]]|$)"],
        )


class FakeTelegramTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.responses = []
        requests, responses = self.requests, self.responses

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                data = self.rfile.read(int(self.headers["Content-Length"]))
                requests.append((
                    self.path.rsplit("/", 1)[-1], self.headers["Content-Type"], data, time.monotonic(),
                ))
                code, payload = responses.pop(0) if responses else (200, {"ok": True})
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())

            def log_message(self, _format, *_args):
                pass

        try:
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        except PermissionError as error:
            self.skipTest(f"loopback bind denied: {error}")
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.env = {
            "TG_API_BASE": f"http://127.0.0.1:{server.server_port}",
            "TG_BOT_TOKEN": FAKE_TOKEN,
            "TG_CHAT_ID": FAKE_CHAT,
            "HF_TOKEN": FAKE_HF,
            "NO_PROXY": "127.0.0.1",
        }
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.results = self.root / "results"
        self.results.mkdir()
        self.log = self.root / "fit.log"

    def append_log(self, text):
        with self.log.open("a", encoding="utf-8") as stream:
            stream.write(text)

    def run_notifier(self, *args, is_alive=lambda _root: False):
        with mock.patch.dict(os.environ, self.env, clear=True):
            return tg_notify.main(["--root", str(self.root), "--interval", "0.01", *args], is_alive=is_alive)

    def messages(self):
        return [json.loads(data)["text"] for method, _, data, _ in self.requests if method == "sendMessage"]

    def document(self):
        (content_type, data), = [
            (content_type, data) for method, content_type, data, _ in self.requests if method == "sendDocument"
        ]
        message = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {content_type}\r\n\r\n".encode() + data,
        )
        chat, document = message.iter_parts()
        self.assertEqual(chat.get_param("name", header="content-disposition"), "chat_id")
        self.assertEqual(chat.get_payload(decode=True), FAKE_CHAT.encode())
        self.assertEqual(document.get_param("name", header="content-disposition"), "document")
        self.assertEqual(document.get_filename(), "SUMMARY.md")
        return document.get_payload(decode=True)

    def test_batches_split_in_order_then_done_uploads_summary(self):
        lines = ["2026-12-05T05:30:00Z " + str(i) * 1200 + "\n" for i in range(7)]
        self.log.write_text("".join(lines), encoding="utf-8")
        summary = "# Итог\r\npassed\r\n".encode()
        (self.results / "SUMMARY.md").write_bytes(summary)
        deadline = time.monotonic() + 2
        done = "2026-12-05T05:31:00Z DONE. Download: results.tar.gz"

        def is_alive(root):
            self.assertEqual(root, self.root.resolve())
            self.assertLess(time.monotonic(), deadline, "timed out waiting for periodic batch")
            if not self.requests:
                return True
            self.append_log(done + "\n")
            return False

        self.assertEqual(self.run_notifier("--from-start", is_alive=is_alive), 0)
        *batches, final = self.messages()
        self.assertEqual("".join(batches), "".join(lines))
        self.assertTrue(all(len(batch) <= 3500 for batch in batches))
        self.assertEqual(final, done)
        self.assertEqual([method for method, *_ in self.requests], ["sendMessage"] * 5 + ["sendDocument"])
        self.assertEqual(self.document(), summary)

    def test_default_starts_at_end_and_catches_done_after_liveness_check(self):
        self.log.write_text("historical line\nDONE. prior run\n", encoding="utf-8")

        def is_alive(_root):
            self.append_log("this run\nDONE. current run\n")
            return False

        self.assertEqual(self.run_notifier(is_alive=is_alive), 0)
        self.assertEqual(self.messages(), ["this run\n", "DONE. current run"])
        self.assertTrue(all(method == "sendMessage" for method, *_ in self.requests))

    def test_start_offset_reads_early_lines_and_ignores_historical_done(self):
        old = "старое\nDONE. prior run\n"
        self.log.write_text(old + "early line\nDONE. current run\n", encoding="utf-8")
        self.assertEqual(self.run_notifier("--offset", str(len(old.encode()))), 0)
        self.assertEqual(self.messages(), ["early line\n", "DONE. current run"])

    def test_progress_uses_newest_log_and_only_sends_changes(self):
        older = self.results / "train-older.log"
        newer = self.results / "train-granite-350m.log"
        older.write_text("obsolete\n", encoding="utf-8")
        newer.write_text(STEP_LINE + "\n", encoding="utf-8")
        os.utime(older, (1, 1))
        raw = "raw " + "x" * 600
        deadline = time.monotonic() + 2
        updated = False

        def is_alive(_root):
            nonlocal updated
            now = time.monotonic()
            self.assertLess(now, deadline, "timed out waiting for training progress")
            if self.requests and not updated and now - self.requests[0][3] > 0.04:
                self.assertEqual(len(self.requests), 1, "unchanged progress was sent again")
                newer.write_text(raw + "\n", encoding="utf-8")
                updated = True
            if updated and len(self.requests) == 2:
                self.append_log("DONE.\n")
                return False
            return True

        self.assertEqual(self.run_notifier("--progress-every", "0.01", is_alive=is_alive), 0)
        self.assertEqual(
            self.messages(),
            ["granite-350m: step 50/240 | loss 0.4321 | 1200 tok/s | ETA 3.5 min", raw[:500], "DONE."],
        )

    def test_watchdog_alert_contains_only_last_40_lines(self):
        lines = [f"line {index}\n" for index in range(47)]
        self.log.write_text("".join(lines), encoding="utf-8")
        self.assertEqual(self.run_notifier(), 1)
        self.assertEqual(self.messages(), [
            "Fit stopped before DONE. Last 40 lines of fit.log:\n" + "".join(lines[-40:]),
        ])

    def test_redacts_all_patterns_from_text_and_document(self):
        hub_token = "hf" + "_" + "H" * 24
        bot_token = "1234567" + ":" + "T" * 34
        bearer = "custom-" + "bearer.value"
        secrets = (hub_token, bot_token, FAKE_TOKEN, FAKE_HF, FAKE_CHAT, bearer)
        content = f"{' '.join(secrets[:-1])}\nAuthorization: Bearer {bearer}"
        redacted = " ".join(["[redacted]"] * 5) + "\nAuthorization: Bearer [redacted]"
        self.log.write_text(content + "\nDONE. " + FAKE_TOKEN + "\n", encoding="utf-8")
        (self.results / "SUMMARY.md").write_text(content, encoding="utf-8")
        self.assertEqual(self.run_notifier("--from-start"), 0)
        self.assertEqual(self.messages(), [redacted + "\n", "DONE. [redacted]"])
        self.assertEqual(self.document(), redacted.encode())
        for method, _, data, _ in self.requests:
            for value in (hub_token, bot_token, FAKE_TOKEN, FAKE_HF, bearer, "hf" + "_"):
                self.assertNotIn(value.encode(), data, method)

    def test_429_waits_for_retry_after_then_succeeds(self):
        delay = 0.03
        self.responses.append((429, {"ok": False, "parameters": {"retry_after": delay}}))
        self.log.write_text("DONE.\n", encoding="utf-8")
        with mock.patch.object(tg_notify.time, "sleep", wraps=time.sleep) as sleep:
            self.assertEqual(self.run_notifier("--from-start"), 0)
        sleep.assert_called_once_with(delay)
        self.assertEqual(self.messages(), ["DONE.", "DONE."])
        self.assertGreaterEqual(self.requests[1][3] - self.requests[0][3], delay)

    def test_non_200_retries_and_exits_without_logging_secrets(self):
        self.responses.extend([(503, {"description": FAKE_TOKEN})] * 4)
        self.log.write_text("DONE.\n", encoding="utf-8")
        stderr = io.StringIO()
        with mock.patch.object(tg_notify.time, "sleep") as sleep, contextlib.redirect_stderr(stderr):
            self.assertEqual(self.run_notifier("--from-start"), 0)
        self.assertEqual(self.messages(), ["DONE."] * 4)
        self.assertEqual(sleep.call_args_list, [mock.call(1), mock.call(2), mock.call(4)])
        self.assertEqual(stderr.getvalue(), "Telegram sendMessage failed after 4 attempts (HTTP 503).\n")


if __name__ == "__main__":
    unittest.main()
