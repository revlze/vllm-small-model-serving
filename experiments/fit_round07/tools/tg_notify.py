#!/usr/bin/env python3
"""Send fit pipeline log updates to Telegram."""

import argparse
from collections import deque
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4


MESSAGE_LIMIT = 3500
TOKEN_PATTERN = r"hf_[A-Za-z0-9]{20,}|\d{6,}:[A-Za-z0-9_-]{30,}"
BEARER_PATTERN = re.compile(r"(\bAuthorization\s*:\s*Bearer[ \t]+)[^\s\"']+", re.IGNORECASE)


def split_messages(text):
    offsets = [0]
    while offsets[-1] < len(text):
        start = offsets[-1]
        end = min(start + MESSAGE_LIMIT, len(text))
        if end < len(text) and text[end - 1] != "\n":
            end = text.rfind("\n", start, end) + 1 or end
        offsets.append(end)
    if len(offsets) - 1 <= 10:
        return [text[start:end] for start, end in zip(offsets, offsets[1:])]

    omitted = text[offsets[5]:offsets[-5]]
    skipped = omitted.count("\n") + int(not omitted.endswith("\n"))
    first = [text[offsets[index]:offsets[index + 1]] for index in range(5)]
    last = [text[offsets[index]:offsets[index + 1]] for index in range(-5, -1)]
    return first + [f"... {skipped} lines skipped ..."] + last


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def retry_after(error):
    try:
        return json.load(error).get("parameters", {}).get("retry_after")
    except (OSError, HTTPException, AttributeError, ValueError):
        return None


def retry_delay(value, default):
    try:
        delay = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return delay if math.isfinite(delay) and delay >= 0 else default


class Telegram:
    def __init__(self, token, chat_id, base_url, hf_token=None):
        self.api = f"{base_url.rstrip('/')}/bot{token}"
        self.chat_id = chat_id
        self.opener = build_opener(NoRedirect())
        secrets = sorted({value for value in (token, chat_id, hf_token) if value}, key=len, reverse=True)
        self.secrets = re.compile("|".join([TOKEN_PATTERN, *(re.escape(value) for value in secrets)]))

    def redact(self, text):
        text = BEARER_PATTERN.sub(r"\1[redacted]", text)
        return self.secrets.sub("[redacted]", text)

    def post(self, method, data, content_type):
        for attempt in range(4):
            delay = 2 ** attempt
            status = "network error"
            try:
                request = Request(f"{self.api}/{method}", data=data, headers={"Content-Type": content_type})
                with self.opener.open(request, timeout=10) as response:
                    if response.status == 200:
                        return
                    status = f"HTTP {response.status}"
            except HTTPError as error:
                with error:
                    status = f"HTTP {error.code}"
                    if error.code == 429 and attempt < 3:
                        delay = retry_delay(
                            retry_after(error), retry_delay(error.headers.get("Retry-After"), delay),
                        )
            except (OSError, HTTPException, ValueError):
                pass
            if attempt < 3:
                time.sleep(delay)
        print(f"Telegram {method} failed after 4 attempts ({status}).", file=sys.stderr)

    def send_text(self, text, *, truncate=None):
        for message in split_messages(self.redact(text)[:truncate]):
            data = json.dumps({"chat_id": self.chat_id, "text": message}).encode("utf-8")
            self.post("sendMessage", data, "application/json")

    def send_summary(self, path):
        try:
            text = path.read_bytes().decode("utf-8", errors="replace")
            summary = self.redact(text).encode("utf-8")
        except FileNotFoundError:
            return
        except OSError:
            print("Telegram could not read SUMMARY.md.", file=sys.stderr)
            return
        boundary = uuid4().hex
        data = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="chat_id"\r\n\r\n'
            f'{self.chat_id}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="document"; filename="SUMMARY.md"\r\n'
            'Content-Type: text/markdown; charset=utf-8\r\n\r\n'
        ).encode("utf-8") + summary + f"\r\n--{boundary}--\r\n".encode("ascii")
        self.post("sendDocument", data, f"multipart/form-data; boundary={boundary}")


def read_log(path, offset, *, finished=False):
    try:
        with path.open("rb") as stream:
            if os.fstat(stream.fileno()).st_size < offset:
                offset = 0
            stream.seek(offset)
            data = stream.read()
    except FileNotFoundError:
        return 0, []
    if not finished:
        data = data[:data.rfind(b"\n") + 1]
    return offset + len(data), data.decode("utf-8", errors="replace").splitlines(keepends=True)


def tail_lines(path, count):
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            return "".join(deque(stream, maxlen=count))
    except FileNotFoundError:
        return ""


def latest_progress(results):
    newest = None
    for path in results.glob("train-*.log"):
        try:
            candidate = (path.stat().st_mtime_ns, path)
        except FileNotFoundError:
            continue
        if newest is None or candidate > newest:
            newest = candidate
    if newest is None:
        return None
    path = newest[1]
    line = tail_lines(path, 1).rstrip("\r\n")
    return (path, line) if line else None


def format_progress(path, line):
    try:
        values = json.loads(line)
    except ValueError:
        return line
    if not isinstance(values, dict) or values.get("event") != "step":
        return line
    if not {"step", "steps"} <= values.keys():
        return line
    student = path.stem.removeprefix("train-")
    fields = [f"{student}: step {values['step']}/{values['steps']}"]
    for key, label, unit in (("loss", "loss", ""), ("tok_s", "", " tok/s"), ("eta_min", "ETA", " min")):
        if key in values:
            fields.append(f"{label} {values[key]}{unit}".lstrip())
    return " | ".join(fields)


def fit_is_alive(root):
    script = re.sub(r"[][\\.^$*+?{}()|]", r"\\\g<0>", str(root / "fit.py"))
    try:
        result = subprocess.run(
            ["pgrep", "-f", f"(^|[[:space:]]){script}([[:space:]]|$)"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
    except OSError:
        return True
    # pgrep exits 1 for no match. A process-list error does not establish that fit stopped.
    return result.returncode != 1


def watch(root, telegram, interval, progress_every, offset=None, *, is_alive=fit_is_alive):
    log_path = root / "fit.log"
    results = root / "results"
    if offset is None:
        try:
            offset = log_path.stat().st_size
        except FileNotFoundError:
            offset = 0
    pending = []
    last_progress = None
    next_batch = time.monotonic() + interval
    next_progress = time.monotonic() + progress_every
    while True:
        offset, lines = read_log(log_path, offset)
        alive = is_alive(root)
        if not alive:
            # The process can write DONE and exit between the first read and pgrep.
            offset, final_lines = read_log(log_path, offset, finished=True)
            lines.extend(final_lines)
        for line in lines:
            if "DONE." in line:
                telegram.send_text("".join(pending))
                telegram.send_text(line.rstrip("\r\n"))
                telegram.send_summary(results / "SUMMARY.md")
                return 0
            pending.append(line)
        if not alive:
            telegram.send_text("".join(pending))
            telegram.send_text("Fit stopped before DONE. Last 40 lines of fit.log:\n" + tail_lines(log_path, 40))
            return 1

        now = time.monotonic()
        if now >= next_batch:
            telegram.send_text("".join(pending))
            pending.clear()
            next_batch = now + interval
        if now >= next_progress:
            progress = latest_progress(results)
            if progress is not None and progress != last_progress:
                telegram.send_text(format_progress(*progress), truncate=500)
                last_progress = progress
            next_progress = now + progress_every
        time.sleep(max(0, min(1, next_batch - time.monotonic(), next_progress - time.monotonic())))


def positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("expected positive seconds")
    return seconds


def main(argv=None, *, is_alive=fit_is_alive):
    token = os.environ.get("TG_BOT_TOKEN")
    chat_id = os.environ.get("TG_CHAT_ID")
    if not token or not chat_id:
        print("Telegram notifications are off (set TG_BOT_TOKEN and TG_CHAT_ID).")
        return 0

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--interval", type=positive_seconds, default=60)
    parser.add_argument("--progress-every", type=positive_seconds, default=900)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--from-start", action="store_true")
    start.add_argument("--offset", type=int, help="fit.log byte offset from before START.sh launched fit.py")
    args = parser.parse_args(argv)
    if args.offset is not None and args.offset < 0:
        parser.error("--offset must be nonnegative")
    telegram = Telegram(
        token, chat_id, os.environ.get("TG_API_BASE", "https://api.telegram.org"), os.environ.get("HF_TOKEN"),
    )
    return watch(
        args.root.resolve(), telegram, args.interval, args.progress_every,
        0 if args.from_start else args.offset, is_alive=is_alive,
    )


if __name__ == "__main__":
    sys.exit(main())
