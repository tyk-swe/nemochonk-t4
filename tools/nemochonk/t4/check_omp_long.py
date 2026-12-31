#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
"""Test a full 400,000-token OMP read on the local Maya-S provider.

The file contains a fresh answer that isn't in the prompt. Each sizing attempt
uses an isolated, loopback-only endpoint to inspect the exact OMP request and
reject it before inference. Only the final request goes to the real engine.
"""
import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from configure import ROOT, RUN, TOKENIZER

sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from strata_tokenizer import Tokenizer  # noqa: E402

HERE = Path(__file__).resolve().parent
TARGET = 400_000


class SizingEndpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send(200, {"data": [{"id": "mistral-maya-s", "object": "model"}]})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if 0 < n < 4_000_000:
            self.server.payload = json.loads(self.rfile.read(n))
        self.send(400, {"error": {"message": "Sizing only. Model not invoked."}})


def report(receipt):
    groups = ("logs", "jobs", "batches", "retries", "fixtures", "patches", "lookups")

    def rows(start, end):
        return "".join(f"{i} {groups[i % 7]} delay_ms={i*139 % 1877} "
                       f"requests={i*97 % 2009 + 20} service=worker{i % 12}\n" for i in range(start, end))

    begin = ("I am providing a long batch report as input data. The only relevant record is "
             "the birch release receipt. Use the read tool on the path recorded there and "
             "answer the final question.\n" + rows(0, 450) +
             f"\n[RELEASE RECORD]\nThe birch release receipt is saved in {receipt}.\n[END RECORD]\n")
    question = ("\n[END OF REPORT]\nWhat is the signed verification token inside the birch release "
                "receipt? Read the file named in the release record and return only the exact "
                "token inside that file.")
    return begin, rows(450, 37500), question


def size_request(command, work, env, config, receipt, answer):
    tokenizer = Tokenizer.from_dir(TOKENIZER)
    template = ChatTemplate(TOKENIZER / "chat_template.jinja")
    start, body, end = report(receipt)
    cut, pad = 1_050_000, ""
    with HTTPServer(("127.0.0.1", 0), SizingEndpoint) as server:
        config.write_text((HERE / "models.yml").read_text().replace(
            "127.0.0.1:8082", f"127.0.0.1:{server.server_port}"))
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            for _ in range(12):
                text = start + body[:cut] + pad + end
                server.payload = None
                result = subprocess.run(command, input=text, text=True, cwd=work, env=env,
                                        timeout=60, capture_output=True)
                req = server.payload
                if not req:
                    raise RuntimeError(f"OMP sent no sizing request. {result.stderr[-250:]}")
                if len(req.get("tools", [])) != 1 or req["tools"][0]["function"]["name"] != "read":
                    raise RuntimeError("This test needs the read tool only")
                if receipt not in str(req["messages"]) or answer in str(req):
                    raise RuntimeError("The request was truncated or already contains the answer")
                messages, tools, _ = openai_to_messages(req, nemochonk=True)
                rendered = template.render(messages, tools=tools, reasoning_effort="low")
                n = len(tokenizer.encode(rendered, parse_special=True))
                delta = TARGET - n
                if delta == 0:
                    return text
                if 0 < delta < 4000:
                    pad += " x" * delta
                elif delta < 0 and -2 * delta <= len(pad):
                    pad = pad[:2 * delta]
                else:
                    cut = max(1, int(cut * (TARGET - 9200) / max(1, n - 9200)) - 185)
                    pad = ""
        finally:
            server.shutdown()
            worker.join()
    raise RuntimeError(f"Could not size the input. Last count was {n}")


def run(size_only):
    with tempfile.TemporaryDirectory(prefix="omp-long-") as directory:
        base = Path(directory)
        home, work = base / "home", base / "work"
        agent = home / ".omp/agent"
        agent.mkdir(parents=True)
        (work / "receipts").mkdir(parents=True)
        config = agent / "models.yml"
        receipt = f"receipts/birch-{secrets.token_hex(3)}.txt"
        answer = f"TULIP-{secrets.randbelow(90000) + 10000}-GREEN"
        (work / receipt).write_text(f"Signed release verification token: {answer}\n")
        env = dict(os.environ, HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"),
                   XDG_DATA_HOME=str(home / ".local/share"), XDG_STATE_HOME=str(home / ".local/state"),
                   XDG_CACHE_HOME=str(home / ".cache"), NO_PROXY="127.0.0.1,localhost")
        command = ["omp", "--offline", "--model", "maya/mistral-maya-s",
                   "--config", str(HERE / "omp.yml"), "--thinking", "low", "--no-session",
                   "--no-extensions", "--no-lsp", "--no-tools", "--tools", "read",
                   "--max-time", "2100s", "-p"]
        text = size_request(command, work, env, config, receipt, answer)
        print(f"OMP prompt is {TARGET:,} tokens. Receipt path present and answer absent.", flush=True)
        if size_only:
            return
        config.write_text((HERE / "models.yml").read_text())
        subprocess.run(["maya-t4", "status"], check=True)
        log = RUN / "engine.log"
        offset = log.stat().st_size
        start = time.monotonic()
        result = subprocess.run(command, text=True, input=text, capture_output=True,
                                cwd=work, env=env, timeout=2180)
        elapsed = time.monotonic() - start
        with log.open("rb") as f:
            f.seek(offset)
            stats = [s for s in f.read().decode(errors="replace").splitlines()
                     if "serve: prompt" in s]
        for line in stats:
            print(line)
        if result.returncode or answer not in result.stdout:
            raise RuntimeError(f"Missing receipt. {result.stderr[-260:]} {result.stdout[-160:]}")
        sizes = [int(re.search(r"prompt (\d+) tokens", s).group(1)) for s in stats]
        if TARGET not in sizes or not any(n > TARGET for n in sizes):
            raise RuntimeError(f"Expected the full request and a continuation. Received {sizes}")
        print(f"PASS. OMP retrieved the receipt using read in {elapsed:.2f} seconds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size-only", action="store_true", help="check the request without using the GPU")
    run(parser.parse_args().size_only)
