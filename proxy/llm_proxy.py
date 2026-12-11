#!/usr/bin/env python3
"""Transparent HTTP proxy: expose a local LLM on a second port.

Why you might need this:

  Some desktop clients (Alma, certain IDE plugins) hardcode parameters that a
  local llama.cpp / SlenderEngine server does not understand -- for example
  `reasoningSummary` on the OpenAI Responses API. The server rejects or the
  stream ends empty, and the client reports "LLM returned empty response".

  Pointing the client at this proxy gives you a clean endpoint *and* a full
  request log so you can see exactly what the client is sending.

It is a pure pass-through: no rewriting, no fallback. If the upstream is down,
the proxy returns 502 -- it never fakes success.

Usage:
    python llm_proxy.py                          # 8091 -> 8090
    python llm_proxy.py --port 9000 --upstream http://127.0.0.1:8090
    python llm_proxy.py --no-log                 # disable request logging

Then set your client's base URL to http://127.0.0.1:8091/v1
"""
import argparse
import http.server
import sys
import urllib.error
import urllib.request

HOP_BY_HOP = {"host", "connection", "accept-encoding", "transfer-encoding",
              "content-length"}


def make_handler(upstream, logpath):
    logf = open(logpath, "a", encoding="utf-8") if logpath else None

    def log(msg):
        if logf:
            logf.write(msg + "\n")
            logf.flush()

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass  # silence default access log

        def _proxy(self, method):
            length = int(self.headers.get("Content-Length", 0) or 0)
            body = self.rfile.read(length) if length else b""

            log(f"\n=== {method} {self.path}  ua={self.headers.get('user-agent', '?')}")
            if body and method == "POST":
                preview = body.decode("utf-8", "replace")
                log("BODY: " + (preview[:3000] + ("..." if len(preview) > 3000 else "")))

            req = urllib.request.Request(
                upstream + self.path,
                data=body if body else None,
                method=method,
            )
            for k, v in self.headers.items():
                if k.lower() not in HOP_BY_HOP:
                    req.add_header(k, v)

            try:
                with urllib.request.urlopen(req, timeout=1800) as resp:
                    self.send_response(resp.status)
                    self.send_header("Content-Type",
                                     resp.headers.get("Content-Type", "application/json"))
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()

            except urllib.error.HTTPError as e:
                msg = e.read()
                log(f"UPSTREAM HTTP {e.code}: {msg[:300]!r}")
                self.send_response(e.code)
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)

            except Exception as e:
                log(f"UPSTREAM DEAD: {e}")
                msg = b'{"error":{"message":"upstream unreachable"}}'
                self.send_response(502)
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)

        def do_GET(self):
            self._proxy("GET")

        def do_POST(self):
            self._proxy("POST")

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Transparent proxy for a local LLM")
    ap.add_argument("--port", type=int, default=8091, help="listen port (default 8091)")
    ap.add_argument("--bind", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    ap.add_argument("--upstream", default="http://127.0.0.1:8090",
                    help="upstream base URL (default http://127.0.0.1:8090)")
    ap.add_argument("--log", default="proxy.log", help="request log path")
    ap.add_argument("--no-log", action="store_true", help="disable request logging")
    args = ap.parse_args()

    upstream = args.upstream.rstrip("/")
    logpath = None if args.no_log else args.log

    print(f"proxy: http://{args.bind}:{args.port}  ->  {upstream}")
    if logpath:
        print(f"log  : {logpath}")
    print("point your client at "
          f"http://{args.bind}:{args.port}/v1")
    print("Ctrl+C to stop\n")

    handler = make_handler(upstream, logpath)
    server = http.server.ThreadingHTTPServer((args.bind, args.port), handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
        server.shutdown()


if __name__ == "__main__":
    main()
