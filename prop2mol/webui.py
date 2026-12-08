"""A local web UI for the design pipeline.

Standard library only. The project has one dependency (numpy) and a
dependency-free ASCII plotter precisely so it stays easy to run, and adding a
web framework plus a charting library to draw some lines would have undone
that. ``http.server`` is not a production server, which is the right fit: this
binds to the loopback interface and is meant for one person looking at their
own results.

Two deliberate constraints:

**Loopback only.** The default host is 127.0.0.1 and ``--host`` is offered but
documented as a foot-gun. There is no authentication here, and the payload
includes the full library, so exposing it on a LAN would be publishing
somebody's unpublished dataset by accident.

**No external assets.** No CDN, no web fonts, no telemetry. The page is served
entirely from ``prop2mol/static`` and draws its own SVG, so it works offline
and makes no request anywhere. A tool whose whole argument is provenance should
not be shipping the user's spec to a third party to render a chart.
"""

from __future__ import annotations

import json
import mimetypes
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .library import Library
from .serialize import PROVENANCE_TIERS, run_design
from .spec import SpecParseError

__all__ = ["serve", "build_handler", "EXAMPLES"]

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Cap the request body. The only POST takes a short spec string, so anything
# large is a mistake or a probe.
MAX_BODY_BYTES = 64 * 1024

# Starting points that each demonstrate a different pipeline behaviour, so the
# UI is not an empty box on first load.
EXAMPLES = [
    {
        "label": "Green laser blocker",
        "request": (
            "absorb 520-545 nm to OD 4, transmit above 600 nm at 80%, "
            "2 mm thick"
        ),
        "why": "The ordinary case: several real dyes meet this one.",
    },
    {
        "label": "Impossible: overlapping windows",
        "request": "absorb 500-520 nm to OD 3, transmit 510-530 nm at 90%",
        "why": "Refused before any search. The windows contradict each other.",
    },
    {
        "label": "Impossible: edge too steep",
        "request": "absorb 540-560 nm to OD 4, transmit above 565 nm at 90%",
        "why": (
            "No molecular band falls off that fast. Bands have a minimum "
            "width of about 400 cm-1 in solution."
        ),
    },
    {
        "label": "Needs a blend",
        "request": "absorb 350-750 nm to OD 5, transmit above 820 nm at 95%",
        "why": (
            "Too wide for one band, so the blend search and the design "
            "generator both run."
        ),
    },
    {
        "label": "Near-IR notch",
        "request": "absorb 780-800 nm to OD 2, transmit 400-700 nm at 85%",
        "why": (
            "Where the library thins out -- watch the measured-coverage "
            "figure drop."
        ),
    },
]


def _json_bytes(payload: object) -> bytes:
    return json.dumps(payload, allow_nan=False).encode("utf-8")


def build_handler(
    library: Library | None = None,
) -> type[BaseHTTPRequestHandler]:
    """Build the request handler, closing over a pre-loaded library.

    The library is loaded once at startup rather than per request: attaching 38
    measured curves takes long enough that doing it per keystroke would make
    the UI feel broken.
    """
    shared_library = library if library is not None else Library.load()

    class Handler(BaseHTTPRequestHandler):
        server_version = "Prop2Mol"
        sys_version = ""
        protocol_version = "HTTP/1.1"

        # -- plumbing ---------------------------------------------------
        def _send(
            self,
            status: HTTPStatus,
            body: bytes,
            content_type: str = "application/json; charset=utf-8",
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            # This page needs nothing from anywhere else, so say so.
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; "
                "style-src 'self'; script-src 'self'; connect-src 'self'",
            )
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _error(self, status: HTTPStatus, message: str) -> None:
            self._send(status, _json_bytes({"error": message}))

        def log_message(self, fmt: str, *args) -> None:
            # One quiet line per request; the default writes a banner per hit.
            if self.path.startswith("/api/"):
                print(f"  {self.command} {self.path}")

        # -- routing ----------------------------------------------------
        def do_GET(self) -> None:  # noqa: N802
            route = urlparse(self.path)
            path = route.path
            if path in ("/", "/index.html"):
                return self._serve_static("index.html")
            if path.startswith("/static/"):
                return self._serve_static(path[len("/static/") :])
            if path == "/api/examples":
                return self._send(
                    HTTPStatus.OK,
                    _json_bytes(
                        {"examples": EXAMPLES, "tiers": PROVENANCE_TIERS}
                    ),
                )
            if path == "/api/library":
                return self._serve_library(parse_qs(route.query))
            return self._error(HTTPStatus.NOT_FOUND, "no such path")

        def do_HEAD(self) -> None:  # noqa: N802
            self.do_GET()

        def do_POST(self) -> None:  # noqa: N802
            if urlparse(self.path).path != "/api/design":
                return self._error(HTTPStatus.NOT_FOUND, "no such path")
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._error(
                    HTTPStatus.BAD_REQUEST, "bad Content-Length"
                )
            if length > MAX_BODY_BYTES:
                # Drain the body before answering, up to a bounded amount.
                # Closing the socket while the client is still writing makes
                # the peer see a connection reset instead of the 413 -- the
                # client never finds out *why* it was refused. The cap keeps
                # this from becoming a way to make the server read forever.
                remaining = min(length, 16 * MAX_BODY_BYTES)
                while remaining > 0:
                    chunk = self.rfile.read(min(remaining, 64 * 1024))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                return self._error(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request too large"
                )
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return self._error(
                    HTTPStatus.BAD_REQUEST, f"malformed JSON: {exc}"
                )
            if not isinstance(body, dict):
                return self._error(
                    HTTPStatus.BAD_REQUEST, "expected a JSON object"
                )
            return self._serve_design(body)

        # -- handlers ---------------------------------------------------
        def _serve_static(self, relative: str) -> None:
            # Resolve and confirm the result is still inside STATIC_DIR, so a
            # crafted path cannot read the rest of the disk.
            target = (STATIC_DIR / relative).resolve()
            try:
                target.relative_to(STATIC_DIR.resolve())
            except ValueError:
                return self._error(HTTPStatus.FORBIDDEN, "outside static root")
            if not target.is_file():
                return self._error(HTTPStatus.NOT_FOUND, "no such file")
            kind, _ = mimetypes.guess_type(target.name)
            self._send(
                HTTPStatus.OK,
                target.read_bytes(),
                kind or "application/octet-stream",
            )

        def _serve_library(self, query: dict) -> None:
            rows = []
            for chromo in shared_library:
                tier = PROVENANCE_TIERS.get(
                    chromo.data_rank, PROVENANCE_TIERS[5]
                )
                rows.append(
                    {
                        "name": chromo.name,
                        "mol_class": chromo.mol_class,
                        "solvent": chromo.solvent,
                        "lambda_max_nm": round(
                            float(chromo.lambda_max_nm or 0.0), 2
                        ),
                        "epsilon_max": round(
                            float(chromo.epsilon_max or 0.0), 1
                        ),
                        "data_rank": chromo.data_rank,
                        "provenance_label": tier["label"],
                        "tone": tier["tone"],
                        "citation": chromo.citation,
                        "has_curve": bool(chromo.has_measured_curve),
                        "measured_span": (
                            [
                                round(chromo.measured.lo_nm, 1),
                                round(chromo.measured.hi_nm, 1),
                            ]
                            if chromo.measured is not None
                            else None
                        ),
                    }
                )
            rows.sort(key=lambda r: (r["data_rank"], r["name"]))
            gaps = [
                [round(lo, 1), round(hi, 1)]
                for lo, hi in shared_library.coverage_gaps()
            ]
            self._send(
                HTTPStatus.OK,
                _json_bytes(
                    {
                        "count": len(rows),
                        "molecules": rows,
                        "with_curves": sum(1 for r in rows if r["has_curve"]),
                        "coverage_gaps": gaps,
                    }
                ),
            )

        def _serve_design(self, body: dict) -> None:
            request = (body.get("request") or "").strip()
            if not request:
                return self._error(
                    HTTPStatus.BAD_REQUEST, "no spec given"
                )
            if len(request) > 2000:
                return self._error(
                    HTTPStatus.BAD_REQUEST, "spec is implausibly long"
                )

            def number(key: str, default=None):
                value = body.get(key, default)
                if value in (None, ""):
                    return default
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return default

            def integer(key: str, default: int, cap: int) -> int:
                value = body.get(key, default)
                try:
                    out = int(value)
                except (TypeError, ValueError):
                    return default
                return max(1, min(cap, out))

            try:
                payload = run_design(
                    request,
                    path_cm=number("path_cm"),
                    top_k=integer("top_k", 5, 25),
                    top_k_mixtures=integer("top_k_mixtures", 3, 10),
                    sourced_only=bool(body.get("sourced_only")),
                    force=bool(body.get("force")),
                    generate=bool(body.get("generate")),
                    library=shared_library,
                )
            except SpecParseError as exc:
                return self._send(
                    HTTPStatus.OK,
                    _json_bytes(
                        {
                            "parse_error": str(exc),
                            "request": request,
                        }
                    ),
                )
            except ValueError as exc:
                return self._error(
                    HTTPStatus.BAD_REQUEST, f"could not run that spec: {exc}"
                )
            self._send(HTTPStatus.OK, _json_bytes(payload))

    return Handler


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    library: Library | None = None,
) -> int:
    """Run the UI until interrupted."""
    print("Loading the library (attaching measured curves)...")
    handler = build_handler(library)
    try:
        httpd = ThreadingHTTPServer((host, port), handler)
    except OSError as exc:
        print(f"Could not bind {host}:{port} -- {exc}")
        print("Another process may already be using that port; try --port.")
        return 1

    url = f"http://{host}:{port}/"
    print(f"\nProp2Mol UI on {url}")
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(
            "  WARNING: this is not loopback. There is no authentication and\n"
            "  the payload includes the whole library, so anyone who can\n"
            "  reach this port can read it."
        )
    print("  Ctrl+C to stop.\n")

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        httpd.server_close()
    return 0
