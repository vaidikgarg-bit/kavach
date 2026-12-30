"""Command-line interface for Kavach (`kavach scan`, `kavach version`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .scanner import scan_model
from .stage4_report import format_terminal_summary, write_reports
from .web import serve_web


def _cmd_scan(args: argparse.Namespace) -> int:
    result = scan_model(args.target, fail_fast=not args.no_fail_fast)
    if args.out:
        paths = write_reports(result, Path(args.out))
        if not args.json:
            print(format_terminal_summary(result))
            print("Saved reports:")
            for label, path in paths.items():
                print(f"  - {label:10s}: {path}")
    elif args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_terminal_summary(result))
    return result.exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kavach",
        description="Kavach — Zero-execution security scanner & CycloneDX ML-BOM generator for open-weight models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Scan a model directory or single weight file")
    p_scan.add_argument("target", help="Path to model folder or weight file (.safetensors, .pt, .bin, .pkl, .onnx, .keras)")
    p_scan.add_argument("-o", "--out", help="Output directory for JSON, CycloneDX ML-BOM, SARIF, and HTML reports")
    p_scan.add_argument("--no-fail-fast", action="store_true", help="Continue to Stage 2/3 even after CRITICAL static findings")
    p_scan.add_argument("--json", action="store_true", help="Print JSON scan result to stdout")
    p_scan.set_defaults(func=_cmd_scan)

    p_ver = sub.add_parser("version", help="Print Kavach version")
    p_ver.set_defaults(func=lambda _args: (print(f"kavach {__version__}"), 0)[1])

    p_serve = sub.add_parser("serve", help="Launch the local Kavach Web Demo UI")
    p_serve.add_argument("--port", type=int, default=8765, help="Port to bind on 127.0.0.1 (default: 8765)")
    p_serve.set_defaults(func=lambda args: (serve_web(port=args.port), 0)[1])

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
