"""Command-line interface for Kavach (`kavach scan`, `kavach version`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .sandbox import make_isolated_dynamic_runner
from .scanner import scan_model
from .stage4_report import format_terminal_summary, write_reports
from .web import serve_web


def _cmd_scan(args: argparse.Namespace) -> int:
    dynamic_runner = None
    telemetry = None
    if args.dynamic:
        dynamic_runner, telemetry = make_isolated_dynamic_runner(
            device=args.device,
            timeout_sec=args.dynamic_timeout,
            max_candidates=args.max_candidates,
            docker_image=args.docker_image,
        )

    result = scan_model(args.target, fail_fast=not args.no_fail_fast, dynamic_runner=dynamic_runner)
    if args.out:
        paths = write_reports(result, Path(args.out))
        if not args.json:
            print(format_terminal_summary(result))
            if telemetry and telemetry.get("status") != "not_run":
                print(f"Dynamic Worker: status={telemetry.get('status')} device={telemetry.get('device')} probes={telemetry.get('probe_count', 0)}")
                if telemetry.get("note"):
                    print(f"  Note: {telemetry['note']}")
            print("Saved reports:")
            for label, path in paths.items():
                print(f"  - {label:10s}: {path}")
    elif args.json:
        payload = result.to_dict()
        if telemetry:
            payload["dynamic_worker"] = telemetry
        print(json.dumps(payload, indent=2))
    else:
        print(format_terminal_summary(result))
        if telemetry and telemetry.get("status") != "not_run":
            print(f"Dynamic Worker: status={telemetry.get('status')} device={telemetry.get('device')} probes={telemetry.get('probe_count', 0)}")
            if telemetry.get("note"):
                print(f"  Note: {telemetry['note']}")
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
    p_scan.add_argument("--dynamic", action="store_true", help="Run Stage 3A/3B PyTorch probes inside an isolated subprocess/Docker worker")
    p_scan.add_argument("--dynamic-timeout", type=float, default=90.0, help="Hard timeout in seconds for the Stage 3 worker (default: 90)")
    p_scan.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="Device for Stage 3 worker")
    p_scan.add_argument("--max-candidates", type=int, default=12, help="Maximum trigger candidates swept per model (default: 12)")
    p_scan.add_argument("--docker-image", help="Optional Docker image name to isolate Stage 3 (--network=none --read-only)")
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
