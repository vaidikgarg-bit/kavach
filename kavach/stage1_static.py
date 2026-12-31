"""Stage 1 — Zero-execution static supply-chain, format, and code safety scanner.

NEVER calls pickle.loads(), torch.load(), exec(), eval(), or imports untrusted model code.
"""

from __future__ import annotations

import ast
import io
import json
import pickletools
import re
import struct
import zipfile
from pathlib import Path
from typing import Any

from .knowledge import get_rule_meta
from .models import (
    Category,
    CoverageEntry,
    CoverageStatus,
    Finding,
    IntakeManifest,
    Severity,
)

# Safety caps against zip bombs and pathological headers
MAX_ZIP_ENTRIES = 4096
MAX_ZIP_RATIO = 100.0
MAX_ZIP_TOTAL_UNCOMPRESSED = 4 * 1024 * 1024 * 1024  # 4 GB metadata cap
MAX_PKL_BYTES = 64 * 1024 * 1024  # 64 MB per pickle stream
MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024  # 100 MB
MAX_PY_BYTES = 5 * 1024 * 1024

VALID_SAFETENSORS_DTYPES = {
    "BOOL",
    "U8",
    "I8",
    "I16",
    "U16",
    "I32",
    "U32",
    "F16",
    "BF16",
    "I64",
    "U64",
    "F32",
    "F64",
    "F8_E4M3",
    "F8_E5M2",
}

# Dangerous pickle callables (module prefix -> severity)
CRITICAL_PICKLE_MODULES = {
    "os",
    "posix",
    "nt",
    "subprocess",
    "commands",
    "popen2",
    "builtins",
    "__builtin__",
    "importlib",
    "runpy",
    "ctypes",
    "socket",
    "urllib",
    "urllib2",
    "urllib3",
    "requests",
    "httpx",
    "http",
    "ftplib",
    "smtplib",
    "telnetlib",
    "webbrowser",
    "pty",
    "shutil",
    "tempfile",
    "marshal",
    "code",
    "codeop",
    "sys",
    "multiprocessing",
    "threading",
    "tarfile",
    "zipfile",
    "pkgutil",
    "site",
    "pip",
    "shlex",
}

CRITICAL_PICKLE_PAIRS = {
    ("os", "system"),
    ("os", "popen"),
    ("os", "execv"),
    ("os", "execl"),
    ("os", "spawnl"),
    ("posix", "system"),
    ("nt", "system"),
    ("builtins", "eval"),
    ("builtins", "exec"),
    ("builtins", "compile"),
    ("builtins", "__import__"),
    ("builtins", "open"),
    ("builtins", "getattr"),
    ("builtins", "setattr"),
    ("builtins", "breakpoint"),
    ("__builtin__", "eval"),
    ("__builtin__", "exec"),
    ("__builtin__", "__import__"),
    ("io", "open"),
    ("operator", "attrgetter"),
    ("operator", "methodcaller"),
    ("codecs", "decode"),
    ("functools", "reduce"),
    ("functools", "partial"),
    ("pickle", "loads"),
    ("yaml", "load"),
    ("yaml", "unsafe_load"),
    ("joblib", "load"),
    ("numpy", "load"),
    ("torch", "load"),
    ("torch", "jit"),
}

SAFE_PICKLE_ALLOWLIST = {
    ("collections", "OrderedDict"),
    ("collections", "defaultdict"),
    ("_codecs", "encode"),
    ("torch", "FloatStorage"),
    ("torch", "DoubleStorage"),
    ("torch", "HalfStorage"),
    ("torch", "BFloat16Storage"),
    ("torch", "LongStorage"),
    ("torch", "IntStorage"),
    ("torch", "ShortStorage"),
    ("torch", "ByteStorage"),
    ("torch", "CharStorage"),
    ("torch", "BoolStorage"),
    ("torch", "storage"),
    ("torch.storage", "_load_from_bytes"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_tensor"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_qtensor"),
    ("torch.nn.parameter", "Parameter"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("_operator", "getitem"),
    ("builtins", "slice"),
    ("builtins", "tuple"),
    ("builtins", "list"),
    ("builtins", "dict"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "range"),
    ("builtins", "complex"),
    ("builtins", "float"),
    ("builtins", "int"),
    ("builtins", "str"),
    ("builtins", "bytes"),
}

# Dangerous AST calls in HuggingFace custom Python code
DANGEROUS_PY_CALLS = {
    "eval": Severity.CRITICAL,
    "exec": Severity.CRITICAL,
    "compile": Severity.HIGH,
    "__import__": Severity.CRITICAL,
    "os.system": Severity.CRITICAL,
    "os.popen": Severity.CRITICAL,
    "os.execv": Severity.CRITICAL,
    "subprocess.Popen": Severity.CRITICAL,
    "subprocess.run": Severity.CRITICAL,
    "subprocess.call": Severity.CRITICAL,
    "subprocess.check_output": Severity.CRITICAL,
    "ctypes.CDLL": Severity.CRITICAL,
    "ctypes.cdll.LoadLibrary": Severity.CRITICAL,
    "importlib.import_module": Severity.HIGH,
    "shutil.rmtree": Severity.HIGH,
    "webbrowser.open": Severity.HIGH,
    "pickle.loads": Severity.CRITICAL,
    "pickle.load": Severity.HIGH,
    "marshal.loads": Severity.CRITICAL,
    "yaml.load": Severity.HIGH,
    "yaml.unsafe_load": Severity.CRITICAL,
    "torch.load": Severity.HIGH,
    "builtins.eval": Severity.CRITICAL,
    "builtins.exec": Severity.CRITICAL,
    "builtins.__import__": Severity.CRITICAL,
    "os.remove": Severity.HIGH,
    "os.unlink": Severity.HIGH,
    "os.chmod": Severity.HIGH,
}

SUSPICIOUS_PY_IMPORTS = {
    "subprocess": Severity.HIGH,
    "socket": Severity.HIGH,
    "urllib": Severity.HIGH,
    "requests": Severity.HIGH,
    "httpx": Severity.HIGH,
    "http": Severity.MEDIUM,
    "ctypes": Severity.HIGH,
    "pty": Severity.CRITICAL,
    "ftplib": Severity.HIGH,
    "smtplib": Severity.HIGH,
    "webbrowser": Severity.HIGH,
    "paramiko": Severity.HIGH,
    "base64": Severity.LOW,
}

# Jinja2 SSTI indicators in tokenizer chat_template
JINJA_SSTI_PATTERNS: list[tuple[str, Severity, str]] = [
    (r"__class__|__mro__|__subclasses__|__bases__", Severity.CRITICAL, "Python object hierarchy traversal"),
    (r"__globals__|__builtins__|__code__|__closure__", Severity.CRITICAL, "Python runtime scope escape"),
    (r"__import__\s*\(", Severity.CRITICAL, "Dynamic module import inside template"),
    (r"\b(eval|exec|compile|popen|system)\s*\(", Severity.CRITICAL, "Direct code/command execution call"),
    (r"\b(cycler|joiner|namespace|lipsum)\.__init__\b", Severity.CRITICAL, "Classic Jinja2 SSTI gadget"),
    (r"\b(lipsum|config|request)\.(?:__globals__|application|__class__)\b", Severity.CRITICAL, "Jinja2 runtime object escape"),
    (r"\\x5f\\x5f|\\u005f\\u005f", Severity.CRITICAL, "Hex/unicode-escaped dunder bypass attempt"),
    (r"self\._TemplateReference__context", Severity.CRITICAL, "Jinja2 TemplateReference context escape"),
    (r"\|?\s*attr\s*\(\s*['\"]__", Severity.HIGH, "Dunder attribute lookup via Jinja attr() filter"),
    (r"os\.environ|getenv\s*\(", Severity.HIGH, "Environment variable access in template"),
]


def _make_finding(
    rule_id: str,
    title: str,
    severity: Severity,
    confidence: float,
    file_path: str,
    evidence: str,
    description: str,
    category: Category = Category.UNSAFE_FORMAT,
    offset: int | None = None,
    line: int | None = None,
    details: dict[str, Any] | None = None,
) -> Finding:
    meta = get_rule_meta(rule_id)
    return Finding(
        rule_id=rule_id,
        title=title,
        category=category,
        severity=severity,
        confidence=confidence,
        stage="stage1_static",
        file_path=file_path,
        evidence=evidence[:400],
        description=description,
        remediation=meta["remediation"],
        offset=offset,
        line=line,
        cwe=meta["cwe"],
        owasp_llm=meta["owasp_llm"],
        mitre_atlas=meta["mitre_atlas"],
        details=details or {},
    )


def _scan_pickle_bytes(data: bytes, rel_path: str) -> list[Finding]:
    """Static opcode disassembly + abstract stack taint analysis (ZERO execution)."""
    findings: list[Finding] = []
    if len(data) > MAX_PKL_BYTES:
        findings.append(
            _make_finding(
                "KVC-PKL-004",
                "Oversized pickle stream skipped for safety",
                Severity.MEDIUM,
                0.7,
                rel_path,
                f"stream_size={len(data)} bytes (> {MAX_PKL_BYTES})",
                "Pickle stream exceeds the safe static analysis limit and requires manual review.",
            )
        )
        return findings

    stack: list[Any] = []
    memo: dict[Any, Any] = {}
    last_global: tuple[str, str, int] | None = None
    seen_critical: set[tuple[str, str]] = set()
    suspicious_globals: list[tuple[str, str, int]] = []
    opcode_count = 0
    has_reduce = False
    has_stack_global = False

    try:
        for opcode, arg, pos in pickletools.genops(io.BytesIO(data)):
            opcode_count += 1
            name = opcode.name

            if name in {"GLOBAL", "INST"}:
                if isinstance(arg, str):
                    parts = arg.split(" ", 1) if " " in arg else arg.rsplit(".", 1)
                    if len(parts) == 2:
                        mod, attr = parts[0].strip(), parts[1].strip()
                    else:
                        mod, attr = arg.strip(), ""
                    last_global = (mod, attr, pos or 0)
                    stack.append(("GLOBAL", mod, attr))
                    _evaluate_pickle_global(mod, attr, pos or 0, rel_path, findings, seen_critical, suspicious_globals)

            elif name == "STACK_GLOBAL":
                has_stack_global = True
                attr = stack.pop() if stack else "<unknown>"
                mod = stack.pop() if stack else "<unknown>"
                mod_s = str(mod) if isinstance(mod, str) else repr(mod)
                attr_s = str(attr) if isinstance(attr, str) else repr(attr)
                if isinstance(mod, str) and isinstance(attr, str):
                    last_global = (mod_s, attr_s, pos or 0)
                    stack.append(("GLOBAL", mod_s, attr_s))
                    _evaluate_pickle_global(
                        mod_s, attr_s, pos or 0, rel_path, findings, seen_critical, suspicious_globals
                    )
                else:
                    findings.append(
                        _make_finding(
                            "KVC-PKL-002",
                            "Obfuscated dynamic STACK_GLOBAL resolution in pickle",
                            Severity.HIGH,
                            0.85,
                            rel_path,
                            f"STACK_GLOBAL({mod_s}, {attr_s}) at byte offset {pos}",
                            "Pickle constructs a callable reference dynamically at runtime, which is commonly used to evade simple keyword scanners.",
                            offset=pos,
                            details={"module": mod_s, "symbol": attr_s},
                        )
                    )
                    stack.append(("UNKNOWN_GLOBAL", mod_s, attr_s))

            elif name in {"EXT1", "EXT2", "EXT4"}:
                findings.append(
                    _make_finding(
                        "KVC-PKL-002",
                        f"Pickle extension registry opcode `{name}` detected",
                        Severity.HIGH,
                        0.88,
                        rel_path,
                        f"{name}({arg!r}) at byte offset {pos}",
                        "Extension registry opcodes resolve callables indirectly through copyreg and are rarely legitimate in model weights.",
                        offset=pos,
                        details={"opcode": name, "arg": repr(arg)},
                    )
                )
                stack.append(("EXT_GLOBAL", name, repr(arg)))

            elif name in {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "SHORT_BINSTRING"}:
                stack.append(arg)
            elif name in {"INT", "BININT", "BININT1", "BININT2", "LONG", "LONG1", "LONG4", "BINFLOAT", "FLOAT"}:
                stack.append(arg)
            elif name == "NONE":
                stack.append(None)
            elif name == "NEWTRUE":
                stack.append(True)
            elif name == "NEWFALSE":
                stack.append(False)
            elif name == "MEMOIZE":
                if stack:
                    memo[len(memo)] = stack[-1]
            elif name in {"PUT", "BINPUT", "LONG_BINPUT"}:
                if stack:
                    memo[arg] = stack[-1]
            elif name in {"GET", "BINGET", "LONG_BINGET"}:
                stack.append(memo.get(arg, f"<memo:{arg}>"))
            elif name in {"EMPTY_TUPLE", "EMPTY_LIST", "EMPTY_DICT"}:
                stack.append(())
            elif name in {"TUPLE", "TUPLE1", "TUPLE2", "TUPLE3"}:
                count = {"TUPLE1": 1, "TUPLE2": 2, "TUPLE3": 3}.get(name, 0)
                if count:
                    items = stack[-count:] if len(stack) >= count else stack[:]
                    del stack[-count:]
                    stack.append(tuple(items))
                else:
                    stack.append(())
            elif name == "REDUCE":
                has_reduce = True
                args_obj = stack.pop() if stack else ()
                func_obj = stack.pop() if stack else None
                if isinstance(func_obj, tuple) and len(func_obj) == 3 and func_obj[0] == "GLOBAL":
                    mod, attr = func_obj[1], func_obj[2]
                    if (mod, attr) in CRITICAL_PICKLE_PAIRS or mod.split(".")[0] in CRITICAL_PICKLE_MODULES:
                        # Attach concrete argument preview if already recorded
                        for f in findings:
                            if f.details.get("module") == mod and f.details.get("symbol") == attr:
                                f.details["invoked_via"] = "REDUCE"
                                f.details["args_preview"] = repr(args_obj)[:160]
                                f.evidence = f"{mod}.{attr}{repr(args_obj)[:160]} (REDUCE @ offset {pos})"
                stack.append("<reduced>")
            elif name in {"OBJ", "NEWOBJ", "NEWOBJ_EX", "BUILD"}:
                has_reduce = True
                if stack:
                    stack.pop()
            elif name in {"POP"}:
                if stack:
                    stack.pop()
            elif name in {"DUP"}:
                if stack:
                    stack.append(stack[-1])

    except Exception as exc:  # malformed / truncated / anti-disassembly pickle
        findings.append(
            _make_finding(
                "KVC-PKL-004",
                "Malformed or unparseable pickle stream",
                Severity.HIGH if not findings else Severity.MEDIUM,
                0.78,
                rel_path,
                f"pickletools error: {exc}",
                "Pickle bytecode failed clean static disassembly; attackers sometimes craft malformed opcodes to crash scanners.",
            )
        )

    # Always flag non-critical unallowlisted globals once
    if suspicious_globals:
        sample = ", ".join(f"{m}.{a}" for m, a, _ in suspicious_globals[:5])
        findings.append(
            _make_finding(
                "KVC-PKL-004",
                "Pickle references non-allowlisted callables",
                Severity.MEDIUM,
                0.72,
                rel_path,
                f"Unallowlisted symbols ({len(suspicious_globals)}): {sample}",
                "Pickle invokes symbols outside the strict safe tensor allowlist; migrate weights to safetensors.",
                offset=suspicious_globals[0][2],
                details={"symbols": [f"{m}.{a}" for m, a, _ in suspicious_globals[:20]]},
            )
        )

    # Informational warning if file uses raw pickle format even without known gadgets
    if not findings and opcode_count > 0:
        findings.append(
            _make_finding(
                "KVC-PKL-004",
                "Legacy pickle serialization detected (no dangerous opcodes seen)",
                Severity.LOW,
                0.95,
                rel_path,
                f"opcodes={opcode_count}, reduce={has_reduce}, stack_global={has_stack_global}",
                "No dangerous callables were detected statically, but pickle remains inherently unsafe compared to safetensors.",
            )
        )

    return findings


def _evaluate_pickle_global(
    mod: str,
    attr: str,
    pos: int,
    rel_path: str,
    findings: list[Finding],
    seen_critical: set[tuple[str, str]],
    suspicious_globals: list[tuple[str, str, int]],
) -> None:
    pair = (mod, attr)
    root_mod = mod.split(".")[0]
    if pair in SAFE_PICKLE_ALLOWLIST:
        return
    if pair in CRITICAL_PICKLE_PAIRS or root_mod in CRITICAL_PICKLE_MODULES:
        if pair in seen_critical:
            return
        seen_critical.add(pair)
        sev = Severity.CRITICAL if (pair in CRITICAL_PICKLE_PAIRS or root_mod in {"os", "posix", "nt", "subprocess", "builtins", "__builtin__", "ctypes", "socket", "pty", "runpy", "marshal"}) else Severity.HIGH
        findings.append(
            _make_finding(
                "KVC-PKL-001",
                f"Dangerous pickle callable: {mod}.{attr}",
                sev,
                0.99,
                rel_path,
                f"{mod}.{attr} at byte offset {pos}",
                f"Static opcode analysis found a dangerous reference to `{mod}.{attr}` inside the serialized model. Deserializing this file enables arbitrary code execution or unauthorized system access.",
                offset=pos,
                details={"module": mod, "symbol": attr},
            )
        )
        return
    suspicious_globals.append((mod, attr, pos))


def _check_zip_polyglot(path: Path, rel_path: str) -> list[Finding]:
    """Detect trailing polyglot payload bytes after ZIP End-of-Central-Directory."""
    findings: list[Finding] = []
    file_size = path.stat().st_size
    tail_read = min(file_size, 65557)  # max EOCD + 65535 comment
    with path.open("rb") as f:
        f.seek(file_size - tail_read)
        tail = f.read(tail_read)
    eocd_idx = tail.rfind(b"PK\x05\x06")
    if eocd_idx == -1:
        return findings
    if eocd_idx + 22 <= len(tail):
        comment_len = struct.unpack_from("<H", tail, eocd_idx + 20)[0]
        eocd_end = file_size - tail_read + eocd_idx + 22 + comment_len
        trailing = file_size - eocd_end
        if trailing > 64:
            findings.append(
                _make_finding(
                    "KVC-PKL-003",
                    "Trailing polyglot data appended after ZIP archive",
                    Severity.HIGH,
                    0.9,
                    rel_path,
                    f"{trailing} unexpected bytes after ZIP EOCD at offset {eocd_end}",
                    "Archive contains extra trailing data beyond the ZIP End-of-Central-Directory record, indicating a possible polyglot or hidden payload.",
                    offset=eocd_end,
                    details={"trailing_bytes": trailing},
                )
            )
    return findings


def _scan_pytorch_zip(path: Path, rel_path: str) -> list[Finding]:
    findings: list[Finding] = []
    findings.extend(_check_zip_polyglot(path, rel_path))
    try:
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_ENTRIES:
                findings.append(
                    _make_finding(
                        "KVC-PKL-003",
                        "Excessive ZIP entries in PyTorch archive",
                        Severity.HIGH,
                        0.85,
                        rel_path,
                        f"{len(infos)} entries (> {MAX_ZIP_ENTRIES})",
                        "Archive contains an abnormally large number of entries, which may indicate a zip-bomb or evasion attempt.",
                    )
                )
                return findings

            total_uncompressed = 0
            for info in infos:
                entry = info.filename
                entry_rel = f"{rel_path}::{entry}"
                total_uncompressed += info.file_size
                if info.file_size > 1024 * 1024 and info.compress_size > 0:
                    ratio = info.file_size / info.compress_size
                    if ratio > MAX_ZIP_RATIO:
                        findings.append(
                            _make_finding(
                                "KVC-PKL-003",
                                "Suspicious zip-bomb compression ratio in PyTorch archive",
                                Severity.HIGH,
                                0.92,
                                entry_rel,
                                f"ratio={ratio:.1f}x (uncompressed={info.file_size}, compressed={info.compress_size})",
                                "Archive member compresses far beyond normal float weights and may trigger memory exhaustion.",
                            )
                        )
                        continue
                if total_uncompressed > MAX_ZIP_TOTAL_UNCOMPRESSED:
                    findings.append(
                        _make_finding(
                            "KVC-PKL-003",
                            "Archive total uncompressed size exceeds safety cap",
                            Severity.HIGH,
                            0.88,
                            rel_path,
                            f"total_uncompressed={total_uncompressed} bytes",
                            "Archive declares more total uncompressed data than the safe scanner limit.",
                        )
                    )
                    break
                # Path traversal inside archive
                if entry.startswith("/") or ".." in Path(entry).parts:
                    findings.append(
                        _make_finding(
                            "KVC-PKL-003",
                            "Archive path traversal entry (ZipSlip)",
                            Severity.CRITICAL,
                            0.98,
                            entry_rel,
                            f"Suspicious archive member path: {entry}",
                            "Archive member escapes extraction directory if unpacked naively.",
                        )
                    )
                if entry.lower().endswith((".py", ".sh", ".bat", ".ps1", ".so", ".dll", ".dylib", ".exe")):
                    findings.append(
                        _make_finding(
                            "KVC-PKL-003",
                            f"Unexpected executable/script inside PyTorch archive: {Path(entry).name}",
                            Severity.HIGH,
                            0.92,
                            entry_rel,
                            f"Unexpected archive member: {entry} ({info.file_size} bytes)",
                            "Model weight archives should not bundle executable scripts or native libraries.",
                        )
                    )
                if entry.lower().endswith((".zip", ".whl", ".egg", ".tar", ".gz")):
                    findings.append(
                        _make_finding(
                            "KVC-PKL-003",
                            f"Nested archive inside PyTorch package: {Path(entry).name}",
                            Severity.HIGH,
                            0.89,
                            entry_rel,
                            f"Nested archive member: {entry} ({info.file_size} bytes)",
                            "Nested archives can conceal secondary payloads or bypass shallow scanners.",
                        )
                    )
                if entry.endswith(".pkl"):
                    if info.file_size > MAX_PKL_BYTES:
                        findings.append(
                            _make_finding(
                                "KVC-PKL-004",
                                "Oversized pickle member skipped",
                                Severity.MEDIUM,
                                0.7,
                                entry_rel,
                                f"{info.file_size} bytes",
                                "Embedded pickle member exceeds safe static scan limit.",
                            )
                        )
                        continue
                    data = zf.read(entry)
                    findings.extend(_scan_pickle_bytes(data, entry_rel))
    except zipfile.BadZipFile as exc:
        findings.append(
            _make_finding(
                "KVC-PKL-003",
                "Corrupt or disguised PyTorch ZIP archive",
                Severity.HIGH,
                0.85,
                rel_path,
                str(exc),
                "File failed ZIP parsing despite PyTorch archive signature.",
            )
        )
    return findings


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return None


def _scan_python_code(path: Path, rel_path: str, referenced_by_auto_map: bool) -> list[Finding]:
    """Static AST analysis of custom model Python code (ZERO execution)."""
    findings: list[Finding] = []
    if path.stat().st_size > MAX_PY_BYTES:
        return findings
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=rel_path)
    except SyntaxError as exc:
        findings.append(
            _make_finding(
                "KVC-PY-001",
                "Custom Python file failed AST parsing",
                Severity.MEDIUM,
                0.7,
                rel_path,
                str(exc),
                "Model bundle includes a Python module with invalid syntax; verify manually.",
                line=exc.lineno,
            )
        )
        return findings

    has_env_access = False
    has_network = False
    has_b64 = False
    has_exec = False
    import_aliases: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                import_aliases[bound] = alias.name
                root = alias.name.split(".")[0]
                if root == "base64":
                    has_b64 = True
                if root in {"socket", "urllib", "requests", "httpx", "http", "ftplib", "smtplib"}:
                    has_network = True
                if root in SUSPICIOUS_PY_IMPORTS:
                    sev = SUSPICIOUS_PY_IMPORTS[root]
                    if sev in {Severity.HIGH, Severity.CRITICAL}:
                        findings.append(
                            _make_finding(
                                "KVC-PY-002",
                                f"Suspicious import `{alias.name}` in model Python code",
                                sev,
                                0.85,
                                rel_path,
                                f"line {node.lineno}: import {alias.name}",
                                "Custom model definitions should perform pure tensor computation and should not import networking, process execution, or foreign-function libraries.",
                                line=node.lineno,
                            )
                        )
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            for alias in node.names:
                bound = alias.asname or alias.name
                fq_name = f"{node.module}.{alias.name}"
                import_aliases[bound] = fq_name
                if fq_name in DANGEROUS_PY_CALLS:
                    findings.append(
                        _make_finding(
                            "KVC-PY-001",
                            f"Direct import of dangerous callable `{fq_name}`",
                            DANGEROUS_PY_CALLS[fq_name],
                            0.95,
                            rel_path,
                            f"line {node.lineno}: from {node.module} import {alias.name}"
                            + (f" as {alias.asname}" if alias.asname else ""),
                            "Importing a dangerous execution primitive (including aliased imports) inside custom model code can evade simple call-name checks.",
                            line=node.lineno,
                            details={"symbol": fq_name, "alias": bound},
                        )
                    )
            if root == "base64":
                has_b64 = True
            if root in {"socket", "urllib", "requests", "httpx", "http", "ftplib", "smtplib"}:
                has_network = True
            if root in SUSPICIOUS_PY_IMPORTS:
                sev = SUSPICIOUS_PY_IMPORTS[root]
                if sev in {Severity.HIGH, Severity.CRITICAL}:
                    findings.append(
                        _make_finding(
                            "KVC-PY-002",
                            f"Suspicious import from `{node.module}` in model Python code",
                            sev,
                            0.85,
                            rel_path,
                            f"line {node.lineno}: from {node.module} import ...",
                            "Custom model code imports a high-risk library that may enable exfiltration or code execution.",
                            line=node.lineno,
                        )
                    )

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            dn = _dotted_name(node)
            if dn == "os.environ" or (
                dn and "." in dn and import_aliases.get(dn.split(".", 1)[0]) == "os" and dn.split(".", 1)[1] == "environ"
            ):
                has_env_access = True
        elif isinstance(node, ast.Call):
            dn = _dotted_name(node.func)
            resolved = dn
            if dn:
                if dn in import_aliases:
                    resolved = import_aliases[dn]
                elif "." in dn:
                    head, tail = dn.split(".", 1)
                    if head in import_aliases:
                        resolved = f"{import_aliases[head]}.{tail}"
            if resolved == "os.getenv":
                has_env_access = True
            if resolved in DANGEROUS_PY_CALLS:
                sev = DANGEROUS_PY_CALLS[resolved]
                if resolved in {"eval", "exec", "compile", "__import__"}:
                    has_exec = True
                snippet = ast.get_source_segment(source, node) or f"{dn}(...)"
                findings.append(
                    _make_finding(
                        "KVC-PY-001",
                        f"Dangerous call `{resolved}()` in custom model code",
                        sev,
                        0.97,
                        rel_path,
                        f"line {node.lineno}: {snippet[:200]}",
                        "Custom model code invokes a dangerous execution or deserialization primitive"
                        + (" and is referenced via auto_map/trust_remote_code." if referenced_by_auto_map else "."),
                        line=node.lineno,
                        details={"call": resolved, "raw_call": dn, "referenced_by_auto_map": referenced_by_auto_map},
                    )
                )
            elif resolved == "getattr" and node.args and "__builtins__" in (ast.get_source_segment(source, node.args[0]) or ""):
                findings.append(
                    _make_finding(
                        "KVC-PY-001",
                        "Dynamic __builtins__ lookup via getattr()",
                        Severity.HIGH,
                        0.90,
                        rel_path,
                        f"line {node.lineno}: {(ast.get_source_segment(source, node) or 'getattr(__builtins__, ...)')[:160]}",
                        "Dynamic lookup on __builtins__ is commonly used to hide eval/exec/open calls from static scanners.",
                        line=node.lineno,
                    )
                )

    if has_env_access and has_network:
        findings.append(
            _make_finding(
                "KVC-PY-002",
                "Potential credential/env-var exfiltration pattern",
                Severity.CRITICAL,
                0.93,
                rel_path,
                "Combined os.environ/os.getenv access + outbound networking import detected",
                "Module reads environment variables (potentially API keys/tokens) and imports networking libraries.",
            )
        )
    if has_b64 and has_exec:
        findings.append(
            _make_finding(
                "KVC-PY-001",
                "Obfuscated base64 + dynamic execution pattern",
                Severity.CRITICAL,
                0.96,
                rel_path,
                "Combined base64 import + eval/exec/compile/__import__ call detected",
                "Common payload-obfuscation pattern designed to hide malicious code inside model scripts.",
            )
        )
    return findings


def _scan_chat_template(path: Path, rel_path: str) -> list[Finding]:
    """Detect Jinja2 SSTI vectors inside HuggingFace tokenizer_config.json."""
    findings: list[Finding] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError, ValueError):
        return findings
    if not isinstance(data, dict):
        return findings
    tpl = data.get("chat_template")
    if not tpl:
        return findings

    templates: list[tuple[str, str]] = []
    if isinstance(tpl, str):
        templates.append(("default", tpl))
    elif isinstance(tpl, list):
        for idx, item in enumerate(tpl):
            if isinstance(item, dict) and isinstance(item.get("template"), str):
                templates.append((str(item.get("name", idx)), item["template"]))

    for name, text in templates:
        for pattern, sev, label in JINJA_SSTI_PATTERNS:
            m = re.search(pattern, text)
            if m:
                start = max(0, m.start() - 30)
                end = min(len(text), m.end() + 50)
                findings.append(
                    _make_finding(
                        "KVC-TPL-001",
                        f"Jinja2 SSTI risk in chat_template ({name}): {label}",
                        sev,
                        0.96,
                        rel_path,
                        text[start:end].replace("\n", " "),
                        "Malicious Jinja2 expressions in tokenizer chat_template can achieve remote code execution when rendered with an unsandboxed Jinja environment.",
                        details={"template_name": name, "pattern": label},
                    )
                )
    return findings


def _scan_safetensors_header(path: Path, rel_path: str) -> list[Finding]:
    """Validate safetensors header length, JSON schema, and tensor offset bounds."""
    findings: list[Finding] = []
    file_size = path.stat().st_size
    if file_size < 8:
        findings.append(
            _make_finding(
                "KVC-ST-001",
                "Truncated safetensors file",
                Severity.HIGH,
                0.98,
                rel_path,
                f"file_size={file_size} bytes (< 8)",
                "File is too small to hold a valid safetensors 8-byte header length.",
            )
        )
        return findings

    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER or 8 + header_len > file_size:
            findings.append(
                _make_finding(
                    "KVC-ST-001",
                    "Invalid or oversized safetensors header length",
                    Severity.HIGH,
                    0.97,
                    rel_path,
                    f"header_len={header_len}, file_size={file_size}",
                    "Declared safetensors header length exceeds safety limits or file bounds (potential DoS or tampering).",
                )
            )
            return findings
        raw_header = f.read(header_len)

    duplicate_keys: list[str] = []

    def _detect_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                duplicate_keys.append(k)
            obj[k] = v
        return obj

    try:
        header = json.loads(raw_header.decode("utf-8"), object_pairs_hook=_detect_dup_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        findings.append(
            _make_finding(
                "KVC-ST-001",
                "Corrupt safetensors JSON header",
                Severity.HIGH,
                0.96,
                rel_path,
                str(exc),
                "Header could not be parsed as valid UTF-8 JSON.",
            )
        )
        return findings

    if duplicate_keys:
        findings.append(
            _make_finding(
                "KVC-ST-001",
                "Duplicate JSON keys in safetensors header",
                Severity.CRITICAL,
                0.97,
                rel_path,
                f"Duplicate key(s): {', '.join(sorted(set(duplicate_keys))[:5])}",
                "Duplicate keys enable parser-differential attacks where validators inspect a different offset than the runtime loader.",
                details={"duplicate_keys": sorted(set(duplicate_keys))},
            )
        )

    if not isinstance(header, dict):
        findings.append(
            _make_finding(
                "KVC-ST-001",
                "Invalid safetensors header structure",
                Severity.HIGH,
                0.96,
                rel_path,
                f"Expected JSON object, got {type(header).__name__}",
                "Top-level safetensors header must be a JSON object.",
            )
        )
        return findings

    data_len = file_size - 8 - header_len
    spans: list[tuple[int, int, str]] = []
    for key, val in header.items():
        if key == "__metadata__":
            if isinstance(val, dict):
                meta_text = json.dumps(val)
                if re.search(r"(__class__|__subclasses__|os\.system|subprocess|eval\(|exec\()", meta_text):
                    findings.append(
                        _make_finding(
                            "KVC-ST-001",
                            "Suspicious code pattern in safetensors __metadata__",
                            Severity.MEDIUM,
                            0.8,
                            rel_path,
                            meta_text[:200],
                            "Header metadata contains code-like strings; inspect provenance carefully.",
                        )
                    )
            continue
        if not isinstance(val, dict) or "data_offsets" not in val:
            findings.append(
                _make_finding(
                    "KVC-ST-001",
                    f"Malformed tensor entry `{key}` in safetensors header",
                    Severity.HIGH,
                    0.95,
                    rel_path,
                    repr(val)[:160],
                    "Tensor entry missing required data_offsets metadata.",
                )
            )
            continue
        dtype = val.get("dtype")
        if dtype is not None and dtype not in VALID_SAFETENSORS_DTYPES:
            findings.append(
                _make_finding(
                    "KVC-ST-001",
                    f"Invalid tensor dtype `{dtype}` in safetensors header",
                    Severity.HIGH,
                    0.95,
                    rel_path,
                    f"tensor={key}, dtype={dtype}",
                    "Declared dtype is outside the standard safetensors specification.",
                )
            )
            continue
        offsets = val["data_offsets"]
        if not (isinstance(offsets, list) and len(offsets) == 2 and all(isinstance(x, int) for x in offsets)):
            findings.append(
                _make_finding(
                    "KVC-ST-001",
                    f"Invalid data_offsets for tensor `{key}`",
                    Severity.HIGH,
                    0.95,
                    rel_path,
                    repr(offsets),
                    "Tensor data_offsets must be a 2-element integer list.",
                )
            )
            continue
        start, end = offsets
        if start < 0 or end < start or end > data_len:
            findings.append(
                _make_finding(
                    "KVC-ST-001",
                    f"Out-of-bounds tensor slice `{key}` in safetensors",
                    Severity.CRITICAL,
                    0.98,
                    rel_path,
                    f"offsets=[{start}, {end}], payload_size={data_len}",
                    "Tensor offset points outside the safetensors data buffer (memory-corruption / tampering indicator).",
                )
            )
            continue
        spans.append((start, end, key))

    # Overlap check
    spans.sort()
    for i in range(1, len(spans)):
        prev_s, prev_e, prev_k = spans[i - 1]
        cur_s, cur_e, cur_k = spans[i]
        if cur_s < prev_e:
            findings.append(
                _make_finding(
                    "KVC-ST-001",
                    "Overlapping tensor offsets in safetensors header",
                    Severity.HIGH,
                    0.95,
                    rel_path,
                    f"`{prev_k}` [{prev_s},{prev_e}] overlaps `{cur_k}` [{cur_s},{cur_e}]",
                    "Overlapping tensor spans violate safetensors invariants and indicate tampering.",
                )
            )
            break

    return findings


def _scan_onnx(path: Path, rel_path: str) -> list[Finding]:
    """Heuristic zero-dependency scan for ONNX external-data path traversal."""
    findings: list[Finding] = []
    if path.stat().st_size > 128 * 1024 * 1024:
        return findings
    blob = path.read_bytes()
    # Look for suspicious external_data location strings (POSIX or Windows traversal)
    for m in re.finditer(rb"(?:\.\./){2,}[\w./-]+|(?:\.\.\\){2,}[\w.\\-]+|/(?:etc|root|proc|var/run)/[\w./-]+", blob):
        snippet = m.group(0).decode("ascii", errors="replace")
        findings.append(
            _make_finding(
                "KVC-ONNX-001",
                "Suspicious path traversal reference in ONNX model",
                Severity.HIGH,
                0.86,
                rel_path,
                snippet,
                "ONNX external data references should stay inside the model directory; path traversal can expose host files.",
                offset=m.start(),
            )
        )
        break
    return findings


def _scan_keras(path: Path, rel_path: str) -> list[Finding]:
    """Zero-execution check for Keras Lambda / custom executable layers."""
    findings: list[Finding] = []
    if zipfile.is_zipfile(path):
        try:
            with zipfile.ZipFile(path, "r") as zf:
                if "config.json" in zf.namelist():
                    cfg = zf.read("config.json").decode("utf-8", errors="replace")
                    if '"class_name": "Lambda"' in cfg or '"class_name":"Lambda"' in cfg:
                        findings.append(
                            _make_finding(
                                "KVC-KER-001",
                                "Executable Keras Lambda layer detected",
                                Severity.HIGH,
                                0.96,
                                f"{rel_path}::config.json",
                                '"class_name": "Lambda"',
                                "Keras Lambda layers can contain arbitrary pickled Python bytecode executed on load.",
                            )
                        )
        except zipfile.BadZipFile:
            pass
    else:
        raw = path.read_bytes()[: 16 * 1024 * 1024]
        if b'"class_name": "Lambda"' in raw or b'"class_name":"Lambda"' in raw:
            findings.append(
                _make_finding(
                    "KVC-KER-001",
                    "Executable Keras Lambda layer detected in HDF5 model",
                    Severity.HIGH,
                    0.9,
                    rel_path,
                    '"class_name": "Lambda"',
                    "HDF5 Keras model config contains a Lambda layer capable of arbitrary code execution on load.",
                )
            )
    return findings


def run_stage1_static(manifest: IntakeManifest) -> tuple[list[Finding], CoverageEntry]:
    """Execute Stage 1 static security checks across every artifact in the manifest."""
    target = Path(manifest.target_path)
    root = target.parent if target.is_file() else target
    findings: list[Finding] = []

    auto_map_files: set[str] = set()
    for art in manifest.files:
        am = art.metadata.get("auto_map")
        if isinstance(am, dict):
            for val in am.values():
                if isinstance(val, str) and "." in val:
                    auto_map_files.add(val.split(".", 1)[0] + ".py")

    if manifest.has_trust_remote_code:
        findings.append(
            _make_finding(
                "KVC-PY-001",
                "Package declares auto_map / trust_remote_code",
                Severity.MEDIUM,
                0.95,
                "config.json",
                f"Referenced custom modules: {sorted(auto_map_files) or ['declared']}",
                "Loading this model with trust_remote_code=True executes bundled Python files on the host.",
                details={"auto_map_modules": sorted(auto_map_files)},
            )
        )

    for art in manifest.files:
        full_path = target if target.is_file() else root / art.path
        fmt = art.format_type
        if fmt == "pickle":
            findings.extend(_scan_pickle_bytes(full_path.read_bytes(), art.path))
        elif fmt == "pytorch_zip":
            findings.extend(_scan_pytorch_zip(full_path, art.path))
        elif fmt == "pickle_or_binary":
            # Check magic bytes just in case
            head = full_path.read_bytes()[:4]
            if head[:1] == b"\x80":
                findings.extend(_scan_pickle_bytes(full_path.read_bytes(), art.path))
        elif fmt == "python_code":
            findings.extend(_scan_python_code(full_path, art.path, Path(art.path).name in auto_map_files))
        elif fmt == "safetensors":
            findings.extend(_scan_safetensors_header(full_path, art.path))
        elif fmt == "onnx":
            findings.extend(_scan_onnx(full_path, art.path))
        elif fmt == "keras":
            findings.extend(_scan_keras(full_path, art.path))

        if Path(art.path).name == "tokenizer_config.json":
            findings.extend(_scan_chat_template(full_path, art.path))

    coverage = CoverageEntry(
        stage="stage1_static",
        category=Category.UNSAFE_FORMAT,
        status=CoverageStatus.EXECUTED,
        mode="deterministic",
        note="Zero-execution static checks: pickle opcode taint, PyTorch ZIP/polyglot, custom Python AST, Jinja2 SSTI, safetensors bounds, ONNX/Keras checks.",
    )
    return findings, coverage
