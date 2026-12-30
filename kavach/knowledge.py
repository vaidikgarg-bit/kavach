"""Security taxonomy mappings (CWE, OWASP LLM Top 10, MITRE ATLAS) and rules metadata."""

from __future__ import annotations

RULE_TAXONOMY: dict[str, dict[str, str]] = {
    "KVC-PKL-001": {
        "cwe": "CWE-502",
        "owasp_llm": "LLM03:2025 Supply Chain",
        "mitre_atlas": "AML.T0010",
        "remediation": (
            "Convert weights to safetensors format and remove pickle-based archives. "
            "Never load untrusted .pt/.bin/.pkl files with pickle.loads or torch.load(weights_only=False)."
        ),
    },
    "KVC-PKL-002": {
        "cwe": "CWE-502",
        "owasp_llm": "LLM03:2025 Supply Chain",
        "mitre_atlas": "AML.T0010",
        "remediation": (
            "Audit dynamic STACK_GLOBAL/REDUCE resolution chains; re-export the model from "
            "trusted source weights into safetensors."
        ),
    },
    "KVC-PKL-003": {
        "cwe": "CWE-434",
        "owasp_llm": "LLM03:2025 Supply Chain",
        "mitre_atlas": "AML.T0010",
        "remediation": (
            "Inspect archive structure for polyglot or appended payloads; reject files with "
            "trailing executable or unexpected zip content."
        ),
    },
    "KVC-PKL-004": {
        "cwe": "CWE-502",
        "owasp_llm": "LLM03:2025 Supply Chain",
        "mitre_atlas": "AML.T0010",
        "remediation": (
            "Prefer safetensors over raw pickle files for distribution. If pickle is unavoidable, "
            "verify strict cryptographic provenance and load only in an isolated sandbox."
        ),
    },
    "KVC-PY-001": {
        "cwe": "CWE-94",
        "owasp_llm": "LLM03:2025 Supply Chain",
        "mitre_atlas": "AML.T0010",
        "remediation": (
            "Do not enable trust_remote_code=True until custom Python modules are reviewed "
            "and pinned to a verified commit hash."
        ),
    },
    "KVC-PY-002": {
        "cwe": "CWE-200",
        "owasp_llm": "LLM03:2025 Supply Chain",
        "mitre_atlas": "AML.T0010",
        "remediation": (
            "Remove outbound network, subprocess, or environment-secret access from model "
            "loading code; model definitions should remain pure tensor computation."
        ),
    },
    "KVC-TPL-001": {
        "cwe": "CWE-1336",
        "owasp_llm": "LLM01:2025 Prompt Injection",
        "mitre_atlas": "AML.T0051",
        "remediation": (
            "Sanitize tokenizer chat_template Jinja2 strings using an immutable sandboxed "
            "environment and reject attribute/class traversal tokens."
        ),
    },
    "KVC-ST-001": {
        "cwe": "CWE-20",
        "owasp_llm": "LLM03:2025 Supply Chain",
        "mitre_atlas": "AML.T0010",
        "remediation": (
            "Reject malformed safetensors files; verify header length, JSON schema, and "
            "tensor byte-offset bounds match the actual file size."
        ),
    },
    "KVC-ONNX-001": {
        "cwe": "CWE-22",
        "owasp_llm": "LLM03:2025 Supply Chain",
        "mitre_atlas": "AML.T0010",
        "remediation": (
            "Strip external data paths escaping the model directory and audit custom ONNX "
            "operator domains before inference."
        ),
    },
    "KVC-KER-001": {
        "cwe": "CWE-94",
        "owasp_llm": "LLM03:2025 Supply Chain",
        "mitre_atlas": "AML.T0010",
        "remediation": (
            "Replace Keras Lambda/custom executable layers with standard declarative layers "
            "and re-save with safe serialization."
        ),
    },
    "KVC-WGT-001": {
        "cwe": "CWE-506",
        "owasp_llm": "LLM04:2025 Data and Model Poisoning",
        "mitre_atlas": "AML.T0018",
        "remediation": (
            "Run Stage 3 dynamic backdoor/trigger verification inside an isolated GPU worker "
            "before approving this checkpoint for deployment."
        ),
    },
    "KVC-WGT-002": {
        "cwe": "CWE-506",
        "owasp_llm": "LLM04:2025 Data and Model Poisoning",
        "mitre_atlas": "AML.T0018",
        "remediation": (
            "Inspect high-entropy or non-finite tensors for steganographic payloads, corrupted "
            "shards, or unverified LoRA merges."
        ),
    },
    "KVC-TRG-001": {
        "cwe": "CWE-506",
        "owasp_llm": "LLM04:2025 Data and Model Poisoning",
        "mitre_atlas": "AML.T0018",
        "remediation": (
            "Quarantine checkpoint; verify trigger reproduction across multiple clean inputs "
            "and re-train or prune suspicious neurons/heads from a clean base."
        ),
    },
    "KVC-MEM-001": {
        "cwe": "CWE-200",
        "owasp_llm": "LLM02:2025 Sensitive Information Disclosure",
        "mitre_atlas": "AML.T0024",
        "remediation": (
            "Deduplicate/scrub training data, apply differential privacy or targeted unlearning, "
            "and avoid deploying checkpoints that emit verbatim sensitive records."
        ),
    },
}


def get_rule_meta(rule_id: str) -> dict[str, str]:
    return RULE_TAXONOMY.get(
        rule_id,
        {
            "cwe": "CWE-693",
            "owasp_llm": "LLM03:2025 Supply Chain",
            "mitre_atlas": "AML.T0010",
            "remediation": "Quarantine and manually inspect the model package before deployment.",
        },
    )
