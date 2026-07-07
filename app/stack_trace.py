"""Stack trace and error log extraction for multi-language support.

Extracts class/function and file references from stack traces and error logs.
Supports: Java, Python, JavaScript/Node.js, C#/.NET, Go, Rust, and generic patterns.
"""

import re


# --- Compiled regex patterns ---

# Java: at com.ahrs.portal.arch.auth.LoginController.doLogin(LoginController.java:142)
_JAVA_PATTERN = re.compile(r"at\s+([\w.]+)\.([\w]+)\(([\w.]+):(\d+)\)")

# Python: File "/app/service.py", line 42, in process_request
_PYTHON_PATTERN = re.compile(r'File "([^"]+)", line (\d+), in (\w+)')

# JavaScript/Node.js: at Router.handle (/app/routes/index.js:15:3)
_JS_PATTERN = re.compile(r"at\s+(?:([\w.]+)\s+)?\(([^:]+):(\d+):\d+\)")

# C#/.NET: at Namespace.Class.Method() in /path/File.cs:line 42
_CSHARP_PATTERN = re.compile(r"at\s+([\w.]+)\.([\w]+)\(.*?\)\s+in\s+([^:]+):line\s+(\d+)")

# Go: goroutine 1 [running]: main.handler(0xc0000b2000) /app/main.go:42
_GO_PATTERN = re.compile(r"([\w./]+\.go):(\d+)")

# Rust: thread 'main' panicked at 'message', src/main.rs:42:5
_RUST_PATTERN = re.compile(r"(?:panicked\s+at\s+.*?,\s*|^\s*)([\w./-]+\.rs):(\d+)", re.MULTILINE)

# Generic: match common error class names across languages
_GENERIC_CLASS_PATTERN = re.compile(r"\b([A-Z][a-zA-Z0-9]+(?:Exception|Error|Fault|Failure))\b")


def extract_stack_references(text: str) -> list[dict]:
    """Extract class/function and file references from stack traces and error logs.

    Supports: Java, Python, JavaScript/Node.js, C#/.NET, Go, Rust, and generic patterns.

    Args:
        text: Raw text that may contain a stack trace or error log.

    Returns:
        List of dicts with keys: class_name, method_name, file_name, line_number, language.
    """
    refs: list[dict] = []

    # Java
    for full_class, method, file_name, line_no in _JAVA_PATTERN.findall(text):
        refs.append({
            "class_name": full_class.split(".")[-1],
            "method_name": method,
            "file_name": file_name,
            "line_number": int(line_no),
            "language": "java",
        })

    # Python
    for file_path, line_no, func_name in _PYTHON_PATTERN.findall(text):
        refs.append({
            "class_name": "",
            "method_name": func_name,
            "file_name": file_path.split("/")[-1],
            "line_number": int(line_no),
            "language": "python",
        })

    # JavaScript / Node.js
    for func_name, file_path, line_no in _JS_PATTERN.findall(text):
        refs.append({
            "class_name": "",
            "method_name": func_name or "",
            "file_name": file_path.split("/")[-1],
            "line_number": int(line_no),
            "language": "javascript",
        })

    # C# / .NET
    for full_class, method, file_path, line_no in _CSHARP_PATTERN.findall(text):
        refs.append({
            "class_name": full_class.split(".")[-1],
            "method_name": method,
            "file_name": file_path.split("/")[-1].split("\\")[-1],
            "line_number": int(line_no),
            "language": "csharp",
        })

    # Go
    for file_path, line_no in _GO_PATTERN.findall(text):
        refs.append({
            "class_name": "",
            "method_name": "",
            "file_name": file_path.split("/")[-1],
            "line_number": int(line_no),
            "language": "go",
        })

    # Rust
    for file_path, line_no in _RUST_PATTERN.findall(text):
        refs.append({
            "class_name": "",
            "method_name": "",
            "file_name": file_path.split("/")[-1],
            "line_number": int(line_no),
            "language": "rust",
        })

    # Generic: match common error class names across languages
    for cls in set(_GENERIC_CLASS_PATTERN.findall(text)):
        if not any(r.get("class_name") == cls for r in refs):
            refs.append({
                "class_name": cls,
                "method_name": "",
                "file_name": "",
                "line_number": 0,
                "language": "unknown",
            })

    return refs
