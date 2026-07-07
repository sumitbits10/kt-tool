"""Unit tests for stack trace extraction (Task 14.4).

Tests Java, Python, JS, C#, Go, Rust patterns, generic error classes,
empty input, and mixed multi-language traces.
"""

import os
import sys
import types

import pytest

# ---------------------------------------------------------------------------
# Bootstrap: lightweight ``app`` package stub
# ---------------------------------------------------------------------------
_app_dir = os.path.join(os.path.dirname(__file__), os.pardir, "app")
_app_dir = os.path.abspath(_app_dir)

_stub = types.ModuleType("app")
_stub.__path__ = [_app_dir]
_stub.__package__ = "app"
sys.modules["app"] = _stub

from app.stack_trace import extract_stack_references  # noqa: E402


# ---------------------------------------------------------------------------
# Individual language patterns
# ---------------------------------------------------------------------------

class TestJavaStackTrace:
    def test_extracts_java_reference(self):
        text = "at com.example.Service.method(Service.java:42)"
        refs = extract_stack_references(text)
        java_refs = [r for r in refs if r["language"] == "java"]
        assert len(java_refs) == 1
        assert java_refs[0]["class_name"] == "Service"
        assert java_refs[0]["method_name"] == "method"
        assert java_refs[0]["file_name"] == "Service.java"
        assert java_refs[0]["line_number"] == 42


class TestPythonStackTrace:
    def test_extracts_python_reference(self):
        text = 'File "/app/service.py", line 42, in process_request'
        refs = extract_stack_references(text)
        py_refs = [r for r in refs if r["language"] == "python"]
        assert len(py_refs) == 1
        assert py_refs[0]["method_name"] == "process_request"
        assert py_refs[0]["file_name"] == "service.py"
        assert py_refs[0]["line_number"] == 42


class TestJavaScriptStackTrace:
    def test_extracts_js_reference(self):
        text = "at Router.handle (/app/routes/index.js:15:3)"
        refs = extract_stack_references(text)
        js_refs = [r for r in refs if r["language"] == "javascript"]
        assert len(js_refs) == 1
        assert js_refs[0]["method_name"] == "Router.handle"
        assert js_refs[0]["file_name"] == "index.js"
        assert js_refs[0]["line_number"] == 15


class TestCSharpStackTrace:
    def test_extracts_csharp_reference(self):
        text = "at Namespace.Class.Method() in /path/File.cs:line 42"
        refs = extract_stack_references(text)
        cs_refs = [r for r in refs if r["language"] == "csharp"]
        assert len(cs_refs) == 1
        assert cs_refs[0]["class_name"] == "Class"
        assert cs_refs[0]["method_name"] == "Method"
        assert cs_refs[0]["file_name"] == "File.cs"
        assert cs_refs[0]["line_number"] == 42


class TestGoStackTrace:
    def test_extracts_go_reference(self):
        text = "/app/main.go:42"
        refs = extract_stack_references(text)
        go_refs = [r for r in refs if r["language"] == "go"]
        assert len(go_refs) == 1
        assert go_refs[0]["file_name"] == "main.go"
        assert go_refs[0]["line_number"] == 42


class TestRustStackTrace:
    def test_extracts_rust_reference(self):
        text = "panicked at 'error', src/main.rs:42:5"
        refs = extract_stack_references(text)
        rust_refs = [r for r in refs if r["language"] == "rust"]
        assert len(rust_refs) == 1
        assert rust_refs[0]["file_name"] == "main.rs"
        assert rust_refs[0]["line_number"] == 42


# ---------------------------------------------------------------------------
# Generic error class extraction
# ---------------------------------------------------------------------------

class TestGenericErrorClass:
    def test_extracts_null_pointer_exception(self):
        text = "java.lang.NullPointerException: something went wrong"
        refs = extract_stack_references(text)
        class_names = [r["class_name"] for r in refs]
        assert "NullPointerException" in class_names

    def test_extracts_value_error(self):
        text = "ValueError: invalid literal for int()"
        refs = extract_stack_references(text)
        class_names = [r["class_name"] for r in refs]
        assert "ValueError" in class_names


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_input_returns_empty_list(self):
        assert extract_stack_references("") == []

    def test_no_stack_trace_returns_empty(self):
        text = "This is just a normal log message with no stack trace."
        assert extract_stack_references(text) == []


# ---------------------------------------------------------------------------
# Mixed multi-language traces
# ---------------------------------------------------------------------------

class TestMixedMultiLanguage:
    def test_extracts_from_mixed_trace(self):
        text = (
            "java.lang.NullPointerException\n"
            "    at com.example.Service.process(Service.java:100)\n"
            'File "/app/handler.py", line 55, in handle\n'
            "    at Router.handle (/app/routes/api.js:20:5)\n"
        )
        refs = extract_stack_references(text)
        languages = {r["language"] for r in refs}
        assert "java" in languages
        assert "python" in languages
        assert "javascript" in languages
        assert len(refs) >= 3
