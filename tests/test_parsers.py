"""Unit tests for file parsers (Task 14.2).

Tests each parser with fixture files and verifies metadata extraction.
"""

import os
import tempfile

import pytest

import importlib
import os
import sys
import types

# ---------------------------------------------------------------------------
# Bootstrap: register a lightweight ``app`` package stub so that importing
# ``app.models`` and ``app.parsers`` does NOT trigger the real
# ``app/__init__.py`` (which pulls in fastapi, sentence-transformers, etc.).
# ---------------------------------------------------------------------------
_app_dir = os.path.join(os.path.dirname(__file__), os.pardir, "app")
_app_dir = os.path.abspath(_app_dir)

_stub = types.ModuleType("app")
_stub.__path__ = [_app_dir]
_stub.__package__ = "app"
sys.modules["app"] = _stub

from app.models import FileType  # noqa: E402
from app.parsers import (  # noqa: E402
    GenericTextParser,
    MarkdownParser,
    SourceCodeParser,
    StructuredDataParser,
    XmlConfigParser,
    read_file_content,
    select_parser,
)

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")


# ---------------------------------------------------------------------------
# 1. SourceCodeParser – Sample.java
# ---------------------------------------------------------------------------

class TestSourceCodeParserJava:
    """Test SourceCodeParser with the Sample.java fixture."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.parser = SourceCodeParser()
        self.java_path = os.path.join(FIXTURES_DIR, "Sample.java")
        self.doc = self.parser.parse(self.java_path)

    def test_file_type_is_java(self):
        assert self.doc.file_type is FileType.JAVA

    def test_language_is_java(self):
        assert self.doc.language == "Java"

    def test_package_name(self):
        assert self.doc.metadata["package"] == "com.example.service"

    def test_class_names_contains_user_service(self):
        assert "UserService" in self.doc.metadata["class_names"]

    def test_imports_contain_list_and_optional(self):
        imports = self.doc.metadata["imports"]
        assert "java.util.List" in imports
        assert "java.util.Optional" in imports

    def test_function_names_contain_methods(self):
        fn_names = self.doc.metadata["function_names"]
        assert "findById" in fn_names
        assert "findAll" in fn_names
        assert "create" in fn_names
        assert "delete" in fn_names


# ---------------------------------------------------------------------------
# 2. SourceCodeParser – sample.py
# ---------------------------------------------------------------------------

class TestSourceCodeParserPython:
    """Test SourceCodeParser with the sample.py fixture."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.parser = SourceCodeParser()
        self.py_path = os.path.join(FIXTURES_DIR, "sample.py")
        self.doc = self.parser.parse(self.py_path)

    def test_file_type_is_python(self):
        assert self.doc.file_type is FileType.PYTHON

    def test_class_names_contains_item(self):
        assert "Item" in self.doc.metadata["class_names"]

    def test_function_names(self):
        fn_names = self.doc.metadata["function_names"]
        assert "calculate_discount" in fn_names
        assert "format_currency" in fn_names
        # total_value is an indented method inside the Item class;
        # the Python regex captures top-level defs only, so it appears
        # in function_names only if the regex matches indented defs.
        # Verify at least the two module-level functions are found.
        assert len(fn_names) >= 2


# ---------------------------------------------------------------------------
# 3. XmlConfigParser – config.xml
# ---------------------------------------------------------------------------

class TestXmlConfigParser:
    """Test XmlConfigParser with the config.xml fixture."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.parser = XmlConfigParser()
        self.xml_path = os.path.join(FIXTURES_DIR, "config.xml")
        self.doc = self.parser.parse(self.xml_path)

    def test_file_type_is_xml(self):
        assert self.doc.file_type is FileType.XML

    def test_root_element_is_beans(self):
        assert self.doc.metadata["root_element"] == "beans"

    def test_child_elements_contain_bean(self):
        assert "bean" in self.doc.metadata["child_elements"]


# ---------------------------------------------------------------------------
# 4. StructuredDataParser – app.properties
# ---------------------------------------------------------------------------

class TestStructuredDataParserProperties:
    """Test StructuredDataParser with the app.properties fixture."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.parser = StructuredDataParser()
        self.props_path = os.path.join(FIXTURES_DIR, "app.properties")
        self.doc = self.parser.parse(self.props_path)

    def test_file_type_is_properties(self):
        assert self.doc.file_type is FileType.PROPERTIES

    def test_metadata_keys(self):
        keys = self.doc.metadata["keys"]
        assert "app.name" in keys
        assert "app.version" in keys
        assert "app.port" in keys
        assert "db.host" in keys
        assert "log.level" in keys


# ---------------------------------------------------------------------------
# 5. MarkdownParser – README.md
# ---------------------------------------------------------------------------

class TestMarkdownParser:
    """Test MarkdownParser with the README.md fixture."""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.parser = MarkdownParser()
        self.md_path = os.path.join(FIXTURES_DIR, "README.md")
        self.doc = self.parser.parse(self.md_path)

    def test_file_type_is_markdown(self):
        assert self.doc.file_type is FileType.MARKDOWN

    def test_headings_present(self):
        heading_texts = [h["text"] for h in self.doc.metadata["headings"]]
        assert "Sample Project" in heading_texts
        assert "Overview" in heading_texts
        assert "Getting Started" in heading_texts
        assert "Architecture" in heading_texts
        assert "Contributing" in heading_texts

    def test_title_is_sample_project(self):
        assert self.doc.metadata["title"] == "Sample Project"


# ---------------------------------------------------------------------------
# 6. select_parser – returns correct parser type
# ---------------------------------------------------------------------------

class TestSelectParser:
    """Test that select_parser returns the correct parser type for various extensions."""

    def test_java_returns_source_code_parser(self):
        assert isinstance(select_parser("Foo.java"), SourceCodeParser)

    def test_xml_returns_xml_config_parser(self):
        assert isinstance(select_parser("config.xml"), XmlConfigParser)

    def test_properties_returns_structured_data_parser(self):
        assert isinstance(select_parser("app.properties"), StructuredDataParser)

    def test_md_returns_markdown_parser(self):
        assert isinstance(select_parser("README.md"), MarkdownParser)

    def test_py_returns_source_code_parser(self):
        assert isinstance(select_parser("main.py"), SourceCodeParser)

    def test_unknown_returns_generic_text_parser(self):
        assert isinstance(select_parser("data.unknown"), GenericTextParser)


# ---------------------------------------------------------------------------
# 7. GenericTextParser
# ---------------------------------------------------------------------------

class TestGenericTextParser:
    """Test GenericTextParser can parse any text file and extracts line_count."""

    def test_can_parse_any_file(self):
        parser = GenericTextParser()
        assert parser.can_parse("anything.xyz") is True

    def test_metadata_contains_line_count(self, tmp_path):
        test_file = tmp_path / "test.txt"
        test_file.write_text("line1\nline2\nline3\n", encoding="utf-8")
        parser = GenericTextParser()
        doc = parser.parse(str(test_file))
        assert "line_count" in doc.metadata
        assert doc.metadata["line_count"] == 4  # 3 newlines + trailing


# ---------------------------------------------------------------------------
# 8. read_file_content – encoding handling
# ---------------------------------------------------------------------------

class TestReadFileContent:
    """Test read_file_content with different encodings."""

    def test_utf8_file(self, tmp_path):
        f = tmp_path / "utf8.txt"
        f.write_text("Hello, world! \u00e9\u00e8\u00ea", encoding="utf-8")
        content = read_file_content(str(f))
        assert "Hello, world!" in content
        assert "\u00e9" in content

    def test_latin1_file(self, tmp_path):
        f = tmp_path / "latin1.txt"
        # Write raw Latin-1 bytes that are NOT valid UTF-8
        f.write_bytes(b"caf\xe9 cr\xe8me")
        content = read_file_content(str(f))
        assert "caf" in content
        assert "cr" in content
