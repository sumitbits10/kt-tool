"""File parsers for the KT & Debug Assistant.

Implements Tasks 3.1–3.6:
  3.1 – FileParser base class + EXTENSION_MAP
  3.2 – SourceCodeParser (regex-based extraction)
  3.3 – XmlConfigParser, StructuredDataParser, WebTemplateParser
  3.4 – PdfParser, MarkdownParser, GenericTextParser
  3.5 – select_parser(file_path)
  3.6 – Encoding handling (UTF-8 → Latin-1 fallback)
"""

from __future__ import annotations

import configparser
import io
import json
import logging
import os
import re
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from pathlib import Path

from app.models import FileType, ParsedDocument

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Task 3.6 – Encoding helper
# ---------------------------------------------------------------------------


def read_file_content(file_path: str) -> str:
    """Read a text file trying UTF-8 first, falling back to Latin-1."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        logger.debug("UTF-8 failed for %s, falling back to Latin-1", file_path)
        with open(file_path, "r", encoding="latin-1") as f:
            return f.read()


# ---------------------------------------------------------------------------
# Task 3.1 – FileParser base class & EXTENSION_MAP
# ---------------------------------------------------------------------------

EXTENSION_MAP: dict[str, FileType] = {
    # Source code
    ".java": FileType.JAVA,
    ".py": FileType.PYTHON,
    ".pyw": FileType.PYTHON,
    ".js": FileType.JAVASCRIPT,
    ".jsx": FileType.JAVASCRIPT,
    ".mjs": FileType.JAVASCRIPT,
    ".ts": FileType.TYPESCRIPT,
    ".tsx": FileType.TYPESCRIPT,
    ".cs": FileType.CSHARP,
    ".go": FileType.GO,
    ".rs": FileType.RUST,
    ".c": FileType.CPP,
    ".h": FileType.CPP,
    ".cpp": FileType.CPP,
    ".hpp": FileType.CPP,
    ".cc": FileType.CPP,
    ".cxx": FileType.CPP,
    ".rb": FileType.RUBY,
    ".php": FileType.PHP,
    ".kt": FileType.KOTLIN,
    ".kts": FileType.KOTLIN,
    ".swift": FileType.SWIFT,
    ".scala": FileType.SCALA,
    # Web / templates
    ".jsp": FileType.JSP,
    ".html": FileType.HTML,
    ".htm": FileType.HTML,
    ".css": FileType.CSS,
    # Config / data
    ".xml": FileType.XML,
    ".xsl": FileType.XML,
    ".xslt": FileType.XML,
    ".xsd": FileType.XML,
    ".wsdl": FileType.XML,
    ".csproj": FileType.XML,
    ".pom": FileType.XML,
    ".json": FileType.JSON,
    ".yaml": FileType.YAML,
    ".yml": FileType.YAML,
    ".toml": FileType.TOML,
    ".properties": FileType.PROPERTIES,
    ".env": FileType.ENV,
    ".ini": FileType.INI,
    ".cfg": FileType.INI,
    ".conf": FileType.INI,
    # Build / infra
    ".sh": FileType.SHELL,
    ".bash": FileType.SHELL,
    ".bat": FileType.SHELL,
    ".ps1": FileType.SHELL,
    # Docs
    ".pdf": FileType.PDF,
    ".md": FileType.MARKDOWN,
    ".markdown": FileType.MARKDOWN,
    ".txt": FileType.TEXT,
    ".rst": FileType.TEXT,
    ".log": FileType.TEXT,
}

# Special filenames (no extension or specific name)
FILENAME_MAP: dict[str, FileType] = {
    "dockerfile": FileType.DOCKERFILE,
    "makefile": FileType.MAKEFILE,
    "gnumakefile": FileType.MAKEFILE,
    ".env": FileType.ENV,
}


def _file_type_from_path(file_path: str) -> FileType:
    """Determine FileType from a file path using extension and filename."""
    name = Path(file_path).name.lower()
    if name in FILENAME_MAP:
        return FILENAME_MAP[name]
    ext = Path(file_path).suffix.lower()
    return EXTENSION_MAP.get(ext, FileType.TEXT)


class FileParser(ABC):
    """Abstract base class for all file parsers."""

    @abstractmethod
    def can_parse(self, file_path: str) -> bool:
        """Return True if this parser can handle the given file."""
        ...

    @abstractmethod
    def parse(self, file_path: str) -> ParsedDocument:
        """Parse the file and return a ParsedDocument."""
        ...


# ---------------------------------------------------------------------------
# Task 3.2 – SourceCodeParser
# ---------------------------------------------------------------------------

# Per-language regex patterns for extracting structural elements.
# Each entry: (language_name, class_pattern, function_pattern, import_pattern, package_pattern)

_LANG_PATTERNS: dict[FileType, dict] = {
    FileType.JAVA: {
        "language": "Java",
        "class": re.compile(
            r"(?:public\s+|private\s+|protected\s+)?(?:abstract\s+|final\s+)?(?:class|interface|enum)\s+(\w+)"
        ),
        "function": re.compile(
            r"(?:public|private|protected)\s+(?:static\s+)?(?:final\s+)?(?:synchronized\s+)?"
            r"(?:[\w<>\[\],\s]+?)\s+(\w+)\s*\("
        ),
        "import": re.compile(r"^import\s+([\w.*]+);", re.MULTILINE),
        "package": re.compile(r"^package\s+([\w.]+);", re.MULTILINE),
    },
    FileType.PYTHON: {
        "language": "Python",
        "class": re.compile(r"^class\s+(\w+)", re.MULTILINE),
        "function": re.compile(r"^(?:async\s+)?def\s+(\w+)\s*\(", re.MULTILINE),
        "import": re.compile(
            r"^(?:from\s+([\w.]+)\s+import\s+[\w., *]+|import\s+([\w., ]+))",
            re.MULTILINE,
        ),
        "package": None,
    },
    FileType.JAVASCRIPT: {
        "language": "JavaScript",
        "class": re.compile(r"\bclass\s+(\w+)"),
        "function": re.compile(
            r"(?:(?:async\s+)?function\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\()"
        ),
        "import": re.compile(
            r"(?:import\s+.*?from\s+['\"]([^'\"]+)['\"]|require\s*\(\s*['\"]([^'\"]+)['\"]\s*\))"
        ),
        "package": None,
    },
    FileType.TYPESCRIPT: {
        "language": "TypeScript",
        "class": re.compile(r"\bclass\s+(\w+)"),
        "function": re.compile(
            r"(?:(?:async\s+)?function\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\()"
        ),
        "import": re.compile(r"import\s+.*?from\s+['\"]([^'\"]+)['\"]"),
        "package": None,
    },
    FileType.CSHARP: {
        "language": "C#",
        "class": re.compile(
            r"(?:public|private|protected|internal)?\s*(?:abstract\s+|sealed\s+|static\s+)?"
            r"(?:class|interface|struct|enum)\s+(\w+)"
        ),
        "function": re.compile(
            r"(?:public|private|protected|internal)\s+(?:static\s+)?(?:async\s+)?(?:virtual\s+)?"
            r"(?:override\s+)?(?:[\w<>\[\]?,\s]+?)\s+(\w+)\s*\("
        ),
        "import": re.compile(r"^using\s+([\w.]+);", re.MULTILINE),
        "package": re.compile(r"^namespace\s+([\w.]+)", re.MULTILINE),
    },
    FileType.GO: {
        "language": "Go",
        "class": re.compile(r"^type\s+(\w+)\s+struct\b", re.MULTILINE),
        "function": re.compile(r"^func\s+(?:\(\w+\s+\*?\w+\)\s+)?(\w+)\s*\(", re.MULTILINE),
        "import": re.compile(r'"([\w./\-]+)"'),
        "package": re.compile(r"^package\s+(\w+)", re.MULTILINE),
    },
    FileType.RUST: {
        "language": "Rust",
        "class": re.compile(r"(?:pub\s+)?(?:struct|enum|trait)\s+(\w+)"),
        "function": re.compile(r"(?:pub\s+)?(?:async\s+)?fn\s+(\w+)\s*[<(]"),
        "import": re.compile(r"^use\s+([\w:]+)", re.MULTILINE),
        "package": re.compile(r"^mod\s+(\w+)", re.MULTILINE),
    },
    FileType.CPP: {
        "language": "C/C++",
        "class": re.compile(r"\b(?:class|struct)\s+(\w+)"),
        "function": re.compile(
            r"(?:[\w:*&<>\s]+?)\s+(\w+)\s*\([^)]*\)\s*(?:const\s*)?(?:override\s*)?(?:noexcept\s*)?\{"
        ),
        "import": re.compile(r'^#include\s+[<"]([^>"]+)[>"]', re.MULTILINE),
        "package": re.compile(r"^namespace\s+(\w+)", re.MULTILINE),
    },
    FileType.RUBY: {
        "language": "Ruby",
        "class": re.compile(r"^\s*class\s+(\w+)", re.MULTILINE),
        "function": re.compile(r"^\s*def\s+(\w+)", re.MULTILINE),
        "import": re.compile(r"^require\s+['\"]([^'\"]+)['\"]", re.MULTILINE),
        "package": re.compile(r"^module\s+(\w+)", re.MULTILINE),
    },
    FileType.PHP: {
        "language": "PHP",
        "class": re.compile(r"\b(?:class|interface|trait)\s+(\w+)"),
        "function": re.compile(r"\bfunction\s+(\w+)\s*\("),
        "import": re.compile(r"^use\s+([\w\\]+);", re.MULTILINE),
        "package": re.compile(r"^namespace\s+([\w\\]+);", re.MULTILINE),
    },
    FileType.KOTLIN: {
        "language": "Kotlin",
        "class": re.compile(
            r"(?:data\s+|sealed\s+|abstract\s+|open\s+)?class\s+(\w+)"
        ),
        "function": re.compile(r"\bfun\s+(\w+)\s*[<(]"),
        "import": re.compile(r"^import\s+([\w.]+)", re.MULTILINE),
        "package": re.compile(r"^package\s+([\w.]+)", re.MULTILINE),
    },
    FileType.SWIFT: {
        "language": "Swift",
        "class": re.compile(r"\b(?:class|struct|enum|protocol)\s+(\w+)"),
        "function": re.compile(r"\bfunc\s+(\w+)\s*[<(]"),
        "import": re.compile(r"^import\s+(\w+)", re.MULTILINE),
        "package": None,
    },
    FileType.SCALA: {
        "language": "Scala",
        "class": re.compile(
            r"(?:case\s+)?(?:class|object|trait)\s+(\w+)"
        ),
        "function": re.compile(r"\bdef\s+(\w+)\s*[\[(]"),
        "import": re.compile(r"^import\s+([\w.{}, ]+)", re.MULTILINE),
        "package": re.compile(r"^package\s+([\w.]+)", re.MULTILINE),
    },
}

# FileTypes that SourceCodeParser handles
_SOURCE_CODE_TYPES: set[FileType] = set(_LANG_PATTERNS.keys())


class SourceCodeParser(FileParser):
    """Regex-based source code parser supporting multiple languages."""

    def can_parse(self, file_path: str) -> bool:
        return _file_type_from_path(file_path) in _SOURCE_CODE_TYPES

    def parse(self, file_path: str) -> ParsedDocument:
        file_type = _file_type_from_path(file_path)
        patterns = _LANG_PATTERNS[file_type]
        content = read_file_content(file_path)

        # Extract structural elements
        class_names: list[str] = []
        if patterns["class"]:
            class_names = patterns["class"].findall(content)

        function_names: list[str] = []
        if patterns["function"]:
            matches = patterns["function"].findall(content)
            for m in matches:
                if isinstance(m, tuple):
                    # Pick the first non-empty group
                    name = next((g for g in m if g), "")
                    if name:
                        function_names.append(name)
                elif m:
                    function_names.append(m)

        imports: list[str] = []
        if patterns["import"]:
            matches = patterns["import"].findall(content)
            for m in matches:
                if isinstance(m, tuple):
                    imp = next((g for g in m if g), "")
                    if imp:
                        imports.append(imp)
                elif m:
                    imports.append(m)

        package = ""
        if patterns.get("package"):
            pkg_match = patterns["package"].search(content)
            if pkg_match:
                package = pkg_match.group(1)

        metadata = {
            "package": package,
            "class_names": class_names,
            "function_names": function_names,
            "imports": imports,
        }

        return ParsedDocument(
            file_path=file_path,
            file_type=file_type,
            content=content,
            language=patterns["language"],
            metadata=metadata,
        )


# ---------------------------------------------------------------------------
# Task 3.3 – XmlConfigParser, StructuredDataParser, WebTemplateParser
# ---------------------------------------------------------------------------

_XML_TYPES: set[FileType] = {FileType.XML}
_STRUCTURED_DATA_TYPES: set[FileType] = {
    FileType.JSON,
    FileType.YAML,
    FileType.TOML,
    FileType.PROPERTIES,
    FileType.ENV,
    FileType.INI,
}
_WEB_TEMPLATE_TYPES: set[FileType] = {FileType.JSP, FileType.HTML, FileType.CSS}


class XmlConfigParser(FileParser):
    """Parse XML configuration files, extracting root element and child structure."""

    def can_parse(self, file_path: str) -> bool:
        return _file_type_from_path(file_path) in _XML_TYPES

    def parse(self, file_path: str) -> ParsedDocument:
        content = read_file_content(file_path)
        metadata: dict = {}
        try:
            root = ET.fromstring(content)
            # Strip namespace prefix for readability
            tag = root.tag
            if "}" in tag:
                tag = tag.split("}", 1)[1]
            metadata["root_element"] = tag
            child_tags = []
            for child in root:
                ctag = child.tag
                if "}" in ctag:
                    ctag = ctag.split("}", 1)[1]
                child_tags.append(ctag)
            metadata["child_elements"] = child_tags
        except ET.ParseError as exc:
            logger.warning("XML parse error in %s: %s", file_path, exc)
            metadata["parse_error"] = str(exc)

        return ParsedDocument(
            file_path=file_path,
            file_type=FileType.XML,
            content=content,
            language="XML",
            metadata=metadata,
        )


class StructuredDataParser(FileParser):
    """Parse JSON, YAML, TOML, .properties, .env, and .ini files."""

    def can_parse(self, file_path: str) -> bool:
        return _file_type_from_path(file_path) in _STRUCTURED_DATA_TYPES

    def parse(self, file_path: str) -> ParsedDocument:
        file_type = _file_type_from_path(file_path)
        content = read_file_content(file_path)
        metadata: dict = {}

        if file_type == FileType.JSON:
            metadata = self._parse_json(content, file_path)
        elif file_type == FileType.YAML:
            metadata = self._parse_yaml(content, file_path)
        elif file_type == FileType.TOML:
            metadata = self._parse_toml(content, file_path)
        elif file_type in (FileType.PROPERTIES, FileType.ENV):
            metadata = self._parse_properties(content)
        elif file_type == FileType.INI:
            metadata = self._parse_ini(content, file_path)

        lang_map = {
            FileType.JSON: "JSON",
            FileType.YAML: "YAML",
            FileType.TOML: "TOML",
            FileType.PROPERTIES: "Properties",
            FileType.ENV: "Environment",
            FileType.INI: "INI",
        }

        return ParsedDocument(
            file_path=file_path,
            file_type=file_type,
            content=content,
            language=lang_map.get(file_type, ""),
            metadata=metadata,
        )

    # -- helpers --

    @staticmethod
    def _parse_json(content: str, file_path: str) -> dict:
        try:
            data = json.loads(content)
            keys = list(data.keys()) if isinstance(data, dict) else []
            return {"keys": keys, "type": "object" if isinstance(data, dict) else "array"}
        except json.JSONDecodeError as exc:
            logger.warning("JSON parse error in %s: %s", file_path, exc)
            return {"parse_error": str(exc)}

    @staticmethod
    def _parse_yaml(content: str, file_path: str) -> dict:
        try:
            import yaml

            data = yaml.safe_load(content)
            keys = list(data.keys()) if isinstance(data, dict) else []
            return {"keys": keys, "type": "object" if isinstance(data, dict) else type(data).__name__}
        except Exception as exc:
            logger.warning("YAML parse error in %s: %s", file_path, exc)
            return {"parse_error": str(exc)}

    @staticmethod
    def _parse_toml(content: str, file_path: str) -> dict:
        try:
            import toml

            data = toml.loads(content)
            sections = list(data.keys())
            return {"sections": sections}
        except Exception as exc:
            logger.warning("TOML parse error in %s: %s", file_path, exc)
            return {"parse_error": str(exc)}

    @staticmethod
    def _parse_properties(content: str) -> dict:
        """Parse .properties / .env style key=value files."""
        keys: list[str] = []
        for line in content.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue
            if "=" in line:
                keys.append(line.split("=", 1)[0].strip())
            elif ":" in line:
                keys.append(line.split(":", 1)[0].strip())
        return {"keys": keys}

    @staticmethod
    def _parse_ini(content: str, file_path: str) -> dict:
        """Parse .ini / .cfg files using configparser."""
        try:
            parser = configparser.ConfigParser()
            parser.read_string(content)
            sections = parser.sections()
            keys_by_section = {s: list(parser.options(s)) for s in sections}
            return {"sections": sections, "keys_by_section": keys_by_section}
        except configparser.Error as exc:
            logger.warning("INI parse error in %s: %s", file_path, exc)
            return {"parse_error": str(exc)}


class WebTemplateParser(FileParser):
    """Parse JSP, HTML, and CSS files, extracting basic structure."""

    def can_parse(self, file_path: str) -> bool:
        return _file_type_from_path(file_path) in _WEB_TEMPLATE_TYPES

    def parse(self, file_path: str) -> ParsedDocument:
        file_type = _file_type_from_path(file_path)
        content = read_file_content(file_path)
        metadata: dict = {}

        if file_type in (FileType.HTML, FileType.JSP):
            # Extract title
            title_match = re.search(r"<title>(.*?)</title>", content, re.IGNORECASE | re.DOTALL)
            if title_match:
                metadata["title"] = title_match.group(1).strip()
            # Extract form actions
            forms = re.findall(r'<form[^>]*action=["\']([^"\']*)["\']', content, re.IGNORECASE)
            if forms:
                metadata["form_actions"] = forms
            # Extract script/link references
            scripts = re.findall(r'<script[^>]*src=["\']([^"\']*)["\']', content, re.IGNORECASE)
            if scripts:
                metadata["scripts"] = scripts
            links = re.findall(r'<link[^>]*href=["\']([^"\']*)["\']', content, re.IGNORECASE)
            if links:
                metadata["stylesheets"] = links
        elif file_type == FileType.CSS:
            # Extract selectors
            selectors = re.findall(r"([.#]?[\w-]+)\s*\{", content)
            metadata["selectors"] = selectors[:50]  # cap to avoid huge lists

        lang_map = {FileType.JSP: "JSP", FileType.HTML: "HTML", FileType.CSS: "CSS"}

        return ParsedDocument(
            file_path=file_path,
            file_type=file_type,
            content=content,
            language=lang_map.get(file_type, ""),
            metadata=metadata,
        )


# ---------------------------------------------------------------------------
# Task 3.4 – PdfParser, MarkdownParser, GenericTextParser
# ---------------------------------------------------------------------------


class PdfParser(FileParser):
    """Extract text from PDF documents using PyMuPDF (fitz)."""

    def can_parse(self, file_path: str) -> bool:
        return _file_type_from_path(file_path) == FileType.PDF

    def parse(self, file_path: str) -> ParsedDocument:
        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.error("PyMuPDF (fitz) is not installed; cannot parse PDF: %s", file_path)
            return ParsedDocument(
                file_path=file_path,
                file_type=FileType.PDF,
                content="",
                language="PDF",
                metadata={"error": "PyMuPDF not installed"},
            )

        text_parts: list[str] = []
        metadata: dict = {}
        try:
            doc = fitz.open(file_path)
            metadata["page_count"] = len(doc)
            pdf_meta = doc.metadata
            if pdf_meta and pdf_meta.get("title"):
                metadata["title"] = pdf_meta["title"]
            for page in doc:
                text_parts.append(page.get_text())
            doc.close()
        except Exception as exc:
            logger.warning("PDF parse error in %s: %s", file_path, exc)
            metadata["parse_error"] = str(exc)

        content = "\n".join(text_parts)
        return ParsedDocument(
            file_path=file_path,
            file_type=FileType.PDF,
            content=content,
            language="PDF",
            metadata=metadata,
        )


class MarkdownParser(FileParser):
    """Parse markdown files, extracting heading structure."""

    def can_parse(self, file_path: str) -> bool:
        return _file_type_from_path(file_path) == FileType.MARKDOWN

    def parse(self, file_path: str) -> ParsedDocument:
        content = read_file_content(file_path)
        headings: list[dict[str, str | int]] = []
        for match in re.finditer(r"^(#{1,6})\s+(.+)$", content, re.MULTILINE):
            headings.append({
                "level": len(match.group(1)),
                "text": match.group(2).strip(),
            })
        metadata = {"headings": headings}
        if headings:
            metadata["title"] = headings[0]["text"]

        return ParsedDocument(
            file_path=file_path,
            file_type=FileType.MARKDOWN,
            content=content,
            language="Markdown",
            metadata=metadata,
        )


class GenericTextParser(FileParser):
    """Fallback parser – reads any text file with minimal metadata."""

    def can_parse(self, file_path: str) -> bool:
        # Always willing to try
        return True

    def parse(self, file_path: str) -> ParsedDocument:
        content = read_file_content(file_path)
        line_count = content.count("\n") + (1 if content else 0)
        file_type = _file_type_from_path(file_path)
        return ParsedDocument(
            file_path=file_path,
            file_type=file_type,
            content=content,
            language="",
            metadata={"line_count": line_count},
        )


# ---------------------------------------------------------------------------
# Task 3.5 – Parser selection
# ---------------------------------------------------------------------------

# Singleton parser instances
_source_code_parser = SourceCodeParser()
_xml_parser = XmlConfigParser()
_structured_data_parser = StructuredDataParser()
_web_template_parser = WebTemplateParser()
_pdf_parser = PdfParser()
_markdown_parser = MarkdownParser()
_generic_text_parser = GenericTextParser()


def select_parser(file_path: str) -> FileParser:
    """Return the most appropriate parser for the given file path.

    Falls back to GenericTextParser for unknown extensions.
    """
    file_type = _file_type_from_path(file_path)

    if file_type in _SOURCE_CODE_TYPES:
        return _source_code_parser
    if file_type in _XML_TYPES:
        return _xml_parser
    if file_type in _STRUCTURED_DATA_TYPES:
        return _structured_data_parser
    if file_type in _WEB_TEMPLATE_TYPES:
        return _web_template_parser
    if file_type == FileType.PDF:
        return _pdf_parser
    if file_type == FileType.MARKDOWN:
        return _markdown_parser

    # Fallback
    return _generic_text_parser
