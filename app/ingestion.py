"""Codebase ingestion pipeline orchestration.

Implements Tasks 11.1–11.5:
  11.1 – ingest_codebase function
  11.2 – File discovery (recursively find files matching extensions)
  11.3 – Ingestion loop with per-file error handling and 30s timeout
  11.4 – clear_existing logic (delete collection before ingesting)
  11.5 – Return IngestionResult with stats; assert processed + errors = total files
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError

from app.chunker import select_chunker
from app.embeddings import EmbeddingService
from app.models import Chunk, IngestionConfig, IngestionResult
from app.parsers import select_parser
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)

# Per-file processing timeout in seconds
_FILE_TIMEOUT_SECONDS = 30


# ---------------------------------------------------------------------------
# 11.2 – File discovery
# ---------------------------------------------------------------------------


def _discover_files(directory: str, extensions: list[str]) -> list[str]:
    """Recursively find all files in *directory* whose extension is in *extensions*.

    Extensions should include the leading dot (e.g. ".java", ".py").
    Returns a sorted list of absolute file paths.
    """
    discovered: list[str] = []
    ext_set = {ext.lower() for ext in extensions}

    for root, _dirs, files in os.walk(directory):
        for fname in files:
            _, ext = os.path.splitext(fname)
            if ext.lower() in ext_set:
                discovered.append(os.path.join(root, fname))

    discovered.sort()
    return discovered


# ---------------------------------------------------------------------------
# 11.3 – Single-file processing (called inside the timeout wrapper)
# ---------------------------------------------------------------------------


def _process_single_file(
    file_path: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_service: EmbeddingService,
    vector_store: VectorStore,
) -> int:
    """Parse, chunk, embed, and upsert a single file.

    Returns the number of chunks created.
    """
    parser = select_parser(file_path)
    doc = parser.parse(file_path)

    chunker = select_chunker(doc.file_type)
    # Apply configured chunk_size / overlap to the selected chunker
    if hasattr(chunker, "max_chunk_size"):
        chunker.max_chunk_size = chunk_size
    if hasattr(chunker, "overlap"):
        chunker.overlap = chunk_overlap

    chunks: list[Chunk] = chunker.chunk(doc)

    if not chunks:
        return 0

    texts = [c.content for c in chunks]
    embeddings = embedding_service.embed_texts(texts)
    vector_store.upsert(chunks, embeddings)

    return len(chunks)


# ---------------------------------------------------------------------------
# 11.1 / 11.3 / 11.4 / 11.5 – ingest_codebase
# ---------------------------------------------------------------------------


def ingest_codebase(
    config: IngestionConfig,
    embedding_service: EmbeddingService,
    vector_store: VectorStore,
) -> IngestionResult:
    """Run the full ingestion pipeline.

    1. Optionally clear existing data (11.4).
    2. Discover files in source_dir (and doc_dir if provided) (11.2).
    3. For each file: parse → chunk → embed → upsert, with per-file
       error handling and a 30-second timeout (11.3).
    4. Return an IngestionResult whose files_processed + len(errors)
       equals the total number of discovered files (11.5).
    """
    start_time = time.time()

    # 11.4 – clear existing collection when requested
    if config.clear_existing:
        logger.info("clear_existing is True – deleting existing collection")
        vector_store.delete_collection()

    # 11.2 – discover files
    files = _discover_files(config.source_dir, config.file_extensions)

    if config.doc_dir and os.path.isdir(config.doc_dir):
        doc_extensions = [".pdf", ".md", ".txt"]
        files += _discover_files(config.doc_dir, doc_extensions)

    total_files = len(files)
    logger.info("Discovered %d files for ingestion", total_files)

    files_processed = 0
    chunks_created = 0
    errors: list[str] = []

    # 11.3 – ingestion loop with per-file error handling and 30s timeout
    for file_path in files:
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    _process_single_file,
                    file_path,
                    config.chunk_size,
                    config.chunk_overlap,
                    embedding_service,
                    vector_store,
                )
                num_chunks = future.result(timeout=_FILE_TIMEOUT_SECONDS)

            files_processed += 1
            chunks_created += num_chunks
            logger.debug("Processed %s (%d chunks)", file_path, num_chunks)

        except FuturesTimeoutError:
            msg = f"{file_path}: Timed out after {_FILE_TIMEOUT_SECONDS}s"
            logger.warning(msg)
            errors.append(msg)

        except Exception as exc:
            msg = f"{file_path}: {exc}"
            logger.warning("Error processing file: %s", msg)
            errors.append(msg)

    # 11.5 – invariant: processed + errors == total discovered files
    assert files_processed + len(errors) == total_files, (
        f"Ingestion invariant violated: {files_processed} processed + "
        f"{len(errors)} errors != {total_files} total files"
    )

    duration = time.time() - start_time
    logger.info(
        "Ingestion complete: %d processed, %d chunks, %d errors in %.1fs",
        files_processed,
        chunks_created,
        len(errors),
        duration,
    )

    return IngestionResult(
        files_processed=files_processed,
        chunks_created=chunks_created,
        errors=errors,
        duration_seconds=round(duration, 2),
    )
