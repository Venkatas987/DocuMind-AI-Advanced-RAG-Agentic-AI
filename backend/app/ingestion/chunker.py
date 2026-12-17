from dataclasses import dataclass

from app.models.schemas import BoundingBox, DocumentChunk, ElementType


@dataclass
class ExtractedElement:
    """Intermediate multimodal element emitted by Docling/OCR parsers prior to chunking."""

    page_number: int
    element_type: ElementType
    content: str
    section: str = ""
    markdown_table: str | None = None
    chart_summary: str | None = None
    bbox: BoundingBox | None = None
    metadata: dict | None = None


def chunk_extracted_elements(
    elements: list[ExtractedElement],
    doc_id: str,
    doc_name: str,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Convert structured multimodal elements into retrieval-ready DocumentChunk objects."""
    chunks: list[DocumentChunk] = []
    chunk_counter = 0

    # Group consecutive text/ocr elements on the same page & section up to chunk_size
    buffer_text: list[str] = []
    buffer_page: int | None = None
    buffer_section = ""
    buffer_type: ElementType = "text"
    buffer_bbox: BoundingBox | None = None

    def flush_text_buffer() -> None:
        nonlocal chunk_counter, buffer_text, buffer_page, buffer_section, buffer_type, buffer_bbox
        if not buffer_text or buffer_page is None:
            buffer_text = []
            buffer_page = None
            buffer_bbox = None
            return

        joined = "\n\n".join(buffer_text).strip()
        for piece in _split_with_overlap(joined, chunk_size=chunk_size, overlap=chunk_overlap):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}_p{buffer_page}_c{chunk_counter}",
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page_number=buffer_page,
                    chunk_index=chunk_counter,
                    element_type=buffer_type,
                    section=buffer_section,
                    content=piece,
                    bbox=buffer_bbox,
                    token_estimate=max(1, len(piece) // 4),
                )
            )
            chunk_counter += 1

        buffer_text = []
        buffer_page = None
        buffer_section = ""
        buffer_bbox = None

    for elem in elements:
        text = elem.content.strip()
        if not text:
            continue

        if elem.element_type == "table":
            flush_text_buffer()
            table_text = text
            if elem.section and not table_text.startswith(f"[Table: {elem.section}]"):
                table_text = f"[Table: {elem.section}]\n{table_text}"
            for table_piece in _split_markdown_table(table_text, max_chars=max(chunk_size, 1400)):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_id}_p{elem.page_number}_c{chunk_counter}",
                        doc_id=doc_id,
                        doc_name=doc_name,
                        page_number=elem.page_number,
                        chunk_index=chunk_counter,
                        element_type="table",
                        section=elem.section,
                        content=table_piece,
                        markdown_table=elem.markdown_table or table_piece,
                        bbox=elem.bbox,
                        token_estimate=max(1, len(table_piece) // 4),
                        metadata=elem.metadata or {},
                    )
                )
                chunk_counter += 1
            continue

        if elem.element_type == "chart":
            flush_text_buffer()
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}_p{elem.page_number}_c{chunk_counter}",
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page_number=elem.page_number,
                    chunk_index=chunk_counter,
                    element_type="chart",
                    section=elem.section,
                    content=text,
                    chart_summary=elem.chart_summary or text,
                    bbox=elem.bbox,
                    token_estimate=max(1, len(text) // 4),
                    metadata=elem.metadata or {},
                )
            )
            chunk_counter += 1
            continue

        # Text or OCR block: coalesce small paragraphs on same page & section
        current_len = sum(len(part) for part in buffer_text)
        same_group = (
            buffer_page == elem.page_number
            and buffer_section == elem.section
            and buffer_type == elem.element_type
            and current_len + len(text) <= chunk_size
        )
        if not same_group and buffer_text:
            flush_text_buffer()

        if buffer_page is None:
            buffer_page = elem.page_number
            buffer_section = elem.section
            buffer_type = elem.element_type
            buffer_bbox = elem.bbox
        else:
            buffer_bbox = _merge_bboxes(buffer_bbox, elem.bbox)
        buffer_text.append(text)

    flush_text_buffer()
    return chunks


def _split_with_overlap(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    pieces: list[str] = []
    start = 0
    step_floor = max(chunk_size // 3, 100)
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            # Prefer breaking on newline or sentence/space boundary
            split_at = text.rfind("\n", start + step_floor, end)
            if split_at == -1:
                split_at = text.rfind(". ", start + step_floor, end)
                if split_at != -1:
                    split_at += 1
            if split_at == -1:
                split_at = text.rfind(" ", start + step_floor, end)
            if split_at > start:
                end = split_at

        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + step_floor)
    return pieces


def _split_markdown_table(table_md: str, max_chars: int) -> list[str]:
    if len(table_md) <= max_chars:
        return [table_md]

    lines = [line for line in table_md.splitlines() if line.strip()]
    if len(lines) <= 3:
        return [table_md]

    header = "\n".join(lines[:2])
    body = lines[2:]
    pieces: list[str] = []
    current_rows: list[str] = [header]
    current_len = len(header)

    for row in body:
        if current_len + len(row) + 1 > max_chars and len(current_rows) > 1:
            pieces.append("\n".join(current_rows))
            current_rows = [header, row]
            current_len = len(header) + len(row) + 1
        else:
            current_rows.append(row)
            current_len += len(row) + 1

    if len(current_rows) > 1:
        pieces.append("\n".join(current_rows))
    return pieces or [table_md]


def _merge_bboxes(a: BoundingBox | None, b: BoundingBox | None) -> BoundingBox | None:
    if a is None:
        return b
    if b is None:
        return a
    return BoundingBox(
        left=min(a.left, b.left),
        top=min(a.top, b.top),
        right=max(a.right, b.right),
        bottom=max(a.bottom, b.bottom),
    )
