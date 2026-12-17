from pathlib import Path
from textwrap import wrap

import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont, ImageSequence

from app.models.schemas import PageSummary
from app.storage.manifest import DocumentStore

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


def render_document_pages(
    source_path: Path,
    doc_id: str,
    store: DocumentStore,
    scale: float = 2.0,
) -> list[PageSummary]:
    """Render every page of an input file to PNG images and return page summaries."""
    ext = source_path.suffix.lower()
    if ext == ".pdf":
        return _render_pdf_pages(source_path, doc_id, store, scale=scale)
    if ext in IMAGE_EXTENSIONS:
        return _render_image_pages(source_path, doc_id, store)
    return _render_text_preview_pages(source_path, doc_id, store)


def _render_pdf_pages(
    source_path: Path,
    doc_id: str,
    store: DocumentStore,
    scale: float = 2.0,
) -> list[PageSummary]:
    pages: list[PageSummary] = []
    pdf = pdfium.PdfDocument(str(source_path))
    try:
        for idx in range(len(pdf)):
            page_num = idx + 1
            page = pdf[idx]
            try:
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil()
            finally:
                page.close()

            out_path = store.page_image_path(doc_id, page_num)
            pil_img.save(out_path, format="PNG")
            pages.append(
                PageSummary(
                    page_number=page_num,
                    width=pil_img.width,
                    height=pil_img.height,
                    image_url=f"/api/documents/{doc_id}/pages/{page_num}/image",
                )
            )
    finally:
        pdf.close()
    return pages


def _render_image_pages(
    source_path: Path,
    doc_id: str,
    store: DocumentStore,
) -> list[PageSummary]:
    pages: list[PageSummary] = []
    with Image.open(source_path) as img:
        for idx, frame in enumerate(ImageSequence.Iterator(img), start=1):
            rgb = frame.convert("RGB")
            out_path = store.page_image_path(doc_id, idx)
            rgb.save(out_path, format="PNG")
            pages.append(
                PageSummary(
                    page_number=idx,
                    width=rgb.width,
                    height=rgb.height,
                    image_url=f"/api/documents/{doc_id}/pages/{idx}/image",
                    has_ocr=True,
                )
            )
    return pages


def _extract_docx_preview_text(source_path: Path) -> str:
    """Extract readable paragraph text from a .docx ZIP archive for page previews."""
    import xml.etree.ElementTree as ET
    import zipfile

    with zipfile.ZipFile(source_path) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for para in root.iter():
        if para.tag.endswith("}p"):
            runs = [node.text for node in para.iter() if node.tag.endswith("}t") and node.text]
            if runs:
                paragraphs.append("".join(runs))
    return "\n".join(paragraphs)


def _render_text_preview_pages(
    source_path: Path,
    doc_id: str,
    store: DocumentStore,
    chars_per_page: int = 2400,
) -> list[PageSummary]:
    """Generate clean rasterized page previews for non-PDF text/markup/DOCX files."""
    try:
        if source_path.suffix.lower() == ".docx":
            raw_text = _extract_docx_preview_text(source_path) or f"Document: {source_path.name}"
        else:
            raw_text = source_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        raw_text = f"Document: {source_path.name}"

    segments = [
        raw_text[i : i + chars_per_page]
        for i in range(0, max(len(raw_text), 1), chars_per_page)
    ]
    pages: list[PageSummary] = []
    width, height = 1020, 1320
    font = ImageFont.load_default()

    for page_num, segment in enumerate(segments, start=1):
        img = Image.new("RGB", (width, height), color=(250, 250, 252))
        draw = ImageDraw.Draw(img)
        draw.rectangle([(36, 36), (width - 36, height - 36)], outline=(220, 224, 232), width=2)
        draw.text((56, 52), f"{source_path.name} — Page {page_num}", fill=(30, 41, 59), font=font)
        draw.line([(56, 78), (width - 56, 78)], fill=(226, 232, 240), width=1)

        y = 96
        for raw_line in segment.splitlines():
            wrapped = wrap(raw_line, width=110) or [""]
            for line in wrapped:
                if y > height - 60:
                    break
                draw.text((56, y), line, fill=(51, 65, 85), font=font)
                y += 18
            if y > height - 60:
                break

        out_path = store.page_image_path(doc_id, page_num)
        img.save(out_path, format="PNG")
        pages.append(
            PageSummary(
                page_number=page_num,
                width=width,
                height=height,
                image_url=f"/api/documents/{doc_id}/pages/{page_num}/image",
            )
        )
    return pages
