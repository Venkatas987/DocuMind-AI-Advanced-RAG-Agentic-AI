from pathlib import Path
from typing import Any

from app.config import Settings
from app.ingestion.chunker import ExtractedElement
from app.llm import LLMService
from app.models.schemas import BoundingBox
from app.storage.manifest import DocumentStore

SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".pptx",
    ".html",
    ".htm",
    ".md",
    ".txt",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".tif",
    ".tiff",
}

_CONVERTER_CACHE: dict[bool, Any] = {}
_RAPIDOCR_INSTANCE: Any = None


def _get_rapidocr():
    global _RAPIDOCR_INSTANCE
    if _RAPIDOCR_INSTANCE is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPIDOCR_INSTANCE = RapidOCR()
    return _RAPIDOCR_INSTANCE


def _run_rapidocr_on_image(image_path: Path) -> str:
    try:
        ocr = _get_rapidocr()
        result, _ = ocr(str(image_path))
        if not result:
            return ""
        lines = [item[1].strip() for item in result if len(item) >= 2 and item[1].strip()]
        return "\n".join(lines)
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning(
            "RapidOCR failed file=%s error_type=%s: %s", image_path.name, type(exc).__name__, exc
        )
        return ""


def _get_converter(ocr_enabled: bool) -> Any:
    if ocr_enabled in _CONVERTER_CACHE:
        return _CONVERTER_CACHE[ocr_enabled]

    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        RapidOcrOptions,
        TableFormerMode,
        TableStructureOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pdf_options = PdfPipelineOptions(
        do_ocr=ocr_enabled,
        do_table_structure=True,
        table_structure_options=TableStructureOptions(mode=TableFormerMode.FAST),
        generate_picture_images=True,
        images_scale=2.0,
    )
    if ocr_enabled:
        pdf_options.ocr_options = RapidOcrOptions()

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
        }
    )
    _CONVERTER_CACHE[ocr_enabled] = converter
    return converter


def _normalize_bbox(prov_item: Any, doc: Any) -> BoundingBox | None:
    bbox = getattr(prov_item, "bbox", None)
    page_no = getattr(prov_item, "page_no", None)
    if bbox is None or page_no is None:
        return None
    page_meta = doc.pages.get(page_no) if hasattr(doc, "pages") else None
    if page_meta is None or not getattr(page_meta, "size", None):
        return None
    pw = float(page_meta.size.width or 1.0)
    ph = float(page_meta.size.height or 1.0)
    if pw <= 0 or ph <= 0:
        return None

    origin = str(getattr(bbox, "coord_origin", "TOPLEFT")).upper()
    left = max(0.0, min(1.0, float(bbox.l) / pw))
    right = max(0.0, min(1.0, float(bbox.r) / pw))
    if "BOTTOM" in origin:
        top = max(0.0, min(1.0, 1.0 - (float(bbox.t) / ph)))
        bottom = max(0.0, min(1.0, 1.0 - (float(bbox.b) / ph)))
    else:
        top = max(0.0, min(1.0, float(bbox.t) / ph))
        bottom = max(0.0, min(1.0, float(bbox.b) / ph))

    if right <= left:
        right = min(1.0, left + 0.02)
    if bottom <= top:
        bottom = min(1.0, top + 0.02)

    return BoundingBox(
        left=round(left, 4),
        top=round(top, 4),
        right=round(right, 4),
        bottom=round(bottom, 4),
    )


def parse_multimodal_document(
    source_path: Path,
    doc_id: str,
    page_count: int,
    settings: Settings,
    store: DocumentStore,
    llm_service: LLMService,
) -> list[ExtractedElement]:
    """Parse PDF, DOCX, TXT, MD, or scanned images into structured multimodal elements."""
    ext = source_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension: {ext}")

    if ext in {".txt", ".md"}:
        return _parse_plain_text(source_path)

    from docling_core.types.doc import PictureItem, TableItem, TextItem

    converter = _get_converter(settings.ocr_enabled)
    conv_result = converter.convert(str(source_path))
    doc = conv_result.document

    elements: list[ExtractedElement] = []
    current_section = ""
    figure_counter = 0
    page_text_lengths: dict[int, int] = {p: 0 for p in range(1, page_count + 1)}

    for item, _level in doc.iterate_items():
        prov = item.prov[0] if getattr(item, "prov", None) else None
        page_no = int(getattr(prov, "page_no", 1) or 1)
        page_no = max(1, min(page_no, max(page_count, 1)))
        bbox = _normalize_bbox(prov, doc) if prov is not None else None

        label = str(getattr(item, "label", "")).lower()
        if isinstance(item, TextItem):
            text = (item.text or "").strip()
            if not text:
                continue
            if "header" in label or "title" in label:
                current_section = text[:160]
            page_text_lengths[page_no] = page_text_lengths.get(page_no, 0) + len(text)
            elements.append(
                ExtractedElement(
                    page_number=page_no,
                    element_type="text",
                    content=text,
                    section=current_section,
                    bbox=bbox,
                )
            )
            continue

        if isinstance(item, TableItem):
            try:
                table_md = item.export_to_markdown(doc=doc).strip()
            except TypeError:
                table_md = item.export_to_markdown().strip()
            if not table_md:
                continue
            page_text_lengths[page_no] = page_text_lengths.get(page_no, 0) + len(table_md)
            elements.append(
                ExtractedElement(
                    page_number=page_no,
                    element_type="table",
                    content=table_md,
                    section=current_section,
                    markdown_table=table_md,
                    bbox=bbox,
                )
            )
            continue

        if isinstance(item, PictureItem):
            figure_counter += 1
            caption = ""
            if hasattr(item, "caption_text"):
                try:
                    caption = (item.caption_text(doc=doc) or "").strip()
                except Exception as exc:
                    import logging

                    logging.getLogger(__name__).debug(
                        "Caption extraction failed file=%s page=%d error_type=%s: %s",
                        source_path.name,
                        page_no,
                        type(exc).__name__,
                        exc,
                    )
                    caption = ""

            fig_path = store.figures_dir(doc_id) / f"p{page_no}_fig{figure_counter}.png"
            saved_fig = False
            try:
                pil_img = item.get_image(doc)
                if pil_img is not None:
                    pil_img.save(fig_path, format="PNG")
                    saved_fig = True
            except Exception as exc:
                import logging

                logging.getLogger(__name__).warning(
                    "Figure image save failed file=%s page=%d error_type=%s: %s",
                    source_path.name,
                    page_no,
                    type(exc).__name__,
                    exc,
                )
                saved_fig = False

            chart_parts: list[str] = []
            if caption:
                chart_parts.append(f"Caption: {caption}")

            chart_not_described = False
            if saved_fig:
                if settings.vision_chart_enrichment and llm_service.is_configured:
                    try:
                        vision_desc = llm_service.describe_chart_or_figure(
                            fig_path, caption=caption, page_number=page_no
                        )
                        if vision_desc:
                            chart_parts.append(vision_desc)
                        else:
                            chart_not_described = True
                    except Exception as exc:
                        import logging

                        from app.observability import record_chart_vision_error

                        chart_not_described = True
                        record_chart_vision_error()
                        logging.getLogger(__name__).warning(
                            "Chart vision failed file=%s page=%d error_type=%s: %s",
                            source_path.name,
                            page_no,
                            type(exc).__name__,
                            exc,
                        )
                        chart_parts.append("[chart not described: vision model error]")

                if settings.ocr_enabled:
                    fig_ocr = _run_rapidocr_on_image(fig_path)
                    if fig_ocr:
                        chart_parts.append(f"Chart/Figure OCR text: {fig_ocr}")

            summary = "\n".join(part for part in chart_parts if part).strip()
            if summary:
                page_text_lengths[page_no] = page_text_lengths.get(page_no, 0) + len(summary)
                fig_meta: dict[str, Any] = {}
                if saved_fig:
                    fig_meta["figure_path"] = str(fig_path)
                if chart_not_described:
                    fig_meta["chart_not_described"] = True
                elements.append(
                    ExtractedElement(
                        page_number=page_no,
                        element_type="chart",
                        content=summary,
                        section=current_section,
                        chart_summary=summary,
                        bbox=bbox,
                        metadata=fig_meta,
                    )
                )

    # OCR safety fallback for scanned pages where Docling extracted minimal text
    if settings.ocr_enabled:
        for pno in range(1, page_count + 1):
            if page_text_lengths.get(pno, 0) >= 60:
                continue
            page_img_path = store.page_image_path(doc_id, pno)
            if not page_img_path.exists():
                continue
            ocr_text = _run_rapidocr_on_image(page_img_path)
            if ocr_text.strip():
                elements.append(
                    ExtractedElement(
                        page_number=pno,
                        element_type="ocr",
                        content=ocr_text.strip(),
                        section=f"Page {pno} (OCR)",
                    )
                )

    elements.sort(key=lambda e: e.page_number)
    return elements


def _parse_plain_text(source_path: Path, chars_per_page: int = 2400) -> list[ExtractedElement]:
    raw = source_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return []
    elements: list[ExtractedElement] = []
    current_section = ""
    for page_idx, start in enumerate(range(0, len(raw), chars_per_page), start=1):
        segment = raw[start : start + chars_per_page]
        for block in segment.split("\n\n"):
            cleaned = block.strip()
            if not cleaned:
                continue
            if cleaned.startswith("#"):
                current_section = cleaned.lstrip("# ").splitlines()[0][:160]
            elements.append(
                ExtractedElement(
                    page_number=page_idx,
                    element_type="text",
                    content=cleaned,
                    section=current_section,
                )
            )
    return elements
