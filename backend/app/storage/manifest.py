import json
import shutil
from pathlib import Path

from app.models.schemas import DocumentChunk, DocumentRecord


class DocumentStore:
    """Disk-backed store for uploaded source files, rendered page images, and manifests."""

    def __init__(self, storage_dir: Path) -> None:
        self.root = storage_dir
        self.root.mkdir(parents=True, exist_ok=True)

    def doc_dir(self, doc_id: str) -> Path:
        return self.root / doc_id

    def pages_dir(self, doc_id: str) -> Path:
        path = self.doc_dir(doc_id) / "pages"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def figures_dir(self, doc_id: str) -> Path:
        path = self.doc_dir(doc_id) / "figures"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def source_path(self, doc_id: str, filename: str) -> Path:
        safe_name = Path(filename).name
        doc_path = self.doc_dir(doc_id)
        doc_path.mkdir(parents=True, exist_ok=True)
        return doc_path / f"source_{safe_name}"

    def page_image_path(self, doc_id: str, page_number: int) -> Path:
        return self.pages_dir(doc_id) / f"page_{page_number:04d}.png"

    def save_document(self, record: DocumentRecord, chunks: list[DocumentChunk]) -> None:
        doc_path = self.doc_dir(record.doc_id)
        doc_path.mkdir(parents=True, exist_ok=True)
        (doc_path / "manifest.json").write_text(
            record.model_dump_json(indent=2), encoding="utf-8"
        )
        chunks_payload = [chunk.model_dump(mode="json") for chunk in chunks]
        (doc_path / "chunks.json").write_text(
            json.dumps(chunks_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        manifest = self.doc_dir(doc_id) / "manifest.json"
        if not manifest.exists():
            return None
        return DocumentRecord.model_validate_json(manifest.read_text(encoding="utf-8"))

    def get_chunks(self, doc_id: str) -> list[DocumentChunk]:
        chunks_file = self.doc_dir(doc_id) / "chunks.json"
        if not chunks_file.exists():
            return []
        raw = json.loads(chunks_file.read_text(encoding="utf-8"))
        return [DocumentChunk.model_validate(item) for item in raw]

    def list_documents(self) -> list[DocumentRecord]:
        records: list[DocumentRecord] = []
        for entry in self.root.iterdir():
            if not entry.is_dir():
                continue
            manifest = entry / "manifest.json"
            if manifest.exists():
                records.append(
                    DocumentRecord.model_validate_json(manifest.read_text(encoding="utf-8"))
                )
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records

    def delete_document(self, doc_id: str) -> bool:
        doc_path = self.doc_dir(doc_id)
        if not doc_path.exists():
            return False
        shutil.rmtree(doc_path, ignore_errors=True)
        return True
