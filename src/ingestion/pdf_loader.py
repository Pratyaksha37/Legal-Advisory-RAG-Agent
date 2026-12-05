from pathlib import Path

import fitz

from src.ingestion.base import DocumentData, DocumentLoader


class PDFLoader(DocumentLoader):
    def load(self, path: str) -> DocumentData:
        doc = fitz.open(path)
        pages = []
        page_offsets: list[tuple[int, int, int]] = []
        cursor = 0
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            pages.append(text)
            start = cursor
            end = start + len(text)
            page_offsets.append((start, end, page_num + 1))
            cursor = end + 2  # "\n\n" separator
        doc.close()

        return DocumentData(
            text="\n\n".join(pages),
            metadata={"page_count": len(pages), "page_offsets": page_offsets},
            file_path=str(Path(path).resolve()),
            file_type="pdf",
        )

    @classmethod
    def supported_extensions(cls) -> set[str]:
        return {".pdf"}
