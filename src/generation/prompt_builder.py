from pathlib import Path

from src.retrieval.retrieval_result import RetrievalResult


class PromptBuilder:
    def __init__(self, template_dir: str = ""):
        if not template_dir:
            template_dir = str(Path(__file__).parent / "templates")
        self.template_dir = Path(template_dir)

    def build_grounded_prompt(
        self,
        query: str,
        documents: list[RetrievalResult],
        conversation_history: list[dict[str, str]] | None = None,
    ) -> str:
        template = self._load_template("grounding.txt")
        history_section = ""
        if conversation_history:
            lines = ["CONVERSATION HISTORY:"]
            for turn in conversation_history[-8:]:
                role = "User" if turn.get("role") == "user" else "Assistant"
                content = (turn.get("content") or "").strip()
                if len(content) > 600:
                    content = content[:600] + "..."
                lines.append(f"{role}: {content}")
            history_section = "\n".join(lines) + "\n\n"

        docs_section = ""
        for doc in documents:
            heading = f" ({doc.heading})" if doc.heading else ""
            act = f"\nAct: {doc.act_name}" if doc.act_name else ""
            docs_section += (
                f"--- Source: {doc.document_title}{heading}\n"
                f"{act}\n"
                f"{doc.text}\n\n"
            )
        if not docs_section:
            docs_section = "No indexed legal documents matched this query directly.\n"
        prompt = (
            template.replace("{{ history }}", history_section)
            .replace("{{ query }}", query)
            .replace("{{ documents }}", docs_section)
        )
        return prompt

    def build_document_summary_prompt(self, query: str, documents: list[RetrievalResult]) -> str:
        template = self._load_template("document_summary.txt")
        docs_section = ""
        for doc in documents:
            meta = doc.metadata or {}
            doc_name = meta.get("_doc_name") or doc.document_title or "Uploaded Document"
            page = meta.get("page_number")
            page_tag = f" [Page {page}]" if page is not None else ""
            heading = f" ({doc.heading})" if doc.heading else ""
            docs_section += (
                f"--- Excerpt from {doc_name}{page_tag}{heading} ---\n"
                f"{doc.text}\n\n"
            )
        return template.replace("{{ query }}", query).replace("{{ documents }}", docs_section)

    def build_refusal_prompt(self, reason: str) -> str:
        template = self._load_template("refusal.txt")
        return template.replace("{{ reason }}", reason)

    def _load_template(self, filename: str) -> str:
        path = self.template_dir / filename
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
