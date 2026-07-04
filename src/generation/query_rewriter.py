import re
from abc import ABC, abstractmethod

from src.core.logging import logger


class QueryRewriter(ABC):
    @abstractmethod
    def rewrite(self, query: str) -> str:
        pass


class LegalQueryExpander(QueryRewriter):
    ABBREVIATIONS: dict[str, str] = {
        "ipc": "Indian Penal Code",
        "crpc": "Code of Criminal Procedure",
        "cpc": "Code of Civil Procedure",
        "bns": "Bharatiya Nyaya Sanhita",
        "bnss": "Bharatiya Nagarik Suraksha Sanhita",
        "sc": "Supreme Court",
        "hc": "High Court",
        "art": "Article",
        "sec": "Section",
    }

    def rewrite(self, query: str) -> str:
        rewritten = query
        for abbr, full in self.ABBREVIATIONS.items():
            rewritten = re.sub(
                rf"\b{abbr}\b", full, rewritten, flags=re.IGNORECASE
            )
        if rewritten != query:
            logger.info("Query expanded", original=query, rewritten=rewritten)
        return rewritten

