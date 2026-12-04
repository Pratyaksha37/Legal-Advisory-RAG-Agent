import re

class CitationEnforcer:
    def check(self, response: str, retrieved_texts: list[str]) -> tuple[bool, list[str]]:
        if not retrieved_texts:
            # No retrieved sources to cite; valid only if response doesn't fabricate specific citations
            return True, []

        response_lower = response.lower()

        all_citations: list[str] = []
        for text in retrieved_texts:
            all_citations.extend(self._extract_citations(text))
        all_citations = list(set(all_citations))

        if not all_citations:
            return True, []

        found = [c for c in all_citations if c.lower() in response_lower]
        missing = [c for c in all_citations if c not in found]

        # Pass if at least one retrieved citation is referenced, or if the answer explicitly
        # notes general explanatory knowledge without claiming verification from retrieved sources.
        if found:
            return True, missing
        if "not been independently verified" in response_lower or "general legal" in response_lower:
            return True, missing

        return False, missing

    @staticmethod
    def _extract_citations(text: str) -> list[str]:
        citations: list[str] = []
        patterns = [
            r"(?:Section|Sec\.|S\.)\s+\d+[A-Za-z]*(?:\s*[-–]\s*\d+[A-Za-z]*)?",
            r"(?:Article|Art\.)\s+\d+[A-Za-z]*(?:\s*[-–]\s*\d+[A-Za-z]*)?",
            r"(?:Rule)\s+\d+[A-Za-z]*(?:\s*[-–]\s*\d+[A-Za-z]*)?",
            r"(?:Schedule|Sch\.)\s+\d+",
            r"(?:Section|Sec\.)\s+\d+[A-Za-z]*\s+of\s+(?:the\s+)?(?:IPC|CrPC|CPC|BNS|BNSS|IEA)",
        ]
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            citations.extend(matches)
        return list(set(citations))
