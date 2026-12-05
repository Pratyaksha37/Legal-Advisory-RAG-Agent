const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

const SESSION_KEY = "legal_rag_session_id";

export function getSessionId(): string {
  let sid = localStorage.getItem(SESSION_KEY);
  if (!sid) {
    sid = crypto.randomUUID();
    localStorage.setItem(SESSION_KEY, sid);
  }
  return sid;
}

export interface RetrievedDocInfo {
  chunk_id: string;
  heading: string | null;
  document_title: string;
  act_name: string | null;
  vector_score: number | null;
  bm25_score: number | null;
  combined_score: number;
  reranker_score: number | null;
}

export interface AskResponse {
  answer: string;
  confidence: number;
  confidence_details: Record<string, number>;
  retrieved_documents: RetrievedDocInfo[];
  guardrail_results: Record<string, boolean>;
  disclaimer: string;
  latency_ms: number;
}

export interface UploadResponse {
  status: string;
  file_name: string;
  chunks: number;
  vectors: number;
}

export async function askQuestion(query: string, topK = 10): Promise<AskResponse> {
  const res = await fetch(`${API_BASE}/ask`, {
    method: "POST",
    credentials: "include",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ query, top_k: topK }),
  });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`API error ${res.status}: ${body}`);
  }
  return res.json();
}

export async function uploadDocument(file: File): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/upload`, {
    method: "POST",
    credentials: "include",
    body: form,
  });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`Upload error ${res.status}: ${body}`);
  }
  return res.json();
}

export async function clearSession(): Promise<void> {
  await fetch(`${API_BASE}/session`, {
    method: "DELETE",
    credentials: "include",
  });
}
