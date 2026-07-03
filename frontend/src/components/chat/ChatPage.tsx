import { useState, useRef, useEffect, useCallback } from "react";
import { useSearchParams, useNavigate } from "react-router-dom";
import { Scale, Trash2, FileText, X } from "lucide-react";
import ChatMessage from "./ChatMessage";
import ChatInput from "./ChatInput";
import UploadDialog from "./UploadDialog";
import { askQuestion, getSessionId } from "@/lib/api";
import type { AskResponse } from "@/lib/api";

export interface UploadedDoc {
  file_name: string;
  chunks: number;
}

export interface ChatEntry {
  id: string;
  type: "user" | "assistant";
  text: string;
  response?: AskResponse;
  error?: string;
  timestamp: number;
}

export default function ChatPage() {
  const [searchParams] = useSearchParams();
  const initialQuery = searchParams.get("q") || "";
  const [messages, setMessages] = useState<ChatEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);
  const [uploadedDocs, setUploadedDocs] = useState<UploadedDoc[]>([]);
  const bottomRef = useRef<HTMLDivElement>(null);
  const initialSentRef = useRef(false);
  const navigate = useNavigate();

  useEffect(() => {
    getSessionId();
  }, []);

  useEffect(() => {
    if (initialQuery && !initialSentRef.current) {
      initialSentRef.current = true;
      handleSend(initialQuery);
    }
  }, [initialQuery]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handleSend = async (q: string) => {
    const userEntry: ChatEntry = {
      id: `user-${Date.now()}`,
      type: "user",
      text: q,
      timestamp: Date.now(),
    };
    setMessages((prev) => [...prev, userEntry]);
    setLoading(true);

    try {
      const data = await askQuestion(q, 10);
      const assistantEntry: ChatEntry = {
        id: `assist-${Date.now()}`,
        type: "assistant",
        text: data.answer,
        response: data,
        timestamp: Date.now(),
      };
      setMessages((prev) => [...prev, assistantEntry]);
    } catch (e) {
      const errorEntry: ChatEntry = {
        id: `error-${Date.now()}`,
        type: "assistant",
        text: "",
        error: e instanceof Error ? e.message : "Request failed",
        timestamp: Date.now(),
      };
      setMessages((prev) => [...prev, errorEntry]);
    } finally {
      setLoading(false);
    }
  };

  const handleUploadComplete = useCallback((doc: UploadedDoc) => {
    setUploadedDocs((prev) => [...prev, doc]);
  }, []);

  const handleClearDocs = () => {
    setUploadedDocs([]);
    localStorage.removeItem("legal_rag_session_id");
    getSessionId();
  };

  const handleClearChat = () => {
    setMessages([]);
  };

  return (
    <div className="h-screen flex flex-col bg-ivory">
      <div
        className="fixed inset-0 bg-cover bg-center bg-no-repeat pointer-events-none z-0 opacity-[0.06]"
        style={{ backgroundImage: "url(/images/lady.webp)" }}
      />
      <nav className="relative z-20 flex items-center justify-between px-8 py-6 max-w-7xl mx-auto w-full shrink-0">
        <button onClick={() => navigate("/")} className="flex items-center gap-2">
          <div className="w-8 h-8 rounded-full bg-navy-900 flex items-center justify-center">
            <Scale size={16} className="text-ivory" />
          </div>
          <span className="font-serif text-xl font-semibold tracking-tight">Nyaya</span>
        </button>
        <div className="flex items-center gap-2">
          {messages.length > 0 && (
            <button
              onClick={handleClearChat}
              className="flex items-center gap-1.5 text-xs font-medium text-navy-500 hover:text-navy-700 bg-navy-900/5 hover:bg-navy-900/10 px-2.5 py-1.5 rounded-lg transition-colors"
              title="Clear chat"
            >
              <Trash2 size={13} />
              <span className="hidden sm:inline">Clear</span>
            </button>
          )}
        </div>
      </nav>

      {uploadedDocs.length > 0 && (
        <div className="shrink-0 px-4 lg:px-6 py-2 bg-bronze/5 border-b border-bronze/10">
          <div className="max-w-3xl mx-auto flex items-center gap-2 flex-wrap">
            <FileText size={13} className="text-bronze shrink-0" />
            <span className="text-[11px] font-medium text-navy-600">Session documents:</span>
            {uploadedDocs.map((doc, i) => (
              <span key={i} className="text-[11px] bg-ivory text-navy-700 px-2 py-0.5 rounded-full border border-navy-900/8">
                {doc.file_name} ({doc.chunks} sections)
              </span>
            ))}
            <button
              onClick={handleClearDocs}
              className="text-[11px] text-rose/70 hover:text-rose ml-1"
              title="Clear session documents"
            >
              <X size={13} />
            </button>
          </div>
        </div>
      )}

      <div className="flex-1 overflow-y-auto min-h-0">
        <div className="max-w-3xl mx-auto px-4 lg:px-6 py-6 space-y-6">
          {messages.length === 0 && !loading && (
            <div className="flex flex-col items-center justify-center h-[60vh] text-center px-4">
              <div className="w-16 h-16 rounded-2xl bg-navy-900/5 flex items-center justify-center mb-5 ring-1 ring-navy-900/5">
                <Scale size={28} className="text-navy-400" />
              </div>
              <h2 className="font-serif text-2xl text-navy-900 font-semibold tracking-tight">Research Indian Law</h2>
              <p className="text-sm text-navy-600 mt-2 max-w-md leading-relaxed">
                Ask about the Constitution, IPC, BNS, CrCP, or upload a PDF to analyse within your session.
              </p>
            </div>
          )}

          {messages.map((msg) => (
            <ChatMessage key={msg.id} entry={msg} />
          ))}

          {loading && (
            <div className="flex items-start gap-3">
              <div className="w-7 h-7 rounded-full bg-navy-900/10 flex items-center justify-center shrink-0 mt-0.5">
                <div className="w-3 h-3 rounded-full bg-navy-400 animate-pulse" />
              </div>
              <div className="flex-1 space-y-2 pt-1">
                <div className="h-4 bg-navy-900/8 rounded w-3/4 animate-pulse-subtle" />
                <div className="h-4 bg-navy-900/8 rounded w-1/2 animate-pulse-subtle" />
                <div className="h-4 bg-navy-900/8 rounded w-2/3 animate-pulse-subtle" />
              </div>
            </div>
          )}

          <div ref={bottomRef} />
        </div>
      </div>

      <div className="shrink-0 border-t border-navy-900/6 bg-gradient-to-t from-ivory via-ivory to-transparent pt-2 pb-4 px-4 lg:px-6">
        <div className="max-w-3xl mx-auto">
          <ChatInput onSend={handleSend} loading={loading} onUploadClick={() => setUploadOpen(true)} />
        </div>
      </div>

      <UploadDialog open={uploadOpen} onClose={() => setUploadOpen(false)} onUploadComplete={handleUploadComplete} />
    </div>
  );
}
