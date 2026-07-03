import { useState, useCallback } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { ChevronDown, FileText, BookOpen, Copy, Check } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ChatEntry } from "./ChatPage";

interface ChatMessageProps {
  entry: ChatEntry;
}

function ConfidenceDot({ score }: { score: number }) {
  const color = score >= 0.7 ? "bg-emerald" : score >= 0.5 ? "bg-bronze" : "bg-rose";
  return (
    <span className={`inline-block w-2 h-2 rounded-full ${color}`} title={`${Math.round(score * 100)}% confidence`} />
  );
}

export default function ChatMessage({ entry }: ChatMessageProps) {
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [copied, setCopied] = useState(false);

  const handleCopy = useCallback(() => {
    navigator.clipboard.writeText(entry.text).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  }, [entry.text]);

  if (entry.type === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[80%] sm:max-w-[70%] bg-navy-900 text-ivory rounded-2xl rounded-br-md px-4 py-2.5">
          <p className="text-sm leading-relaxed">{entry.text}</p>
          <p className="text-[10px] text-navy-400 mt-1 text-right">
            {new Date(entry.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
          </p>
        </div>
      </div>
    );
  }

  if (entry.error) {
    return (
      <div className="flex items-start gap-3">
        <div className="w-7 h-7 rounded-full bg-rose/10 flex items-center justify-center shrink-0 mt-0.5">
          <span className="text-rose text-xs font-bold">!</span>
        </div>
        <div className="flex-1 min-w-0">
          <p className="text-sm text-rose font-medium">Request failed</p>
          <p className="text-xs text-rose/70 mt-1">{entry.error}</p>
        </div>
      </div>
    );
  }

  const resp = entry.response;
  if (!resp) return null;

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-3"
    >
      <div className="glass rounded-xl p-4 sm:p-5">
        <div className="flex items-center gap-3 mb-3">
          <ConfidenceDot score={resp.confidence} />
          <div className="text-[11px] text-navy-400">
            {resp.latency_ms < 1000 ? `${resp.latency_ms.toFixed(0)}ms` : `${(resp.latency_ms / 1000).toFixed(1)}s`}
          </div>
          <button
            onClick={handleCopy}
            className="ml-auto text-navy-400 hover:text-navy-600 transition-colors p-1 rounded"
            title="Copy answer"
          >
            {copied ? <Check size={13} className="text-emerald" /> : <Copy size={13} />}
          </button>
        </div>
        <div className="text-sm text-navy-700 leading-relaxed prose prose-sm max-w-none prose-headings:text-navy-900 prose-a:text-bronze">
          {resp.disclaimer ? (
            <>
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {entry.text.replace(resp.disclaimer, "").trim()}
              </ReactMarkdown>
              <p className="text-[11px] text-navy-400 italic mt-4 pt-3 border-t border-navy-900/5">{resp.disclaimer}</p>
            </>
          ) : (
            <ReactMarkdown remarkPlugins={[remarkGfm]}>
              {entry.text}
            </ReactMarkdown>
          )}
        </div>
      </div>

      {resp.retrieved_documents.length > 0 && (
        <div className="pl-1">
          <button
            onClick={() => setSourcesOpen(!sourcesOpen)}
            className="flex items-center gap-1.5 text-xs font-medium text-navy-500 hover:text-navy-700 transition-colors"
          >
            <BookOpen size={13} />
            Sources
            <ChevronDown size={13} className={`transition-transform ${sourcesOpen ? "rotate-180" : ""}`} />
          </button>

          <AnimatePresence>
            {sourcesOpen && (
              <motion.div
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: "auto", opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                className="overflow-hidden"
              >
                <div className="mt-3 space-y-2">
                  {resp.retrieved_documents.slice(0, 3).map((doc, i) => (
                    <div key={doc.chunk_id} className="source-card rounded-lg p-3">
                      <div className="flex items-start justify-between gap-2">
                        <div className="flex-1 min-w-0">
                          <div className="flex items-center gap-1.5">
                            <FileText size={12} className="text-navy-400 shrink-0" />
                            <span className="text-xs text-navy-500 truncate">{doc.document_title}</span>
                          </div>
                          {doc.heading && (
                            <p className="text-xs font-medium text-navy-700 mt-0.5">{doc.heading}</p>
                          )}
                          {doc.act_name && doc.act_name !== doc.document_title && (
                            <p className="text-[11px] text-navy-400 mt-0.5">{doc.act_name}</p>
                          )}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      )}
    </motion.div>
  );
}
