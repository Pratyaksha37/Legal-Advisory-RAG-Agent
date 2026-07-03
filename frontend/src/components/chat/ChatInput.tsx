import { useState, useRef } from "react";
import { Send, Paperclip } from "lucide-react";

interface ChatInputProps {
  onSend: (text: string) => void;
  loading: boolean;
  onUploadClick: () => void;
}

export default function ChatInput({ onSend, loading, onUploadClick }: ChatInputProps) {
  const [value, setValue] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = value.trim();
    if (trimmed && !loading) {
      onSend(trimmed);
      setValue("");
    }
  };

  return (
    <form onSubmit={handleSubmit} className="search-glass rounded-xl flex items-center gap-2 px-3 py-2">
      <button
        type="button"
        onClick={onUploadClick}
        disabled={loading}
        className="p-2 rounded-lg text-navy-400 hover:text-navy-600 hover:bg-navy-900/5 transition-colors disabled:opacity-40"
        title="Upload PDF"
      >
        <Paperclip size={18} />
      </button>
      <input
        ref={inputRef}
        value={value}
        onChange={(e) => setValue(e.target.value)}
        placeholder="Ask a legal question…"
        className="flex-1 bg-transparent border-none outline-none text-sm text-navy-900 placeholder:text-navy-400 py-1.5"
        autoComplete="off"
        disabled={loading}
      />
      <button
        type="submit"
        disabled={!value.trim() || loading}
        className="p-2 rounded-lg text-navy-400 hover:text-navy-600 hover:bg-navy-900/5 transition-colors disabled:opacity-30 disabled:cursor-not-allowed"
      >
        <Send size={18} />
      </button>
    </form>
  );
}
