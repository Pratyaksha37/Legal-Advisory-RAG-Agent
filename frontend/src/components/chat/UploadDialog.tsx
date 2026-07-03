import { useState, useRef, useCallback } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Upload, FileText, X, CheckCircle, AlertCircle, Loader2 } from "lucide-react";
import { uploadDocument, type UploadResponse } from "@/lib/api";

interface UploadDialogProps {
  open: boolean;
  onClose: () => void;
  onUploadComplete: (doc: { file_name: string; chunks: number }) => void;
}

export default function UploadDialog({ open, onClose, onUploadComplete }: UploadDialogProps) {
  const [file, setFile] = useState<File | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [result, setResult] = useState<{ success: boolean; message: string } | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const reset = () => {
    setFile(null);
    setDragOver(false);
    setUploading(false);
    setResult(null);
  };

  const handleClose = () => {
    reset();
    onClose();
  };

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const f = e.dataTransfer.files[0];
    if (f && f.name.endsWith(".pdf")) {
      setFile(f);
      setResult(null);
    }
  }, []);

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (f) {
      setFile(f);
      setResult(null);
    }
  };

  const handleUpload = async () => {
    if (!file) return;
    setUploading(true);
    setResult(null);
    try {
      const data = await uploadDocument(file);
      setResult({ success: true, message: `"${file.name}" processed — you can now ask questions about it.` });
      onUploadComplete({ file_name: data.file_name || file.name, chunks: data.chunks });
      handleClose();
    } catch (e) {
      setResult({ success: false, message: e instanceof Error ? e.message : "Upload failed" });
    } finally {
      setUploading(false);
    }
  };

  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 bg-navy-900/30 backdrop-blur-sm z-40"
            onClick={handleClose}
          />
          <motion.div
            initial={{ opacity: 0, scale: 0.95, y: 10 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.95, y: 10 }}
            className="fixed inset-4 sm:inset-auto sm:top-1/2 sm:left-1/2 sm:-translate-x-1/2 sm:-translate-y-1/2 sm:w-[480px] bg-ivory rounded-2xl shadow-2xl border border-navy-900/10 z-50 overflow-hidden"
          >
            <div className="flex items-center justify-between px-5 py-4 border-b border-navy-900/6">
              <h2 className="text-sm font-semibold text-navy-900 flex items-center gap-2">
                <Upload size={16} />
                Upload Document
              </h2>
              <button onClick={handleClose} className="p-1 rounded-lg text-navy-400 hover:text-navy-600 hover:bg-navy-900/5 transition-colors">
                <X size={18} />
              </button>
            </div>

            <div className="p-5 space-y-4">
              <div
                onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                onDragLeave={() => setDragOver(false)}
                onDrop={handleDrop}
                onClick={() => inputRef.current?.click()}
                className={`border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-all ${
                  dragOver
                    ? "border-bronze bg-bronze/5"
                    : file
                    ? "border-emerald/30 bg-emerald/5"
                    : "border-navy-200 hover:border-navy-300 bg-navy-900/[0.02]"
                }`}
              >
                <input ref={inputRef} type="file" accept=".pdf" className="hidden" onChange={handleFileSelect} />
                {file ? (
                  <div className="flex items-center justify-center gap-3">
                    <FileText size={24} className="text-emerald" />
                    <div className="text-left">
                      <p className="text-sm font-medium text-navy-900">{file.name}</p>
                      <p className="text-xs text-navy-400">{(file.size / 1024).toFixed(0)} KB</p>
                    </div>
                  </div>
                ) : (
                  <div>
                    <Upload size={32} className="mx-auto text-navy-300 mb-3" />
                    <p className="text-sm text-navy-600 font-medium">Drop a PDF here or click to browse</p>
                    <p className="text-xs text-navy-400 mt-1">Only PDF files are supported</p>
                  </div>
                )}
              </div>

              {result && (
                <div className={`flex items-start gap-2.5 p-3 rounded-xl text-sm ${
                  result.success ? "bg-emerald/5 text-emerald" : "bg-rose/5 text-rose"
                }`}>
                  {result.success ? <CheckCircle size={16} className="shrink-0 mt-0.5" /> : <AlertCircle size={16} className="shrink-0 mt-0.5" />}
                  <span>{result.message}</span>
                </div>
              )}

              <p className="text-[11px] text-navy-400 text-center leading-relaxed">
                Uploaded documents are processed in your session only and are not stored on the server.
                They will be removed after 30 minutes of inactivity.
              </p>

              <button
                onClick={handleUpload}
                disabled={!file || uploading}
                className="w-full flex items-center justify-center gap-2 bg-navy-900 text-ivory text-sm font-medium rounded-xl py-2.5 hover:bg-navy-800 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
              >
                {uploading ? (
                  <>
                    <Loader2 size={16} className="animate-spin" />
                    Processing…
                  </>
                ) : (
                  <>
                    <Upload size={16} />
                    Upload & Process
                  </>
                )}
              </button>
            </div>
          </motion.div>
        </>
      )}
    </AnimatePresence>
  );
}
