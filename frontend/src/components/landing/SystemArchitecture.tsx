import { motion } from "framer-motion";
import { Search, Network, Split, Combine, Sparkles, CheckCircle } from "lucide-react";

const STEPS = [
  { icon: Search, label: "Your Question", desc: "Natural language legal query", color: "text-navy-900" },
  { icon: Network, label: "Embedding Model", desc: "all-MiniLM-L6-v2 → 384-dim vector", color: "text-navy-700" },
  { icon: Split, label: "Hybrid Retrieval", desc: "FAISS semantic + BM25 keyword + RRF fusion", color: "text-bronze" },
  { icon: Combine, label: "Cross-Encoder Rerank", desc: "ms-marco-MiniLM pairwise scoring on top 10", color: "text-navy-800" },
  { icon: Sparkles, label: "LLM Synthesis", desc: "Groq Llama 3.3 70B at 1500 tok/s", color: "text-emerald" },
  { icon: CheckCircle, label: "Verified Answer", desc: "With citations, scores, and confidence", color: "text-emerald" },
];

export default function SystemArchitecture() {
  return (
    <section className="relative py-28">
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_80%_50%,rgba(15,23,42,0.015)_0%,transparent_70%)]" />

      <div className="relative max-w-6xl mx-auto px-6">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.3 }}
          className="text-center mb-16"
        >
          <span className="text-xs font-medium text-bronze uppercase tracking-[0.15em]">
            Architecture
          </span>
          <h2 className="mt-4 font-serif text-4xl md:text-5xl font-semibold text-navy-900">
            How the System Thinks
          </h2>
          <p className="mt-3 text-navy-700 text-sm max-w-xl mx-auto">
            A hybrid retrieval pipeline that combines semantic understanding with precise keyword matching.
          </p>
        </motion.div>

        <div className="max-w-3xl mx-auto">
          {STEPS.map((step, i) => {
            const Icon = step.icon;
            return (
              <motion.div
                key={step.label}
                initial={{ opacity: 0, x: -20 }}
                whileInView={{ opacity: 1, x: 0 }}
                viewport={{ once: true, amount: 0.5 }}
                transition={{ duration: 0.4, delay: i * 0.08 }}
                className="relative flex items-start gap-4"
              >
                <div className="flex flex-col items-center">
                  <div className={`w-10 h-10 rounded-xl border border-navy-900/8 bg-white/50 backdrop-blur-sm flex items-center justify-center`}>
                    <Icon size={16} className={step.color} />
                  </div>
                  {i < STEPS.length - 1 && (
                    <div className="w-px flex-1 min-h-[28px] bg-gradient-to-b from-navy-900/8 to-transparent my-1.5" />
                  )}
                </div>
                <div className="pt-2 pb-5">
                  <h3 className={`text-sm font-semibold ${step.color}`}>{step.label}</h3>
                  <p className="text-sm text-navy-700 mt-0.5">{step.desc}</p>
                </div>
              </motion.div>
            );
          })}
        </div>

        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ delay: 0.4 }}
          className="mt-16 max-w-3xl mx-auto"
        >
          <div className="flex items-center gap-3 px-6 py-4 rounded-xl border border-emerald/15 bg-emerald/5 backdrop-blur-sm">
            <div className="w-2 h-2 rounded-full bg-emerald shrink-0" />
            <p className="text-sm text-navy-700">
              <span className="font-semibold text-emerald">End-to-end latency:</span> ~1.5s per query. Every score, every source, every guardrail check is transparent and auditable.
            </p>
          </div>
        </motion.div>
      </div>
    </section>
  );
}
