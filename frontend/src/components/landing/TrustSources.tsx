import { FileText, BarChart3, BookmarkCheck, CheckCircle } from "lucide-react";

const FEATURES = [
  {
    icon: FileText,
    title: "Source-Grounded Citations",
    desc: "Every claim is traced to a specific section, act, or judgment. No hallucinations — only verified legal provisions.",
    accent: "bg-bronze/8 text-bronze border-bronze/15",
  },
  {
    icon: BarChart3,
    title: "Multi-Vector Scoring",
    desc: "Semantic similarity (FAISS), keyword precision (BM25), and cross-encoder reranking produce a transparent confidence score.",
    accent: "bg-navy-900/5 text-navy-700 border-navy-900/8",
  },
  {
    icon: BookmarkCheck,
    title: "Authority Ranking",
    desc: "Sources ranked by relevance, authority, and recency. Constitutional provisions carry more weight than commentary.",
    accent: "bg-navy-900/5 text-navy-700 border-navy-900/8",
  },
  {
    icon: CheckCircle,
    title: "Confidence Threshold",
    desc: "Answers below 60% confidence are refused. The system knows what it doesn't know and tells you why.",
    accent: "bg-emerald/8 text-emerald border-emerald/15",
  },
];

export default function TrustSources() {
  return (
    <section className="relative py-28">
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_30%_70%,rgba(15,23,42,0.015)_0%,transparent_60%)]" />

      <div className="relative max-w-6xl mx-auto px-6">
        <div className="text-center mb-16">
          <span className="text-xs font-medium text-bronze uppercase tracking-[0.15em]">
            Evidence, Not Assertion
          </span>
          <h2 className="mt-4 font-serif text-4xl md:text-5xl font-semibold text-navy-900">
            Trust Through Sources
          </h2>
          <p className="mt-3 text-navy-700 text-sm max-w-xl mx-auto">
            Every answer is transparent. Every source is scored. Every citation is verifiable.
          </p>
        </div>

        <div className="grid md:grid-cols-2 gap-4 max-w-4xl mx-auto">
          {FEATURES.map((feature) => {
            const Icon = feature.icon;
            return (
              <div
                key={feature.title}
                className="flex items-start gap-4 p-6 rounded-xl border border-navy-900/8 bg-white/50 backdrop-blur-sm transition-all duration-300 hover:bg-white/70 hover:shadow-sm"
              >
                <div className={`w-10 h-10 rounded-xl flex items-center justify-center shrink-0 ${feature.accent} border`}>
                  <Icon size={16} />
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-navy-900">{feature.title}</h3>
                  <p className="mt-1.5 text-sm text-navy-700 leading-relaxed">{feature.desc}</p>
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-16 max-w-3xl mx-auto">
          <p className="text-[11px] font-medium text-navy-400 uppercase tracking-wider mb-3 text-center">Interactive Citation Example</p>
          <div className="p-6 rounded-xl border border-navy-900/8 bg-white/50 backdrop-blur-sm">
            <p className="text-sm text-navy-700 leading-relaxed" style={{ lineHeight: 1.8 }}>
              Under{" "}
              <span className="citation-marker" title="Indian Penal Code, 1860 — Section 302">
                Section 302 of the Indian Penal Code
              </span>
              , murder is punishable by death or imprisonment for life. The{" "}
              <span className="citation-marker" title="Supreme Court of India — 1978 AIR 597">
                Supreme Court in Maneka Gandhi
              </span>{" "}
              established that procedure under Article 21 must be fair, just and reasonable.
            </p>
            <div className="flex gap-4 mt-4 pt-4 border-t border-navy-900/5">
              <div className="flex items-center gap-1.5 text-xs text-emerald">
                <CheckCircle size={12} />
                Citation verified
              </div>
              <div className="flex items-center gap-1.5 text-xs text-bronze">
                <BarChart3 size={12} />
                Confidence: 88%
              </div>
              <div className="flex items-center gap-1.5 text-xs text-navy-400">
                <FileText size={12} />
                IPC + Supreme Court
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
