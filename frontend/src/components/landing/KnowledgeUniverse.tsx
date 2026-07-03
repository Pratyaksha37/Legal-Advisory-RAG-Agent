import { Scale, BookOpen, Library, Gavel, Shield, BrainCircuit } from "lucide-react";

const LAYERS = [
  { label: "Constitution of India", desc: "The supreme law — fundamental rights, directive principles, and the framework of governance", icon: Scale, color: "text-navy-900", border: "border-navy-900/10", iconBg: "bg-navy-900/5" },
  { label: "Acts & Legislations", desc: "Parliamentary statutes — IPC, CrPC, Evidence Act, and the new Bharatiya Nyaya Sanhita", icon: BookOpen, color: "text-navy-800", border: "border-navy-800/10", iconBg: "bg-navy-900/5" },
  { label: "Sections & Provisions", desc: "Granular legal provisions — each section parsed, indexed, and cross-referenced", icon: Library, color: "text-navy-700", border: "border-navy-700/10", iconBg: "bg-navy-900/5" },
  { label: "Judicial Precedents", desc: "Landmark Supreme Court and High Court judgments — ratio decidendi extracted", icon: Gavel, color: "text-navy-700", border: "border-navy-600/10", iconBg: "bg-navy-900/5" },
  { label: "Legal Doctrines", desc: "Basic Structure, Due Process, Proportionality — the principles that shape interpretation", icon: Shield, color: "text-bronze", border: "border-bronze/15", iconBg: "bg-bronze/8" },
  { label: "Grounded Analysis", desc: "Cross-verified synthesis with citations, confidence scores, and authority ranking", icon: BrainCircuit, color: "text-emerald", border: "border-emerald/15", iconBg: "bg-emerald/8" },
];

export default function KnowledgeUniverse() {
  return (
    <section className="relative py-28">
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_50%_0%,rgba(15,23,42,0.02)_0%,transparent_70%)]" />

      <div className="relative max-w-6xl mx-auto px-6">
        <div className="text-center mb-16">
          <span className="text-xs font-medium text-bronze uppercase tracking-[0.15em]">
            The Legal Knowledge Universe
          </span>
          <h2 className="mt-4 font-serif text-4xl md:text-5xl font-semibold text-navy-900">
            From Constitution to Conclusion
          </h2>
          <p className="mt-3 text-navy-700 text-sm max-w-xl mx-auto">
            Six layers of Indian law, indexed and traversable. Every abstraction grounded in verifiable authority.
          </p>
        </div>

        <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-4 max-w-5xl mx-auto">
          {LAYERS.map((layer) => {
            const Icon = layer.icon;
            return (
              <div
                key={layer.label}
                className={`group relative flex flex-col gap-3 p-5 rounded-xl border ${layer.border} bg-white/50 backdrop-blur-sm transition-all duration-300 hover:bg-white/70 hover:shadow-sm`}
              >
                <div className={`w-10 h-10 rounded-xl ${layer.iconBg} flex items-center justify-center`}>
                  <Icon size={16} className={layer.color} />
                </div>
                <div>
                  <h3 className={`text-sm font-semibold ${layer.color}`}>{layer.label}</h3>
                  <p className="mt-1 text-sm text-navy-700 leading-relaxed">{layer.desc}</p>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
