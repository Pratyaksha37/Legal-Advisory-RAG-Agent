import { motion, useScroll, useTransform } from "framer-motion";
import { useRef } from "react";
import { useNavigate } from "react-router-dom";
import { Search, ArrowRight, Scale, BookOpen, Gavel, Library, Shield } from "lucide-react";

export default function Hero() {
  const ref = useRef<HTMLDivElement>(null);
  const { scrollYProgress } = useScroll({ target: ref, offset: ["start start", "end start"] });
  const y = useTransform(scrollYProgress, [0, 1], [0, 200]);
  const opacity = useTransform(scrollYProgress, [0, 0.8], [1, 0]);
  const navigate = useNavigate();

  return (
    <section ref={ref} className="relative min-h-screen flex flex-col overflow-hidden">
      <div className="absolute inset-0 bg-radial-warm" />
      <motion.div
        className="absolute inset-0"
        style={{
          backgroundImage:
            "radial-gradient(circle at 20% 50%, rgba(201,168,76,0.04) 0%, transparent 50%), radial-gradient(circle at 80% 30%, rgba(15,23,42,0.02) 0%, transparent 50%)",
        }}
      />

      <svg className="absolute top-0 right-0 w-[600px] h-[600px] opacity-[0.03]" viewBox="0 0 600 600" fill="none">
        <path d="M0 600 L300 0 L600 600" stroke="currentColor" strokeWidth="0.5" />
        <path d="M100 600 L300 200 L500 600" stroke="currentColor" strokeWidth="0.5" />
        <path d="M200 600 L300 350 L400 600" stroke="currentColor" strokeWidth="0.5" />
      </svg>

      <nav className="relative z-20 flex items-center justify-between px-8 py-6 max-w-7xl mx-auto w-full">
        <div className="flex items-center gap-2">
          <div className="w-8 h-8 rounded-full bg-navy-900 flex items-center justify-center">
            <Scale size={16} className="text-ivory" />
          </div>
          <span className="font-serif text-xl font-semibold tracking-tight">Nyaya</span>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => navigate("/workspace")}
            className="flex items-center gap-1.5 text-xs font-medium text-navy-600 bg-navy-900/5 hover:bg-navy-900/10 px-3.5 py-2 rounded-lg transition-colors"
          >
            <Search size={13} />
            <span className="hidden sm:inline">Workspace</span>
          </button>
        </div>
      </nav>

      <motion.div style={{ y, opacity }} className="relative z-10 flex-1 flex flex-col items-center justify-center px-6">
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.4, delay: 0.05 }}
          className="mb-8"
        >
          <span className="inline-flex items-center gap-2 text-xs font-medium text-bronze bg-bronze/8 px-4 py-1.5 rounded-full border border-bronze/15">
            <Shield size={12} />
            Powered by Hybrid RAG — FAISS + BM25 + RRF Fusion
          </span>
        </motion.div>

        <motion.h1
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.1 }}
          className="font-serif text-6xl md:text-7xl lg:text-8xl font-semibold text-center leading-[1.1] tracking-tight text-balance max-w-4xl"
        >
          Legal Intelligence
          <br />
          <span className="italic font-normal text-navy-400">for India</span>
        </motion.h1>

        <motion.p
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.4, delay: 0.2 }}
          className="mt-6 text-lg text-navy-700 text-center max-w-xl leading-relaxed"
        >
          Identify authority. Trace precedent. Ground every answer in verified sources from the Constitution, Acts, and judicial decisions.
        </motion.p>

        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.3 }}
          className="mt-10 w-full max-w-2xl"
        >
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const fd = new FormData(e.currentTarget);
              const q = fd.get("q") as string;
              if (q?.trim())
                navigate(`/workspace?q=${encodeURIComponent(q.trim())}`);
            }}
          >
            <motion.div
              className="search-glass rounded-2xl p-1.5"
              whileHover={{ scale: 1.005 }}
              transition={{ duration: 0.2 }}
            >
              <div className="flex items-center gap-3 px-5 py-3">
                <Search size={20} className="text-navy-400 shrink-0" />
                <input
                  name="q"
                  type="text"
                  placeholder="Search the Indian legal corpus..."
                  className="flex-1 bg-transparent border-none outline-none text-base text-navy-900 placeholder:text-navy-400 font-sans"
                  autoComplete="off"
                />
                <motion.kbd
                  className="hidden sm:inline-flex items-center gap-1 text-xs text-navy-400 bg-navy-900/5 px-2 py-1 rounded"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  transition={{ delay: 1.2 }}
                >
                  <span>&#8984;</span>K
                </motion.kbd>
              </div>
            </motion.div>
          </form>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ delay: 1 }}
            className="flex justify-center gap-6 mt-4 text-xs text-navy-400"
          >
            <span className="flex items-center gap-1.5">
              <Gavel size={12} /> Supreme Court
            </span>
            <span className="flex items-center gap-1.5">
              <BookOpen size={12} /> IPC - BNS - CrPC
            </span>
            <span className="flex items-center gap-1.5">
              <Library size={12} /> Constitution
            </span>
          </motion.div>
        </motion.div>

        <div className="absolute left-[15%] top-[25%] w-32 h-32 rounded-full bg-bronze/3 blur-3xl" />
        <div className="absolute right-[20%] top-[35%] w-40 h-40 rounded-full bg-navy-900/3 blur-3xl" />
      </motion.div>

        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.5 }}
        className="relative z-10 flex justify-center pb-10"
      >
        <motion.div
          animate={{ y: [0, 6, 0] }}
          transition={{ duration: 2, repeat: Infinity }}
          className="flex items-center gap-2 text-xs text-navy-400"
        >
          <span>Scroll to explore</span>
          <ArrowRight size={12} className="rotate-90" />
        </motion.div>
      </motion.div>
    </section>
  );
}
