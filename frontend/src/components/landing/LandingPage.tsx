import { Link } from "react-router-dom";
import Hero from "./Hero";
import KnowledgeUniverse from "./KnowledgeUniverse";
import SystemArchitecture from "./SystemArchitecture";
import TrustSources from "./TrustSources";

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-ivory">
      <div
        className="fixed inset-0 bg-cover bg-center bg-no-repeat pointer-events-none z-0"
        style={{
          backgroundImage:
            "linear-gradient(to bottom, rgba(248,245,240,0.97), rgba(248,245,240,0.92)), url(/images/supreme-court-bg.webp)",
        }}
      />

      <div className="relative z-10">
        <Hero />
        <KnowledgeUniverse />
        <SystemArchitecture />
        <TrustSources />

        <footer className="py-10 px-6 border-t border-navy-900/5">
          <div className="max-w-6xl mx-auto flex flex-col md:flex-row items-center justify-between gap-4 text-xs text-navy-400">
            <span>&copy; {new Date().getFullYear()} Nyaya</span>
            <div className="flex items-center gap-4">
              <Link to="/terms" className="hover:text-navy-600 transition-colors">Terms</Link>
              <span className="w-px h-3 bg-navy-900/10" />
              <Link to="/privacy" className="hover:text-navy-600 transition-colors">Privacy</Link>
            </div>
          </div>
        </footer>
      </div>
    </div>
  );
}
