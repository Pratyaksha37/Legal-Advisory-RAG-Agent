import React from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft, Scale } from 'lucide-react';

const TermsPage: React.FC = () => {
  return (
    <div className="min-h-screen bg-ivory text-navy-900 bg-grid font-sans selection:bg-bronze-light/30">
      <nav className="relative z-20 flex items-center justify-between px-8 py-6 max-w-7xl mx-auto w-full">
        <div className="flex items-center gap-2">
          <div className="w-8 h-8 rounded-full bg-navy-900 flex items-center justify-center">
            <Scale size={16} className="text-ivory" />
          </div>
          <span className="font-serif text-xl font-semibold tracking-tight">Nyaya</span>
        </div>
      </nav>

      <main className="max-w-4xl mx-auto px-6 pt-6 pb-16 md:pb-24">
        <div className="mb-8">
          <Link to="/" className="inline-flex items-center gap-2 text-navy-500 hover:text-navy-900 transition-colors text-sm font-medium">
            <ArrowLeft size={16} />
            <span>Back to Home</span>
          </Link>
        </div>
        <article className="prose prose-navy max-w-none">
          <h1 className="font-serif text-4xl md:text-5xl font-bold text-navy-900 mb-4 tracking-tight text-center">Terms of Service</h1>
          <p className="text-navy-600 mb-12 text-center">Last updated: July 1, 2026</p>

          <section className="mb-12">
            <h2 className="font-serif text-2xl font-semibold text-navy-800 mt-8 mb-4">1. Acceptance of Terms</h2>
            <p className="text-navy-700 leading-relaxed mb-4">
              By accessing and using Nyaya ("the Service"), you agree to be bound by these Terms of Service. If you do not agree to these terms, please do not use the Service.
            </p>
          </section>

          <section className="mb-12">
            <h2 className="font-serif text-2xl font-semibold text-navy-800 mt-8 mb-4">2. Description of Service</h2>
            <p className="text-navy-700 leading-relaxed mb-4">
              Nyaya is an AI-powered legal research assistant. It provides informational responses based on a retrieval-augmented generation (RAG) system using Indian legal databases including the Constitution of India, Indian Penal Code, Bharatiya Nyaya Sanhita, and Code of Criminal Procedure.
            </p>
            <p className="text-navy-700 leading-relaxed mb-4">
              Users may upload PDF documents for analysis within their session. Uploaded documents are processed in memory only and are automatically deleted after 30 minutes of inactivity. They are never written to disk or shared with other users.
            </p>
            <div className="bg-rose/5 border border-rose/10 p-6 rounded-xl my-6">
              <h3 className="text-rose-light font-semibold mb-2 flex items-center gap-2">
                <span className="w-1.5 h-1.5 rounded-full bg-rose-light"></span>
                Disclaimer
              </h3>
              <p className="text-navy-800 text-sm leading-relaxed">
                The information provided by Nyaya does not constitute legal advice. You should not act or refrain from acting on the basis of any content included in this service without seeking legal or other professional advice.
              </p>
            </div>
          </section>

          <section className="mb-12">
            <h2 className="font-serif text-2xl font-semibold text-navy-800 mt-8 mb-4">3. User Conduct</h2>
            <p className="text-navy-700 leading-relaxed mb-4">
              You agree not to use the Service to:
            </p>
            <ul className="list-disc pl-6 text-navy-700 space-y-2 mb-4">
              <li>Upload or transmit any content that is unlawful, harmful, or violates any party's intellectual property rights.</li>
              <li>Attempt to manipulate, reverse engineer, or disrupt the underlying AI models or infrastructure.</li>
              <li>Use the Service for any unauthorized commercial purposes.</li>
            </ul>
          </section>

          <section className="mb-12">
            <h2 className="font-serif text-2xl font-semibold text-navy-800 mt-8 mb-4">4. Limitation of Liability</h2>
            <p className="text-navy-700 leading-relaxed mb-4">
              Nyaya is provided "as is" without warranties of any kind. The service is intended for informational and educational purposes only. We shall not be liable for any damages arising from the use or inability to use the service. Always verify legal information against authoritative sources and consult a qualified legal professional.
            </p>
          </section>
        </article>
      </main>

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
  );
};

export default TermsPage;
