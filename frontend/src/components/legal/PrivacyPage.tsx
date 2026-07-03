import React from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft, Scale } from 'lucide-react';

const PrivacyPage: React.FC = () => {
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
          <h1 className="font-serif text-4xl md:text-5xl font-bold text-navy-900 mb-4 tracking-tight text-center">Privacy Policy</h1>
          <p className="text-navy-600 mb-12 text-center">Last updated: July 1, 2026</p>

          <section className="mb-12">
            <h2 className="font-serif text-2xl font-semibold text-navy-800 mt-8 mb-4">1. What We Collect</h2>
            <p className="text-navy-700 leading-relaxed mb-4">
              When you use Nyaya, we may collect:
            </p>
            <ul className="list-disc pl-6 text-navy-700 space-y-2 mb-4">
              <li><strong>Queries:</strong> The questions you submit are sent to our LLM provider (NVIDIA) to generate answers and are not stored on our servers.</li>
              <li><strong>Usage metrics:</strong> Anonymized performance data (response time, error rates) for system improvement.</li>
            </ul>
          </section>

          <section className="mb-12">
            <h2 className="font-serif text-2xl font-semibold text-navy-800 mt-8 mb-4">2. Uploaded Documents</h2>
            <p className="text-navy-700 leading-relaxed mb-4">
              Any PDF you upload is processed entirely in your browser session:
            </p>
            <ul className="list-disc pl-6 text-navy-700 space-y-2 mb-4">
              <li>Extracted text and vector embeddings exist only in server memory.</li>
              <li>They are never written to disk or stored persistently.</li>
              <li>They are automatically deleted after 30 minutes of inactivity.</li>
              <li>No uploaded document content is shared with other users or used for training.</li>
            </ul>
          </section>

          <section className="mb-12">
            <h2 className="font-serif text-2xl font-semibold text-navy-800 mt-8 mb-4">3. Third-Party Services</h2>
            <p className="text-navy-700 leading-relaxed mb-4">
              Queries are processed through NVIDIA's OpenAI-compatible API. Your query text passes through their systems but is not used for model training. The underlying legal documents (Constitution, IPC, BNS, CrCP) are public domain.
            </p>
          </section>

          <section className="mb-12">
            <h2 className="font-serif text-2xl font-semibold text-navy-800 mt-8 mb-4">4. Data Security</h2>
            <p className="text-navy-700 leading-relaxed mb-4">
              No uploaded documents or query history are stored on our servers. Because we do not persist user data, there is no risk of data breach exposing your uploaded files. We recommend avoiding submission of personally identifiable information in queries as a general best practice.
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

export default PrivacyPage;
