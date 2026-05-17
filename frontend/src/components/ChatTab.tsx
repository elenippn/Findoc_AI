import { useState, useRef, useEffect } from 'react';
import type { FormEvent } from 'react';
import { Send, Bot, User, Loader2, Info, CheckCircle2, FileText, ShieldAlert } from 'lucide-react';

interface DocumentItem {
  id: number;
  filename: string;
  created_at?: string;
}

interface Source {
  filename: string;
  document_label?: string;
  score?: number;
  chunk_type?: string;
  field_name?: string;
  line_item_id?: string;
  section?: string;
  evidence_image_url?: string;
}

interface Guardrail {
  status: string;
  reason: string;
  top_score?: number;
  generation_mode?: string;
}

interface Message {
  role: 'user' | 'assistant';
  content: string;
  sources?: Source[];
  guardrail?: Guardrail;
}

interface ChatTabProps {
  documents: DocumentItem[];
}

const suggestedQuestions = [
  'Ποιο είναι το συνολικό ποσό για το invoice 12847181;',
  'Ποιος είναι ο προμηθευτής στο invoice 12847181;',
  'Υπάρχει χρέωση για Cuisinart Stainless Steel Electric;',
  'Ποιος είναι ο CEO της εταιρείας;',
];

const ChatTab = ({ documents }: ChatTabProps) => {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages]);

  const submitQuestion = async (question: string) => {
    const cleanQuestion = question.trim();
    if (!cleanQuestion || loading) return;

    const userMessage: Message = { role: 'user', content: cleanQuestion };
    const nextMessages = [...messages, userMessage];
    setMessages(nextMessages);
    setInput('');
    setLoading(true);

    try {
      const formData = new FormData();
      formData.append('query', cleanQuestion);
      formData.append('history', JSON.stringify(messages));

      const response = await fetch('http://localhost:8000/chat', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`Chat request failed with status ${response.status}`);
      }

      const data = await response.json();
      const botMessage: Message = {
        role: 'assistant',
        content: data.answer,
        sources: Array.isArray(data.sources) ? data.sources : [],
        guardrail: data.guardrail,
      };
      setMessages((prev) => [...prev, botMessage]);
    } catch (error) {
      console.error('Chat error:', error);
      const errorMessage: Message = {
        role: 'assistant',
        content: 'Δεν μπόρεσα να συνδεθώ με τον agent αυτή τη στιγμή. Έλεγξε ότι το backend τρέχει και δοκίμασε ξανά.',
      };
      setMessages((prev) => [...prev, errorMessage]);
    } finally {
      setLoading(false);
    }
  };

  const handleSend = (e?: FormEvent) => {
    e?.preventDefault();
    void submitQuestion(input);
  };

  if (documents.length === 0) {
    return (
      <div className="flex h-full flex-col items-center justify-center text-center">
        <div className="max-w-md rounded-lg border border-gray-100 bg-white p-8 shadow-sm">
          <div className="mx-auto mb-6 flex h-16 w-16 items-center justify-center rounded-full bg-[#ECFDF5]">
            <Info className="text-[#10B981]" size={32} />
          </div>
          <h3 className="mb-2 text-xl font-semibold text-[#0F172A]">Upload your first document</h3>
          <p className="text-sm leading-relaxed text-gray-500">
            Add an invoice or receipt from the sidebar. The agent will answer only from the indexed document content.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex h-full overflow-hidden rounded-lg border border-gray-100 bg-white shadow-sm">
      <div className="flex min-w-0 flex-1 flex-col">
        <div ref={scrollRef} className="flex-1 space-y-6 overflow-y-auto bg-gray-50/30 p-6">
          {messages.length === 0 && (
            <div className="flex h-full flex-col items-center justify-center text-center">
              <Bot size={48} className="mb-4 text-gray-300" />
              <p className="font-medium text-gray-600">Ask about totals, suppliers, VAT, dates, or line-item charges.</p>
              <p className="mt-1 max-w-lg text-xs leading-relaxed text-gray-400">
                The answer is grounded in the retrieved document chunks. If the dataset does not support the answer, the agent will say so.
              </p>
            </div>
          )}

          {messages.map((msg, i) => (
            <div key={i} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
              <div className={`flex max-w-[84%] items-start gap-3 ${msg.role === 'user' ? 'flex-row-reverse' : 'flex-row'}`}>
                <div
                  className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg ${
                    msg.role === 'user' ? 'bg-[#0F172A] text-white' : 'border border-gray-200 bg-white text-[#0F172A]'
                  }`}
                >
                  {msg.role === 'user' ? <User size={16} /> : <Bot size={16} />}
                </div>
                <div>
                  <div
                    className={`rounded-2xl px-5 py-3 shadow-sm ${
                      msg.role === 'user'
                        ? 'rounded-tr-none bg-[#0F172A] text-white'
                        : 'rounded-tl-none border border-gray-100 bg-white text-[#0F172A]'
                    }`}
                  >
                    <p className="whitespace-pre-wrap text-sm leading-relaxed">{msg.content}</p>
                  </div>

                  {msg.sources && msg.sources.length > 0 && (
                    <div className="mt-2 space-y-3">
                      <div className="flex flex-wrap gap-2">
                      {msg.sources.map((src, j) => (
                        <span
                          key={`${src.filename}-${j}`}
                          className="inline-flex items-center rounded-md border border-gray-200 bg-white px-2 py-1 text-[10px] font-medium text-gray-500"
                          title={typeof src.score === 'number' ? `Retrieval score: ${src.score}` : undefined}
                        >
                          <FileText size={11} className="mr-1 text-[#10B981]" />
                          {src.document_label || src.filename}
                        </span>
                      ))}
                      </div>
                      {msg.sources
                        .filter((src) => src.evidence_image_url)
                        .slice(0, 2)
                        .map((src, j) => (
                          <div key={`${src.filename}-evidence-${j}`} className="max-w-xl overflow-hidden rounded-lg border border-gray-200 bg-white shadow-sm">
                            <img
                              src={`http://localhost:8000${src.evidence_image_url}`}
                              alt={`Evidence excerpt from ${src.document_label || src.filename}`}
                              className="max-h-56 w-full object-contain bg-gray-50"
                            />
                            <div className="border-t border-gray-100 px-3 py-2 text-[11px] font-medium text-gray-500">
                              Highlighted evidence from {src.document_label || src.filename}
                            </div>
                          </div>
                        ))}
                    </div>
                  )}

                  {msg.guardrail && msg.role === 'assistant' && (
                    <div
                      className={`mt-2 inline-flex items-center rounded-md px-2 py-1 text-[10px] font-medium ${
                        msg.guardrail.status === 'passed'
                          ? 'bg-emerald-50 text-emerald-700'
                          : 'bg-amber-50 text-amber-700'
                      }`}
                    >
                      {msg.guardrail.status === 'passed' ? (
                        <CheckCircle2 size={12} className="mr-1" />
                      ) : (
                        <ShieldAlert size={12} className="mr-1" />
                      )}
                      {msg.guardrail.status === 'passed'
                        ? 'Verified from the provided documents'
                        : 'No reliable match found in the provided documents'}
                    </div>
                  )}
                </div>
              </div>
            </div>
          ))}

          {loading && (
            <div className="flex justify-start">
              <div className="flex items-center space-x-2 text-gray-400">
                <Loader2 className="animate-spin" size={16} />
                <span className="text-xs font-medium">Checking the indexed documents...</span>
              </div>
            </div>
          )}
        </div>

        <div className="border-t border-gray-100 bg-white p-4">
          <form onSubmit={handleSend} className="relative">
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask a question about an invoice or receipt..."
              className="w-full rounded-xl border border-gray-200 bg-[#F8FAFC] py-4 pl-5 pr-14 text-sm transition-all focus:border-transparent focus:outline-none focus:ring-2 focus:ring-[#10B981]"
            />
            <button
              type="submit"
              disabled={!input.trim() || loading}
              aria-label="Send question"
              className={`absolute bottom-2 right-2 top-2 flex items-center justify-center rounded-lg px-4 transition-all ${
                input.trim() && !loading ? 'bg-[#10B981] text-white hover:bg-[#059669]' : 'bg-gray-100 text-gray-400'
              }`}
            >
              <Send size={18} />
            </button>
          </form>
        </div>
      </div>

      <aside className="hidden w-80 shrink-0 border-l border-gray-100 bg-white p-5 lg:block">
        <div className="sticky top-5">
          <p className="text-sm font-semibold text-[#0F172A]">Προτεινόμενες ερωτήσεις</p>
          <div className="mt-4 space-y-2">
            {suggestedQuestions.map((question) => (
              <button
                key={question}
                type="button"
                onClick={() => void submitQuestion(question)}
                disabled={loading}
                className="w-full rounded-lg border border-gray-200 bg-[#F8FAFC] px-4 py-3 text-left text-xs font-medium leading-relaxed text-gray-600 shadow-sm transition-all hover:border-[#10B981] hover:bg-white hover:text-[#0F172A] disabled:cursor-not-allowed disabled:opacity-50"
              >
                {question}
              </button>
            ))}
          </div>
        </div>
      </aside>
    </div>
  );
};

export default ChatTab;
