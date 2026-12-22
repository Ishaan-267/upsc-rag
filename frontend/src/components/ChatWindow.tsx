import { FormEvent, useEffect, useRef, useState } from "react";
import { Loader2, SendHorizontal, Sparkles } from "lucide-react";
import type { ChatResponse } from "../types/api";
import { AnswerCard } from "./AnswerCard";

export interface ChatTurn {
  id: string;
  query: string;
  response?: ChatResponse;
  error?: string;
}

interface ChatWindowProps {
  turns: ChatTurn[];
  selectedTurnId: string | null;
  activeCitationIndex: number | null;
  loading: boolean;
  onSubmitQuery: (query: string) => void;
  onSelectTurn: (turnId: string) => void;
  onCitationClick: (turnId: string, citationIndex: number) => void;
}

const STARTER_PROMPTS = [
  "Explain Article 356 and recent Centre-State developments",
  "How does RBI use Repo Rate to curb inflation?",
  "Give a Mains-ready structure on cooperative federalism with PYQs",
];

export function ChatWindow({
  turns,
  selectedTurnId,
  activeCitationIndex,
  loading,
  onSubmitQuery,
  onSelectTurn,
  onCitationClick,
}: ChatWindowProps) {
  const [input, setInput] = useState("");
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns.length, loading]);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = input.trim();
    if (trimmed.length < 2 || loading) return;
    onSubmitQuery(trimmed);
    setInput("");
  };

  return (
    <div className="flex h-full flex-col rounded-2xl border border-stone-200 bg-stone-50/70 shadow-sm">
      {/* Message Thread */}
      <div className="flex-1 space-y-5 overflow-y-auto p-4 sm:p-5">
        {turns.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center py-8 text-center">
            <div className="mb-3 inline-flex items-center gap-1.5 rounded-full border border-indigo-200 bg-indigo-50 px-3 py-1 text-xs font-medium text-indigo-800">
              <Sparkles className="h-3.5 w-3.5" />
              Strict Citation-Grounded UPSC Research
            </div>
            <h2 className="max-w-lg font-serif text-xl font-semibold text-slate-900">
              Connect NCERT Foundations with Official PIB/PRS Updates &amp; PYQs
            </h2>
            <p className="mt-2 max-w-md text-xs leading-5 text-slate-500">
              Every factual claim, constitutional article, and policy figure is strictly cited
              against local Qdrant hybrid retrieval. Out-of-corpus questions are refused rather than
              hallucinated.
            </p>

            <div className="mt-6 flex max-w-xl flex-wrap justify-center gap-2">
              {STARTER_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  disabled={loading}
                  onClick={() => onSubmitQuery(prompt)}
                  className="rounded-xl border border-stone-200 bg-white px-3.5 py-2 text-left text-xs font-medium text-slate-700 shadow-sm transition hover:border-indigo-300 hover:bg-indigo-50/60 hover:text-indigo-950 disabled:opacity-50"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          turns.map((turn) => {
            const isSelected = turn.id === selectedTurnId;
            return (
              <div
                key={turn.id}
                onClick={() => onSelectTurn(turn.id)}
                className={`space-y-2.5 rounded-2xl p-1 transition ${
                  isSelected ? "ring-1 ring-indigo-200" : ""
                }`}
              >
                {/* User Query Bubble */}
                <div className="flex justify-end">
                  <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-indigo-950 px-4 py-2.5 text-sm text-white shadow-sm">
                    {turn.query}
                  </div>
                </div>

                {/* Assistant Answer or Error */}
                {turn.response ? (
                  <AnswerCard
                    response={turn.response}
                    activeCitationIndex={isSelected ? activeCitationIndex : null}
                    onCitationClick={(idx) => onCitationClick(turn.id, idx)}
                  />
                ) : turn.error ? (
                  <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
                    <strong>Request Error:</strong> {turn.error}
                  </div>
                ) : (
                  <div className="flex items-center gap-2 rounded-2xl border border-stone-200 bg-white px-4 py-4 text-xs text-slate-500">
                    <Loader2 className="h-4 w-4 animate-spin text-indigo-700" />
                    Running hybrid Dense + BM25 retrieval, cross-encoder reranking &amp; grounded
                    synthesis…
                  </div>
                )}
              </div>
            );
          })
        )}
        <div ref={endRef} />
      </div>

      {/* Prompt Input Bar */}
      <form
        onSubmit={handleSubmit}
        className="border-t border-stone-200 bg-white p-3 sm:rounded-b-2xl"
      >
        <div className="flex items-center gap-2">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a UPSC Prelims/Mains question (e.g., Article 356, RBI Repo Rate, Finance Commission)…"
            className="flex-1 rounded-xl border border-stone-300 bg-stone-50 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-indigo-500 focus:bg-white focus:outline-none focus:ring-2 focus:ring-indigo-100"
            disabled={loading}
          />
          <button
            type="submit"
            disabled={loading || input.trim().length < 2}
            className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-950 px-4 py-2.5 text-sm font-medium text-white shadow-sm transition hover:bg-indigo-900 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <SendHorizontal className="h-4 w-4" />
            )}
            <span className="hidden sm:inline">Ask</span>
          </button>
        </div>
      </form>
    </div>
  );
}
