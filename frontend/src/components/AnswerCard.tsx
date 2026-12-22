import React from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AlertTriangle, CheckCircle2, Clock, Coins, Sparkles } from "lucide-react";
import type { ChatResponse, Citation, QueryIntent } from "../types/api";

interface AnswerCardProps {
  response: ChatResponse;
  activeCitationIndex: number | null;
  onCitationClick: (index: number) => void;
}

const INTENT_LABELS: Record<QueryIntent, { label: string; style: string }> = {
  static: {
    label: "Static NCERT",
    style: "border-indigo-200 bg-indigo-50 text-indigo-800",
  },
  current_affairs: {
    label: "Current Affairs",
    style: "border-amber-200 bg-amber-50 text-amber-900",
  },
  hybrid: {
    label: "Hybrid (Static + CA)",
    style: "border-violet-200 bg-violet-50 text-violet-900",
  },
  pyq_practice: {
    label: "PYQ Practice",
    style: "border-emerald-200 bg-emerald-50 text-emerald-900",
  },
};

function injectCitationPills(
  node: React.ReactNode,
  validIndices: Set<number>,
  activeCitationIndex: number | null,
  onCitationClick: (index: number) => void,
  keyPrefix = "c"
): React.ReactNode {
  if (typeof node === "string") {
    const parts = node.split(/(\[\d+(?:\s*,\s*\d+)*\])/g);
    if (parts.length === 1) return node;
    return parts.map((part, idx) => {
      const match = part.match(/^\[(\d+(?:\s*,\s*\d+)*)\]$/);
      if (!match) {
        return <React.Fragment key={`${keyPrefix}-${idx}`}>{part}</React.Fragment>;
      }
      const nums = match[1].split(",").map((s) => Number(s.trim()));
      const validNums = nums.filter((n) => validIndices.has(n));
      if (validNums.length === 0) {
        return <React.Fragment key={`${keyPrefix}-${idx}`}>{part}</React.Fragment>;
      }
      return (
        <React.Fragment key={`${keyPrefix}-${idx}`}>
          {validNums.map((citationNum) => {
            const isActive = activeCitationIndex === citationNum;
            return (
              <button
                key={`${keyPrefix}-${idx}-${citationNum}`}
                type="button"
                data-citation-pill={citationNum}
                onClick={(e) => {
                  e.stopPropagation();
                  onCitationClick(citationNum);
                }}
                title={`Jump to Source [${citationNum}]`}
                className={`mx-0.5 inline-flex items-center rounded-md border px-1.5 py-0.5 align-baseline text-[11px] font-semibold leading-none transition ${
                  isActive
                    ? "border-indigo-700 bg-indigo-700 text-white shadow-sm"
                    : "border-indigo-200 bg-indigo-50 text-indigo-800 hover:border-indigo-400 hover:bg-indigo-100"
                }`}
              >
                [{citationNum}]
              </button>
            );
          })}
        </React.Fragment>
      );
    });
  }

  if (Array.isArray(node)) {
    return node.map((child, idx) => (
      <React.Fragment key={`${keyPrefix}-arr-${idx}`}>
        {injectCitationPills(
          child,
          validIndices,
          activeCitationIndex,
          onCitationClick,
          `${keyPrefix}-${idx}`
        )}
      </React.Fragment>
    ));
  }

  if (React.isValidElement<{ children?: React.ReactNode }>(node) && node.props.children) {
    return React.cloneElement(node, {
      children: injectCitationPills(
        node.props.children,
        validIndices,
        activeCitationIndex,
        onCitationClick,
        `${keyPrefix}-el`
      ),
    });
  }

  return node;
}

export function AnswerCard({
  response,
  activeCitationIndex,
  onCitationClick,
}: AnswerCardProps) {
  const validIndices = new Set<number>(response.citations.map((c: Citation) => c.index));
  const intentMeta = INTENT_LABELS[response.query_intent];

  const wrap = (children: React.ReactNode) =>
    injectCitationPills(children, validIndices, activeCitationIndex, onCitationClick);

  return (
    <div className="rounded-2xl border border-stone-200 bg-white p-5 shadow-sm">
      {/* Un-grounded Refusal Banner */}
      {!response.grounded && (
        <div
          role="alert"
          className="mb-4 flex items-start gap-2.5 rounded-xl border border-amber-300 bg-amber-50 px-3.5 py-3 text-xs text-amber-950"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
          <div>
            <p className="font-semibold">Unverified / Out-of-Corpus Refusal</p>
            <p className="mt-0.5 text-amber-900/90">
              Retrieved chunks fell below the cross-encoder grounding threshold. Answer generation
              was halted to prevent hallucinations.
            </p>
          </div>
        </div>
      )}

      {/* Metadata Badges Row */}
      <div className="mb-4 flex flex-wrap items-center gap-1.5 border-b border-stone-100 pb-3 text-[11px] font-medium">
        <span
          className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 ${intentMeta.style}`}
        >
          <Sparkles className="h-3 w-3" />
          {intentMeta.label}
        </span>

        {response.grounded && (
          <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-emerald-800">
            <CheckCircle2 className="h-3 w-3" />
            Grounded ({response.citations.length})
          </span>
        )}

        {response.gs_papers.map((paper) => (
          <span
            key={paper}
            className="rounded-full border border-slate-200 bg-slate-100 px-2.5 py-0.5 font-semibold text-slate-700"
          >
            {paper}
          </span>
        ))}

        <div className="ml-auto flex items-center gap-2 text-slate-500">
          <span className="inline-flex items-center gap-1">
            <Clock className="h-3 w-3" />
            {response.latency_ms} ms
          </span>
          <span className="inline-flex items-center gap-1">
            <Coins className="h-3 w-3" />
            ${response.estimated_cost_usd.toFixed(5)}
          </span>
        </div>
      </div>

      {/* Rendered Markdown Answer with Interactive Citation Pills */}
      <div className="space-y-3 text-sm leading-relaxed text-slate-800">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          components={{
            h1: ({ children }) => (
              <h2 className="mt-3 text-base font-bold text-slate-900">{wrap(children)}</h2>
            ),
            h2: ({ children }) => (
              <h3 className="mt-3 text-sm font-bold uppercase tracking-wide text-indigo-950">
                {wrap(children)}
              </h3>
            ),
            h3: ({ children }) => (
              <h4 className="mt-3 border-l-2 border-indigo-600 pl-2.5 text-sm font-semibold text-slate-900">
                {wrap(children)}
              </h4>
            ),
            p: ({ children }) => <p className="leading-7 text-slate-800">{wrap(children)}</p>,
            ul: ({ children }) => <ul className="list-disc space-y-1.5 pl-5">{children}</ul>,
            ol: ({ children }) => <ol className="list-decimal space-y-1.5 pl-5">{children}</ol>,
            li: ({ children }) => <li className="leading-6 text-slate-800">{wrap(children)}</li>,
            strong: ({ children }) => (
              <strong className="font-semibold text-slate-950">{wrap(children)}</strong>
            ),
            blockquote: ({ children }) => (
              <blockquote className="border-l-2 border-stone-300 pl-3 italic text-slate-600">
                {wrap(children)}
              </blockquote>
            ),
          }}
        >
          {response.answer}
        </ReactMarkdown>
      </div>
    </div>
  );
}
