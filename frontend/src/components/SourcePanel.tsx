import { useEffect, useRef } from "react";
import {
  BookMarked,
  Calendar,
  ExternalLink,
  FileQuestion,
  Newspaper,
  ShieldCheck,
} from "lucide-react";
import type { Citation } from "../types/api";

interface SourcePanelProps {
  citations: Citation[];
  activeCitationIndex: number | null;
  onSelectCitation: (index: number) => void;
}

export function SourcePanel({
  citations,
  activeCitationIndex,
  onSelectCitation,
}: SourcePanelProps) {
  const cardRefs = useRef<Record<number, HTMLDivElement | null>>({});

  useEffect(() => {
    if (activeCitationIndex == null) return;
    const el = cardRefs.current[activeCitationIndex];
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [activeCitationIndex]);

  const ncertSources = citations.filter((c) => c.source_type === "ncert");
  const caSources = citations.filter((c) => c.source_type === "current_affairs");
  const pyqSources = citations.filter((c) => c.source_type === "pyq");

  if (citations.length === 0) {
    return (
      <aside className="flex h-full flex-col items-center justify-center rounded-2xl border border-dashed border-stone-300 bg-white/70 p-8 text-center">
        <ShieldCheck className="mb-3 h-9 w-9 text-stone-400" />
        <h2 className="text-sm font-semibold text-slate-800">Verified Citations Panel</h2>
        <p className="mt-1.5 max-w-xs text-xs leading-5 text-slate-500">
          Ask a UPSC question to inspect retrieved sources grouped into{" "}
          <span className="font-medium text-indigo-800">NCERT Foundation</span>,{" "}
          <span className="font-medium text-amber-800">Current Affairs</span>, and{" "}
          <span className="font-medium text-emerald-800">Related PYQs</span>.
        </p>
      </aside>
    );
  }

  const renderCard = (citation: Citation, accent: "indigo" | "amber" | "emerald") => {
    const isActive = activeCitationIndex === citation.index;
    const accentClasses = {
      indigo: {
        badge: "bg-indigo-100 text-indigo-900 border-indigo-200",
        ring: "border-indigo-500 ring-2 ring-indigo-200 bg-indigo-50/40",
      },
      amber: {
        badge: "bg-amber-100 text-amber-900 border-amber-200",
        ring: "border-amber-500 ring-2 ring-amber-200 bg-amber-50/40",
      },
      emerald: {
        badge: "bg-emerald-100 text-emerald-900 border-emerald-200",
        ring: "border-emerald-500 ring-2 ring-emerald-200 bg-emerald-50/40",
      },
    }[accent];

    return (
      <div
        key={`${citation.chunk_id}-${citation.index}`}
        ref={(el) => {
          cardRefs.current[citation.index] = el;
        }}
        data-citation-card={citation.index}
        data-active={isActive ? "true" : "false"}
        onClick={() => onSelectCitation(citation.index)}
        className={`cursor-pointer rounded-xl border p-3.5 transition ${
          isActive
            ? `${accentClasses.ring} citation-highlight`
            : "border-stone-200 bg-white hover:border-stone-300"
        }`}
      >
        <div className="mb-2 flex items-start justify-between gap-2">
          <div className="flex items-start gap-2">
            <span
              className={`inline-flex shrink-0 items-center rounded-md border px-1.5 py-0.5 text-[11px] font-bold ${accentClasses.badge}`}
            >
              [{citation.index}]
            </span>
            <h4 className="text-xs font-semibold leading-snug text-slate-900">
              {citation.title}
            </h4>
          </div>
          <span className="shrink-0 rounded bg-stone-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-600">
            {(citation.relevance_score * 100).toFixed(0)}%
          </span>
        </div>

        <p className="text-xs leading-relaxed text-slate-600">{citation.excerpt}</p>

        {/* Source-specific Metadata Footer */}
        <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-500">
          {citation.gs_paper && (
            <span className="rounded bg-slate-100 px-1.5 py-0.5 font-semibold text-slate-700">
              {citation.gs_paper}
            </span>
          )}

          {citation.source_type === "ncert" && (
            <>
              {citation.class_level && (
                <span className="rounded bg-indigo-50 px-1.5 py-0.5 text-indigo-800">
                  Class {citation.class_level}
                </span>
              )}
              {citation.chapter && (
                <span className="truncate max-w-[190px]" title={citation.chapter}>
                  {citation.chapter}
                </span>
              )}
              {citation.page_numbers.length > 0 && (
                <span className="rounded bg-stone-100 px-1.5 py-0.5">
                  p. {citation.page_numbers.join(", ")}
                </span>
              )}
            </>
          )}

          {citation.source_type === "current_affairs" && (
            <>
              {citation.publish_date && (
                <span className="inline-flex items-center gap-1 rounded bg-amber-50 px-1.5 py-0.5 text-amber-900">
                  <Calendar className="h-3 w-3" />
                  {citation.publish_date}
                </span>
              )}
              {citation.source_url && (
                <a
                  href={citation.source_url}
                  target="_blank"
                  rel="noreferrer"
                  onClick={(e) => e.stopPropagation()}
                  className="inline-flex items-center gap-1 font-medium text-indigo-700 hover:underline"
                >
                  Official Release
                  <ExternalLink className="h-3 w-3" />
                </a>
              )}
            </>
          )}

          {citation.source_type === "pyq" && citation.exam_year && (
            <span className="rounded bg-emerald-50 px-1.5 py-0.5 font-medium text-emerald-800">
              UPSC {citation.exam_year}
            </span>
          )}
        </div>
      </div>
    );
  };

  return (
    <aside className="flex h-full flex-col gap-5 overflow-y-auto pr-1">
      {/* Section 1: NCERT Foundation */}
      <section>
        <div className="mb-2 flex items-center justify-between">
          <h3 className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-indigo-950">
            <BookMarked className="h-3.5 w-3.5 text-indigo-700" />
            NCERT Foundation
          </h3>
          <span className="text-[11px] text-slate-400">{ncertSources.length}</span>
        </div>
        {ncertSources.length > 0 ? (
          <div className="space-y-2.5">
            {ncertSources.map((c) => renderCard(c, "indigo"))}
          </div>
        ) : (
          <p className="rounded-lg border border-dashed border-stone-200 px-3 py-2 text-xs text-slate-400">
            No NCERT citations in this answer.
          </p>
        )}
      </section>

      {/* Section 2: Current Affairs */}
      <section>
        <div className="mb-2 flex items-center justify-between">
          <h3 className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-amber-950">
            <Newspaper className="h-3.5 w-3.5 text-amber-700" />
            Current Affairs
          </h3>
          <span className="text-[11px] text-slate-400">{caSources.length}</span>
        </div>
        {caSources.length > 0 ? (
          <div className="space-y-2.5">
            {caSources.map((c) => renderCard(c, "amber"))}
          </div>
        ) : (
          <p className="rounded-lg border border-dashed border-stone-200 px-3 py-2 text-xs text-slate-400">
            No PIB / PRS current affairs citations in this answer.
          </p>
        )}
      </section>

      {/* Section 3: Related PYQs */}
      <section>
        <div className="mb-2 flex items-center justify-between">
          <h3 className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-emerald-950">
            <FileQuestion className="h-3.5 w-3.5 text-emerald-700" />
            Related PYQs
          </h3>
          <span className="text-[11px] text-slate-400">{pyqSources.length}</span>
        </div>
        {pyqSources.length > 0 ? (
          <div className="space-y-2.5">
            {pyqSources.map((c) => renderCard(c, "emerald"))}
          </div>
        ) : (
          <p className="rounded-lg border border-dashed border-stone-200 px-3 py-2 text-xs text-slate-400">
            No related UPSC PYQs linked for this query.
          </p>
        )}
      </section>
    </aside>
  );
}
