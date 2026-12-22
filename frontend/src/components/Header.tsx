import { BookOpenCheck, Database, RefreshCw } from "lucide-react";
import type { HealthResponse } from "../types/api";

interface HeaderProps {
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: string | null;
  onRefreshHealth: () => void;
}

export function Header({
  health,
  healthLoading,
  healthError,
  onRefreshHealth,
}: HeaderProps) {
  const isOk = health?.status === "ok" && !healthError;

  return (
    <header className="border-b border-stone-200 bg-white/95 backdrop-blur sticky top-0 z-20">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-950 text-amber-300 shadow-sm">
            <BookOpenCheck className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-base font-semibold tracking-tight text-slate-900 sm:text-lg">
              UPSC RAG Assistant
            </h1>
            <p className="text-xs text-slate-500">
              Grounded NCERT Foundation · Official PIB/PRS Current Affairs · Syllabus &amp; PYQ Linker
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <div
            data-testid="health-badge"
            className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium ${
              healthLoading
                ? "border-stone-200 bg-stone-50 text-slate-600"
                : isOk
                  ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                  : "border-rose-200 bg-rose-50 text-rose-800"
            }`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                healthLoading
                  ? "bg-amber-400 animate-pulse"
                  : isOk
                    ? "bg-emerald-500"
                    : "bg-rose-500"
              }`}
            />
            <Database className="h-3.5 w-3.5 opacity-75" />
            {healthLoading ? (
              <span>Checking Qdrant…</span>
            ) : health ? (
              <span>
                Qdrant{" "}
                <strong className="uppercase">{health.qdrant_mode}</strong>
                {" · "}
                <strong>{health.indexed_points.toLocaleString()}</strong> chunks
              </span>
            ) : (
              <span>Backend unreachable</span>
            )}
          </div>

          <button
            type="button"
            onClick={onRefreshHealth}
            title="Refresh corpus status"
            className="inline-flex h-8 w-8 items-center justify-center rounded-full border border-stone-200 bg-white text-slate-600 transition hover:bg-stone-100 hover:text-slate-900"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${healthLoading ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>
    </header>
  );
}
