import { Clock, Filter, Layers } from "lucide-react";
import type { QueryMode, SubjectType } from "../types/api";

interface FilterBarProps {
  mode: QueryMode;
  subject: SubjectType | "";
  recencyMonths: number;
  onModeChange: (mode: QueryMode) => void;
  onSubjectChange: (subject: SubjectType | "") => void;
  onRecencyChange: (months: number) => void;
}

const MODE_OPTIONS: { value: QueryMode; label: string }[] = [
  { value: "auto", label: "Auto" },
  { value: "ncert_only", label: "NCERT Only" },
  { value: "current_affairs_only", label: "Current Affairs" },
  { value: "pyq_practice", label: "PYQ Practice" },
];

const SUBJECT_OPTIONS: { value: SubjectType | ""; label: string }[] = [
  { value: "", label: "All Subjects" },
  { value: "polity", label: "Polity (GS2)" },
  { value: "economy", label: "Economy (GS3)" },
  { value: "history", label: "History (GS1)" },
  { value: "geography", label: "Geography (GS1)" },
  { value: "environment", label: "Environment (GS3)" },
  { value: "general", label: "General" },
];

const RECENCY_OPTIONS = [
  { value: 3, label: "3m" },
  { value: 6, label: "6m" },
  { value: 12, label: "12m" },
  { value: 24, label: "24m" },
];

export function FilterBar({
  mode,
  subject,
  recencyMonths,
  onModeChange,
  onSubjectChange,
  onRecencyChange,
}: FilterBarProps) {
  return (
    <div className="border-b border-stone-200 bg-stone-50/90">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
        {/* Mode Selector */}
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-500">
            <Layers className="h-3.5 w-3.5" />
            Mode:
          </span>
          <div className="inline-flex rounded-lg border border-stone-200 bg-white p-0.5 shadow-sm">
            {MODE_OPTIONS.map((opt) => {
              const active = mode === opt.value;
              return (
                <button
                  key={opt.value}
                  type="button"
                  onClick={() => onModeChange(opt.value)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                    active
                      ? "bg-indigo-950 text-white shadow-sm"
                      : "text-slate-600 hover:bg-stone-100 hover:text-slate-900"
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Subject & Recency Controls */}
        <div className="flex flex-wrap items-center gap-3">
          <label className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600">
            <Filter className="h-3.5 w-3.5 text-slate-400" />
            <span>Subject</span>
            <select
              aria-label="Subject filter"
              value={subject}
              onChange={(e) => onSubjectChange(e.target.value as SubjectType | "")}
              className="rounded-lg border border-stone-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-800 shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500"
            >
              {SUBJECT_OPTIONS.map((opt) => (
                <option key={opt.value || "all"} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </label>

          <div className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600">
            <Clock className="h-3.5 w-3.5 text-slate-400" />
            <span>CA Window</span>
            <div className="inline-flex rounded-lg border border-stone-300 bg-white p-0.5 shadow-sm">
              {RECENCY_OPTIONS.map((opt) => {
                const active = recencyMonths === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => onRecencyChange(opt.value)}
                    className={`rounded px-2 py-0.5 text-xs font-medium transition ${
                      active
                        ? "bg-amber-600 text-white"
                        : "text-slate-600 hover:bg-stone-100 hover:text-slate-900"
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
