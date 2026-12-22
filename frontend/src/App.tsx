import { useCallback, useEffect, useMemo, useState } from "react";
import { BookOpen, MessageSquare } from "lucide-react";
import { Header } from "./components/Header";
import { FilterBar } from "./components/FilterBar";
import { ChatWindow, type ChatTurn } from "./components/ChatWindow";
import { SourcePanel } from "./components/SourcePanel";
import { fetchHealth, postChat } from "./services/apiClient";
import type { HealthResponse, QueryMode, SubjectType } from "./types/api";

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState<boolean>(true);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [mode, setMode] = useState<QueryMode>("auto");
  const [subject, setSubject] = useState<SubjectType | "">("");
  const [recencyMonths, setRecencyMonths] = useState<number>(12);

  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [selectedTurnId, setSelectedTurnId] = useState<string | null>(null);
  const [activeCitationIndex, setActiveCitationIndex] = useState<number | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [mobileTab, setMobileTab] = useState<"chat" | "sources">("chat");

  const loadHealth = useCallback(async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : "Health check failed");
    } finally {
      setHealthLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadHealth();
  }, [loadHealth]);

  const activeTurn = useMemo(() => {
    if (!turns.length) return null;
    if (selectedTurnId) {
      const found = turns.find((t) => t.id === selectedTurnId);
      if (found) return found;
    }
    return turns[turns.length - 1];
  }, [turns, selectedTurnId]);

  const activeCitations = activeTurn?.response?.citations ?? [];

  const handleSubmitQuery = async (query: string) => {
    const turnId = `turn-${Date.now()}`;
    setTurns((prev) => [...prev, { id: turnId, query }]);
    setSelectedTurnId(turnId);
    setActiveCitationIndex(null);
    setLoading(true);

    try {
      const response = await postChat({
        query,
        mode,
        subject_filter: subject === "" ? null : subject,
        recency_months: recencyMonths,
      });
      setTurns((prev) =>
        prev.map((t) => (t.id === turnId ? { ...t, response } : t))
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to fetch answer";
      setTurns((prev) =>
        prev.map((t) => (t.id === turnId ? { ...t, error: msg } : t))
      );
    } finally {
      setLoading(false);
    }
  };

  const handleCitationClick = (turnId: string, citationIndex: number) => {
    setSelectedTurnId(turnId);
    setActiveCitationIndex(citationIndex);
    setMobileTab("sources");
  };

  return (
    <div className="flex min-h-screen flex-col bg-stone-50">
      <Header
        health={health}
        healthLoading={healthLoading}
        healthError={healthError}
        onRefreshHealth={() => void loadHealth()}
      />

      <FilterBar
        mode={mode}
        subject={subject}
        recencyMonths={recencyMonths}
        onModeChange={setMode}
        onSubjectChange={setSubject}
        onRecencyChange={setRecencyMonths}
      />

      {/* Mobile Tab Switcher */}
      <div className="border-b border-stone-200 bg-white px-4 py-2 lg:hidden">
        <div className="grid grid-cols-2 gap-2 rounded-xl bg-stone-100 p-1">
          <button
            type="button"
            onClick={() => setMobileTab("chat")}
            className={`inline-flex items-center justify-center gap-1.5 rounded-lg py-1.5 text-xs font-semibold transition ${
              mobileTab === "chat"
                ? "bg-white text-indigo-950 shadow-sm"
                : "text-slate-600"
            }`}
          >
            <MessageSquare className="h-3.5 w-3.5" />
            Research Chat
          </button>
          <button
            type="button"
            onClick={() => setMobileTab("sources")}
            className={`inline-flex items-center justify-center gap-1.5 rounded-lg py-1.5 text-xs font-semibold transition ${
              mobileTab === "sources"
                ? "bg-white text-indigo-950 shadow-sm"
                : "text-slate-600"
            }`}
          >
            <BookOpen className="h-3.5 w-3.5" />
            Sources ({activeCitations.length})
          </button>
        </div>
      </div>

      {/* Main 2-Column Academic Workspace */}
      <main className="mx-auto grid w-full max-w-[1440px] flex-1 grid-cols-1 gap-5 p-4 sm:p-6 lg:grid-cols-12">
        <div
          className={`h-[calc(100vh-195px)] min-h-[520px] lg:col-span-7 xl:col-span-8 ${
            mobileTab === "chat" ? "block" : "hidden lg:block"
          }`}
        >
          <ChatWindow
            turns={turns}
            selectedTurnId={activeTurn?.id ?? null}
            activeCitationIndex={activeCitationIndex}
            loading={loading}
            onSubmitQuery={(q) => void handleSubmitQuery(q)}
            onSelectTurn={(id) => {
              if (id !== selectedTurnId) {
                setSelectedTurnId(id);
                setActiveCitationIndex(null);
              }
            }}
            onCitationClick={handleCitationClick}
          />
        </div>

        <div
          className={`h-[calc(100vh-195px)] min-h-[520px] lg:col-span-5 xl:col-span-4 ${
            mobileTab === "sources" ? "block" : "hidden lg:block"
          }`}
        >
          <SourcePanel
            citations={activeCitations}
            activeCitationIndex={activeCitationIndex}
            onSelectCitation={(idx) => setActiveCitationIndex(idx)}
          />
        </div>
      </main>
    </div>
  );
}
