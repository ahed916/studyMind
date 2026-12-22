import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, pollJob, type ApiDocument, type Course } from "../services/api";
import type { ChatMessage, CourseDocument, DocumentType, QuizResult } from "../types";
import { useAuth } from "./AuthContext";

interface AppContextValue {
  courses: Course[]; documents: CourseDocument[]; messages: ChatMessage[]; quizResults: QuizResult[];
  status: Awaited<ReturnType<typeof api.status>> | null; apiError: string;
  refresh: () => Promise<void>; uploadDocument: (file: File, course?: string, progress?: (text: string) => void, documentType?: DocumentType) => Promise<CourseDocument>; deleteDocument: (id: string) => Promise<void>;
  addMessage: (message: ChatMessage) => void; startConversation: () => void; addQuizResult: (result: QuizResult) => void;
}
const AppContext = createContext<AppContextValue | null>(null);
const toDocument = (doc: ApiDocument): CourseDocument => ({ id: doc.id, name: doc.name, courseId: doc.course, documentType: doc.document_type || "course", uploadedAt: doc.uploadedAt || "", pages: doc.pages, status: doc.status === "indexed" ? "indexed" : "processing", size: doc.size || 0, chunks: doc.chunks });
export function AppProvider({ children }: { children: ReactNode }) {
  const { user, loading: authLoading } = useAuth();
  const [courses, setCourses] = useState<Course[]>([]); const [documents, setDocuments] = useState<CourseDocument[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([]); const [quizResults, setQuizResults] = useState<QuizResult[]>([]);
  const [status, setStatus] = useState<Awaited<ReturnType<typeof api.status>> | null>(null); const [apiError, setApiError] = useState("");
  const refresh = async () => { try { const [c, d, s] = await Promise.all([api.courses(), api.documents(), api.status()]); setCourses(c.courses); setDocuments(d.documents.map(toDocument)); setStatus(s); setApiError(""); } catch (e) { setApiError(e instanceof Error ? e.message : "API inaccessible"); } };
  useEffect(() => { if (!authLoading && user) void refresh(); }, [authLoading, user]);
  useEffect(() => {
    const clear = () => { setCourses([]); setDocuments([]); setMessages([]); setQuizResults([]); setStatus(null); setApiError(""); };
    window.addEventListener("studymind:logout", clear);
    return () => window.removeEventListener("studymind:logout", clear);
  }, []);
  const value = useMemo<AppContextValue>(() => ({ courses, documents, messages, quizResults, status, apiError, refresh,
    async uploadDocument(file, course, progress, documentType = "course") { const job = await api.upload(file, course, documentType); const done = await pollJob(job, (j) => progress?.(`${j.progress.pages_done ?? 0}/${j.progress.pages_total ?? "?"} pages`)); if (done.state !== "done") throw new Error(done.error?.message || "Échec de l’indexation"); await refresh(); const latest = await api.documents(); const doc = latest.documents.find((x) => x.name === file.name && x.document_type === documentType); return doc ? toDocument(doc) : { id: file.name, name: file.name, courseId: String(done.result?.course || course || ""), documentType, uploadedAt: new Date().toISOString(), pages: 0, status: "indexed", size: file.size }; },
    async deleteDocument(id) { await api.removeDocument(id); await refresh(); },
    addMessage(message) { setMessages((current) => [...current, message]); }, startConversation() { setMessages([]); }, addQuizResult(result) { setQuizResults((current) => [result, ...current]); },
  }), [courses, documents, messages, quizResults, status, apiError]);
  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}
export function useApp() { const context = useContext(AppContext); if (!context) throw new Error("useApp doit être utilisé dans AppProvider."); return context; }
