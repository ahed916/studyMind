import type { DocumentType } from "../types";

const base = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/$/, "");
const authBase = base.startsWith("/") ? "" : base;
let refreshPromise: Promise<boolean> | null = null;
let pendingQuizSnapshot: unknown = null;
const activePolls = new Set<AbortController>();
function csrfToken(): string { const match = document.cookie.match(/(?:^|;\s*)csrf_token=([^;]*)/); return match ? decodeURIComponent(match[1]) : ""; }
function accessTokenExpiry(): number | null { const match = document.cookie.match(/(?:^|;\s*)access_token=([^;]*)/); if (!match) return null; try { const part = decodeURIComponent(match[1]).split('.')[1]; return Number(JSON.parse(atob(part.replace(/-/g, '+').replace(/_/g, '/'))).exp) || null; } catch { return null; } }
function isMutation(method = "GET") { return ["POST", "PUT", "PATCH", "DELETE"].includes(method.toUpperCase()); }
async function renewSession(): Promise<boolean> {
  if (!refreshPromise) refreshPromise = fetch(`${authBase}/auth/refresh`, { method: "POST", credentials: "include", headers: { "X-CSRF-Token": csrfToken() } }).then((response) => response.ok).catch(() => false).finally(() => { refreshPromise = null; });
  return refreshPromise;
}

export interface ApiError extends Error { code: string; status: number; retryAfter?: number }
export function apiErrorMessage(code: string, status: number, fallback = "Une erreur est survenue.", path = ""): string {
  if (code === "user_job_running") return "Une génération est déjà en cours. Patientez ou réessayez dans un instant.";
  if (code === "job_timeout" || code === "job_cancelled") return "La génération a été interrompue. Vous pouvez relancer.";
  if (status === 429 || code === "job_capacity_reached" || code === "rate_limit") return "Le service est très sollicité. Réessayez dans quelques instants.";
  if (code === "model_unavailable" || code === "ollama_unavailable") return "Ollama ne répond pas. Démarrez Ollama puis réessayez.";
  if (code === "network_error") return "API StudyMind inaccessible. Vérifiez que le serveur est démarré.";
  if (status === 404 || status === 405) return "Route d'import introuvable (erreur de configuration).";
  if (status === 401) return "Session expirée. Reconnectez-vous.";
  if (status === 413) return "Fichier trop volumineux (20 Mo max).";
  if (status >= 500) return "Erreur serveur. Réessayez plus tard.";
  if (["no_documents", "no_reference", "no_usable_passages"].includes(code)) return "Aucun document indexé ne permet de répondre pour ce cours.";
  if (["invalid_json", "schema_validation", "job_failed"].includes(code)) return "Le modèle n’a pas produit une réponse exploitable après une nouvelle tentative. Réessayez.";
  if (code === "grading_unavailable" || code === "internal_error") return "La correction est temporairement indisponible. Réessayez.";
  if (status === 404) return "Question introuvable. Régénérez le quiz puis réessayez.";
  if (status === 422 && path === "/grade") return "Format de soumission invalide : student_answer doit être une chaîne. Vérifiez la réponse puis réessayez.";
  if (status === 422) {
    try {
      const loc = (JSON.parse(fallback).detail as Array<{ loc?: unknown[] }> | undefined)?.[0]?.loc;
      const field = loc && loc.length ? loc[loc.length - 1] : undefined;
      if (typeof field === "string") return `Format invalide : champ '${field}' manquant ou incorrect.`;
    } catch { /* regular fallback */ }
  }
  if (code === "validation_error") return "Vérifiez les informations saisies.";
  return fallback;
}
async function request<T>(path: string, init?: RequestInit, retried = false): Promise<T> {
  if (!path.startsWith("/auth/") && !retried) { const exp = accessTokenExpiry(); if (exp && exp < Math.floor(Date.now() / 1000) + 45) await renewSession(); }
  let response: Response;
  const headers = new Headers(init?.headers);
  if (isMutation(init?.method)) { const csrf = csrfToken(); if (csrf) headers.set("X-CSRF-Token", csrf); }
  const requestBase = path.startsWith("/auth/") ? authBase : base;
  try { response = await fetch(`${requestBase}${path}`, { ...init, headers, credentials: "include" }); }
  catch { throw Object.assign(new Error("API StudyMind inaccessible. Vérifiez que le serveur est démarré."), { code: "network_error", status: 0 }) as ApiError; }
  const noRefresh = ["/auth/login", "/auth/register", "/auth/refresh"];
  if (response.status === 401 && !retried && !noRefresh.includes(path)) {
    if (await renewSession()) return request<T>(path, init, true);
    window.dispatchEvent(new CustomEvent("studymind:session-expired"));
    throw Object.assign(new Error("Votre session a expiré. Reconnectez-vous pour continuer."), { code: "session_expired", status: 401 }) as ApiError;
  }
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const code = payload.error_code || "api_error";
    const detail = Array.isArray(payload.detail)
      ? (() => { const item = payload.detail[0]; const loc = Array.isArray(item?.loc) ? item.loc : []; const field = loc[loc.length - 1]; return typeof field === "string" ? `champ '${field}' manquant` : "Requête invalide."; })()
      : (typeof payload.detail === "string" ? payload.detail : typeof payload.message === "string" ? payload.message : "Requête invalide.");
    let message = path.startsWith("/auth/") ? payload.message || `Erreur API (${response.status}).` : apiErrorMessage(code, response.status, detail, path);
    const retryAfter = Number(response.headers.get("Retry-After"));
    if (path.startsWith("/auth/") && retryAfter > 0 && !message.match(/\d/)) message += ` Réessayez dans ${retryAfter} secondes.`;
    throw Object.assign(new Error(message), { code, status: response.status, retryAfter: retryAfter || undefined }) as ApiError;
  }
  return payload as T;
}
const json = (body: unknown): RequestInit => ({ method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
export interface Course { course: string; documents: { id: string; name: string }[] }
export interface WeakTopic { notion: string; box: number; due_at: string; attempts: number; correct: number; mastery: number; last_score: number | null }
export interface StudyPlanActivity { activity: "relecture" | "quiz" | "correction"; minutes: number }
export interface StudyPlanDay { date: string; minutes: number; focus: "notions" | "consolidation" | "general_review"; notions: string[]; activities: StudyPlanActivity[] }
export interface StudyPlan { course: string; exam_date: string; minutes_per_day: number; has_results: boolean; days: StudyPlanDay[] }
export interface ApiStats { attempts: number; mean_score: number | null; per_doc: { doc: string; attempts: number; mean_score: number | null }[]; weakest_pages: { doc: string; page: number; attempts: number; mean_score: number }[] }
export interface ApiDocument { id: string; name: string; course: string; document_type: DocumentType; uploadedAt: string | null; pages: number; chunks: number; size: number | null; status: string }
export interface ApiQuestion { question_id: string; position: number; type: "mcq" | "short"; prompt: string; options: string[] | null }
export interface Job { job_id: string; state: "queued" | "running" | "done" | "error" | "cancelled"; progress: { produced?: number; requested?: number; attempts?: number; pages_done?: number; pages_total?: number }; result?: Record<string, unknown>; error?: { message: string; error_code: string } }
export interface Grade { status: "graded" | "empty" | "no_reference" | "error"; score: number | null; max_score: number; feedback: string; expected_answer?: string; explanation?: string; relevant_passage?: string; source?: { doc: string; page: number }; verified_points?: { point: string; label: string }[]; approximate?: boolean; message?: string }
export interface AuthUser { id: string; email: string; display_name: string | null }
export interface ConversationMessage { id: string; question: string; answer: string; sources: unknown[]; course?: string | null; createdAt: string }
export interface Conversation { id: string; title: string; course?: string | null; createdAt: string; updatedAt: string; messages: ConversationMessage[] }
export const api = {
  csrf: () => request<{ status: string }>("/auth/csrf"),
  authMe: () => request<{ user: AuthUser }>("/auth/me"),
  login: (email: string, password: string) => request<{ user: AuthUser }>("/auth/login", json({ email, password })),
  register: (email: string, password: string, display_name?: string) => request<{ user: AuthUser }>("/auth/register", json({ email, password, display_name })),
  logout: () => request<{ status: string }>("/auth/logout", { method: "POST" }),
  logoutAll: () => request<{ status: string }>("/auth/logout-all", { method: "POST" }),
  changePassword: (current_password: string, new_password: string) => request<{ status: string }>("/auth/change-password", json({ current_password, new_password })),
  courses: () => request<{ courses: Course[] }>("/courses"),
  weakTopics: (course: string, includeAll = false) => request<{ course: string; topics: WeakTopic[] }>(`/weak-topics?course=${encodeURIComponent(course)}${includeAll ? "&include_all=true" : ""}`),
  createStudyPlan: (course: string, exam_date: string, minutes_per_day: number) => request<StudyPlan>("/study-plan", json({ course, exam_date, minutes_per_day })),
  documents: () => request<{ documents: ApiDocument[] }>("/documents"),
  status: () => request<{ provider: string; model: string; collection: string; ollama_reachable: boolean; chunk_count: number }>("/status"),
  ask: (question: string, course?: string, conversationId?: string, documentType?: DocumentType) => request<any>("/ask", json({ question, course, conversation_id: conversationId, document_type: documentType })),
  upload: async (file: File, course?: string, documentType: DocumentType = "course") => { const form = new FormData(); form.append("file", file); if (course?.trim()) form.append("course", course.trim()); form.append("document_type", documentType); const job = await request<{job_id:string}>("/documents", { method: "POST", body: form }); return job.job_id; },
  conversations: () => request<{ conversations: Conversation[] }>("/conversations"),
  createConversation: () => request<{ conversation: Conversation }>("/conversations", { method: "POST" }),
  conversation: (id: string) => request<{ conversation: Conversation }>("/conversations/" + encodeURIComponent(id)),
  deleteConversation: (id: string) => request<{ status: string }>("/conversations/" + encodeURIComponent(id), { method: "DELETE" }),
  removeDocument: (id: string) => request(`/documents/${encodeURIComponent(id)}`, { ...json({ confirm: true }), method: "DELETE" }),
  generate: (course: string, doc: string | undefined, n: number, types: "mixed" | "mcq" | "short", lang: "fr" | "en", exclude_questions: string[] = [], exclude_passage_ids: string[] = []) => request<{job_id:string}>("/quizzes", json({ course, doc, n, types, lang, exclude_questions, exclude_passage_ids })),
  job: (id: string) => request<Job>(`/jobs/${id}`),
  cancelJob: (id: string) => request<{ status: string }>(`/jobs/${id}/cancel`, { method: "POST" }),
  grade: (question_id: string, answer: string, _type: string) => request<Grade>("/grade", json({ question_id, student_answer: answer })),
  freeGrade: (course: string, doc: string | undefined, question: string, answer: string) => request<Grade>("/grade/free", json({ course, doc, question, answer })),
  history: () => request<any>("/history?limit=100&offset=0"),
  stats: () => request<ApiStats>("/stats?limit=100&offset=0"),
  summary: (id: string) => request<any>(`/quizzes/${id}/summary`),
};
export function storeQuizSnapshot(snapshot: unknown) { pendingQuizSnapshot = snapshot; }
export function takeQuizSnapshot<T>() { const value = pendingQuizSnapshot as T | null; pendingQuizSnapshot = null; return value; }
export function cancelAllPolling() { activePolls.forEach((controller) => controller.abort()); activePolls.clear(); }
export const demoApi = {
  searchCourse: async ({ question, courseId }: { question: string; courseId?: string }) => {
    const r = await api.ask(question, courseId);
    return { answer: r.answer, retrievedChunks: r.retrievedChunks, similarity: r.similarity, insufficient: r.insufficient, citations: (r.citations || []).map((c: any) => ({ documentId: c.doc, documentName: c.doc, courseName: c.course, page: c.page, similarity: c.similarity, excerpt: c.excerpt })) };
  },
  gradeAnswer: ({ courseId, documentId, question, answer }: { courseId: string; documentId: string; question: string; answer: string }) => api.freeGrade(courseId, documentId, question, answer),
};
export const pollJob = async (id: string, onProgress?: (job: Job) => void): Promise<Job> => {
  const controller = new AbortController(); activePolls.add(controller);
  try {
    while (!controller.signal.aborted) {
      const job = await request<Job>(`/jobs/${id}`, { signal: controller.signal }); onProgress?.(job);
      if (job.state === "done" || job.state === "error") return job;
      await new Promise<void>((resolve) => { const timer = window.setTimeout(resolve, 700); controller.signal.addEventListener("abort", () => { window.clearTimeout(timer); resolve(); }, { once: true }); });
    }
    throw new DOMException("Polling cancelled", "AbortError");
  } finally { activePolls.delete(controller); }
};
