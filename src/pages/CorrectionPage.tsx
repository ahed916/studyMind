import { useState, type FormEvent } from "react";
import { useLocation } from "react-router-dom";
import { api, type Grade } from "../services/api";
import { useApp } from "../context/AppContext";
import { Button, Card, Field, PageHeading, Select, Textarea } from "../components/ui";

export function CorrectionPage() {
  const { courses } = useApp();
  const shortcut = useLocation().state as { course?: string; question?: string; answer?: string } | null;
  const [course, setCourse] = useState(shortcut?.course || ""); const [question, setQuestion] = useState(shortcut?.question || ""); const [answer, setAnswer] = useState(shortcut?.answer || "");
  const [result, setResult] = useState<Grade | null>(null); const [error, setError] = useState(""); const [busy, setBusy] = useState(false); const [submitted, setSubmitted] = useState(false);
  const valid = Boolean(course && question.trim() && answer.trim());
  const label = (value: string) => value.replace(/^cours_/, "").replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
  async function correct(event: FormEvent) { event.preventDefault(); setSubmitted(true); if (!valid) return; setBusy(true); setError(""); try { setResult(await api.freeGrade(course, undefined, question.trim(), answer.trim())); } catch (cause) { setError(cause instanceof Error ? cause.message : "La correction est indisponible. Réessayez."); } finally { setBusy(false); } }
  return <div><PageHeading eyebrow="Évaluation formative" title="Corriger une réponse" description="Rédigez une réponse à une question du cours : l’IA la corrige à partir de vos documents"/><Card className="mx-auto max-w-3xl p-5"><form noValidate onSubmit={correct} className="space-y-4"><Field label="Cours"><Select value={course} onChange={(e) => setCourse(e.target.value)}><option value="">Choisir un cours</option>{courses.map((c) => <option key={c.course} value={c.course}>{label(c.course)} ({c.documents.length === 1 ? c.documents[0].name : `${c.documents.length} documents`})</option>)}</Select>{submitted && !course && <p className="text-sm text-red-600">Choisissez un cours.</p>}</Field><Field label="Question"><Textarea value={question} onChange={(e) => setQuestion(e.target.value)}/>{submitted && !question.trim() && <p className="text-sm text-red-600">Saisissez la question du cours.</p>}</Field><Field label="Votre réponse"><Textarea value={answer} onChange={(e) => setAnswer(e.target.value)}/>{submitted && !answer.trim() && <p className="text-sm text-red-600">Saisissez votre réponse.</p>}</Field>{error && <p role="alert" className="text-red-600">{error}</p>}<Button disabled={busy}>{busy ? "Correction…" : "Corriger"}</Button></form></Card>{result && <Card className="mx-auto mt-5 max-w-3xl space-y-3 p-5"><h2 className="font-semibold">Résultat</h2><p>{result.status === "graded" ? `${result.score}/10` : result.status === "empty" ? "Aucune réponse · 0/10" : result.status === "no_reference" ? "Information non trouvée dans vos supports de cours." : "Correction indisponible"}</p><p>{result.feedback}</p></Card>}</div>;
}
