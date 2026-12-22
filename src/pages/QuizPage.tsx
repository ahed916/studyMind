import { useEffect, useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { api, apiErrorMessage, pollJob, storeQuizSnapshot, takeQuizSnapshot, type ApiQuestion, type Grade, type Job } from "../services/api";
import { useApp } from "../context/AppContext";
import { Badge, Button, Card, Field, PageHeading, Select } from "../components/ui";

/** Quiz generation and grading against the indexed course documents. */
export function QuizPage() {
  type QuizSnapshot = { course: string; doc: string; count: number; type: "mixed" | "mcq" | "short"; lang: "fr" | "en"; questions: ApiQuestion[]; answers: Record<string, string>; grades: Record<string, Grade>; completed: boolean; index: number; resumeGrade?: boolean };
  const [restored] = useState(() => takeQuizSnapshot<QuizSnapshot>());
  const { courses } = useApp();
  const navigate = useNavigate();
  const [course, setCourse] = useState(restored?.course || "");
  const doc = "";
  const [count, setCount] = useState(restored?.count || 3);
  const [type, setType] = useState<"mixed" | "mcq" | "short">(restored?.type || "mixed");
  const [lang, setLang] = useState<"fr" | "en">(restored?.lang || "fr");
  const [questions, setQuestions] = useState<ApiQuestion[]>(restored?.questions || []);
  const [answers, setAnswers] = useState<Record<string, string>>(restored?.answers || {});
  const [grades, setGrades] = useState<Record<string, Grade>>(restored?.grades || {});
  const [completed, setCompleted] = useState(restored?.completed || false);
  const [index, setIndex] = useState(restored?.index || 0);
  const [resumeGrade, setResumeGrade] = useState(restored?.resumeGrade || false);
  const [progress, setProgress] = useState<Job["progress"] | null>(null);
  const [usedPassageIds, setUsedPassageIds] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const q = questions[index];
  const gradedCount = Object.values(grades).filter((grade) => grade.status === "graded").length;
  const unansweredCount = questions.filter((item) => !answers[item.question_id]?.trim()).length;
  const score = Object.values(grades).reduce((total, grade) => total + (grade.score ?? 0), 0);
  const missingQuestions = Math.max(0, count - questions.length);

  useEffect(() => { storeQuizSnapshot({ course, doc, count, type, lang, questions, answers, grades, completed, index, resumeGrade } satisfies QuizSnapshot); }, [course, doc, count, type, lang, questions, answers, grades, completed, index, resumeGrade]);

  async function generate(event: FormEvent) {
    event.preventDefault();
    setBusy(true); setError(""); setProgress(null); setQuestions([]); setGrades({}); setAnswers({}); setCompleted(false);
    try {
      const { job_id } = await api.generate(course, doc || undefined, count, type, lang);
      const job = await pollJob(job_id, (next) => setProgress(next.progress));
      if (job.state === "error") throw new Error(apiErrorMessage(job.error?.error_code || "job_failed", 0, job.error?.message || "La génération du quiz a échoué."));
      const result = (job.result?.questions || []) as ApiQuestion[];
      setUsedPassageIds((job.result?.used_passage_ids || []) as string[]);
      setQuestions(result); setIndex(0);
      if (!result.length) setError(`Aucune question n’a pu être générée : il en manque ${count} sur ${count}. Vérifiez qu’un document est indexé pour ce cours.`);
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Erreur API"); }
    finally { setBusy(false); }
  }

  async function grade(question: ApiQuestion) {
    setBusy(true); setError("");
    storeQuizSnapshot({ course, doc, count, type, lang, questions, answers, grades, completed, index, resumeGrade: true } satisfies QuizSnapshot);
    try {
      const result = await api.grade(question.question_id, answers[question.question_id] || "", question.type);
      setGrades((current) => ({ ...current, [question.question_id]: result }));
      setResumeGrade(false);
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : "Erreur API";
      if ((cause as { code?: string }).code === "session_expired") {
        setResumeGrade(true);
        storeQuizSnapshot({ course, doc, count, type, lang, questions, answers, grades, completed, index, resumeGrade: true } satisfies QuizSnapshot);
        setError("Votre session a expiré. Votre réponse est conservée en mémoire ; reconnectez-vous puis renvoyez-la.");
      } else setError(message);
    }
    finally { setBusy(false); }
  }

  function startNewQuiz() {
    setCompleted(false); setQuestions([]); setGrades({}); setAnswers({}); setError(""); setProgress(null);
  }

  async function generateMissing() {
    const missing = count - questions.length;
    if (missing <= 0) return;
    setBusy(true); setError("");
    try {
      const { job_id } = await api.generate(course, doc || undefined, missing, type, lang, questions.map((item) => item.prompt), usedPassageIds);
      const job = await pollJob(job_id, (next) => setProgress(next.progress));
      if (job.state === "error") throw new Error(apiErrorMessage(job.error?.error_code || "job_failed", 0, job.error?.message || "La génération a échoué."));
      const additions = (job.result?.questions || []) as ApiQuestion[];
      setUsedPassageIds((current) => [...current, ...((job.result?.used_passage_ids || []) as string[])]);
      setQuestions((current) => [...current, ...additions.map((item, offset) => ({ ...item, position: current.length + offset + 1 }))]);
      if (!additions.length) setError(`Aucune des ${missing} question${missing > 1 ? "s" : ""} manquante${missing > 1 ? "s" : ""} n’a pu être générée. Réessayez.`);
    } catch (cause) { setError(cause instanceof Error ? cause.message : "La génération a échoué."); }
    finally { setBusy(false); }
  }

  return <div>
    <PageHeading eyebrow="Entraînement" title="Générer un quiz" description="Les réponses, explications et sources sont révélées après la soumission." />
    {completed ? <Card className="mx-auto max-w-2xl space-y-4 p-6">
      <h2 className="text-lg font-semibold">Résultat du quiz</h2>
      <p>Score : <strong>{score}/{questions.length * 10}</strong> — {gradedCount} question(s) corrigée(s), {unansweredCount} sans réponse</p>
      <div className="space-y-3">{questions.map((item) => {
        const result = grades[item.question_id];
        return <div key={item.question_id} className="rounded-lg border p-3 text-sm">
          <p className="font-medium">{item.position}. {item.prompt}</p>
          {result ? <><p>{result.status === "graded" ? `${result.score}/10` : result.status === "empty" ? "Réponse vide · 0/10" : result.status === "no_reference" ? "Information non trouvée dans vos supports de cours." : "Correction indisponible"}</p>
            {result.feedback && <p>Retour : {result.feedback}</p>}
            <p>Votre réponse : {answers[item.question_id]?.trim() || "Aucune réponse"}</p>
            {result.source && <p className="text-slate-600">Source : {result.source.doc}, page {result.source.page}</p>}
          </> : <p>Pas encore corrigée. <button className="text-indigo-700 underline" onClick={() => { setCompleted(false); setIndex(item.position - 1); }}>Répondre</button></p>}
        </div>;
      })}</div>
      <Button onClick={startNewQuiz}>Créer un autre quiz</Button>
    </Card> : !questions.length ? <Card className="mx-auto max-w-2xl p-6"><form className="space-y-4" onSubmit={generate}>
      <Field label="Cours"><Select required value={course} onChange={(event) => setCourse(event.target.value)}><option value="">Choisir un cours</option>{courses.map((item) => <option key={item.course} value={item.course}>{item.course.replace(/^cours_/, "").replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase())} ({item.documents.length === 1 ? item.documents[0].name : `${item.documents.length} documents`})</option>)}</Select></Field>
      <Field label="Nombre de questions"><Select value={count} onChange={(event) => setCount(Number(event.target.value))}>{[1, 2, 3, 5, 10].map((number) => <option key={number} value={number}>{number}</option>)}</Select></Field>
      <Field label="Type de questions"><Select value={type} onChange={(event) => setType(event.target.value as typeof type)}><option value="mixed">Mélangé</option><option value="mcq">QCM</option><option value="short">Réponses courtes</option></Select></Field>
      <Field label="Langue"><Select value={lang} onChange={(event) => setLang(event.target.value as typeof lang)}><option value="fr">Français</option><option value="en">English</option></Select></Field>
      {busy && <p className="flex items-center gap-2 text-sm text-slate-700" role="status"><span className="animate-spin">⟳</span> Génération en cours… {progress && `${progress.produced ?? 0} question(s) prête(s) sur ${progress.requested ?? count}`}</p>}
      {lang === "en" && <p className="text-sm text-amber-700" role="status">Le support peut être en français : choisissez Français pour générer dans la langue du document.</p>}
      {error && <p role="alert" className="text-red-600">{error}</p>}
      <Button disabled={busy || !course}>{busy ? "Génération…" : "Générer"}</Button>
    </form></Card> : <Card className="mx-auto max-w-2xl p-6">
      <div className="mb-4 flex justify-between"><Badge>Question {index + 1}/{questions.length}</Badge><Badge>{q.type === "mcq" ? "QCM" : "Réponse courte"}</Badge></div>
      <h2 className="mb-5 text-lg font-semibold">{q.prompt}</h2>
      {q.type === "mcq" ? <div className="space-y-2">{(q.options || []).map((option) => <label key={option} className="block rounded border p-3"><input type="radio" name={q.question_id} value={option} checked={answers[q.question_id] === option} onChange={() => setAnswers({ ...answers, [q.question_id]: option })} /> {option}</label>)}</div> : <textarea aria-label="Votre réponse" className="w-full rounded border p-3" value={answers[q.question_id] || ""} onChange={(event) => setAnswers({ ...answers, [q.question_id]: event.target.value })} />}
      {!grades[q.question_id] ? <Button className="mt-4" disabled={busy} onClick={() => void grade(q)}>{resumeGrade ? "Renvoyer ma réponse" : "Soumettre la réponse"}</Button> : <div className="mt-4 space-y-2">
        <p>{grades[q.question_id].status === "graded" ? `${grades[q.question_id].score}/10${grades[q.question_id].approximate ? " (approximatif)" : ""}` : grades[q.question_id].status === "empty" ? "Aucune réponse · 0/10" : grades[q.question_id].status === "no_reference" ? "Information non trouvée dans vos supports de cours." : "Erreur de correction (aucune note)"}</p>
        <p>{grades[q.question_id].feedback}</p>{q.type !== "mcq" && grades[q.question_id].expected_answer && <p>Réponse attendue : {grades[q.question_id].expected_answer}</p>}{grades[q.question_id].explanation && <p>{grades[q.question_id].explanation}</p>}
        {grades[q.question_id].source && <p>Source : <button className="text-indigo-700 underline" onClick={() => navigate(`/documents?document=${encodeURIComponent(grades[q.question_id].source!.doc)}`)}>{grades[q.question_id].source!.doc}, page {grades[q.question_id].source!.page}</button></p>}
        {grades[q.question_id].verified_points?.map((point) => <p key={point.point}>{point.label === "present" ? "Ce qui est correct" : point.label === "missing" ? "Ce qui manque" : point.label === "contradicted" ? "Erreur" : point.label}: {point.point}</p>)}
      </div>}
      <div className="mt-5 flex justify-between"><Button variant="secondary" disabled={!index} onClick={() => setIndex(index - 1)}>Précédent</Button>{index + 1 < questions.length ? <Button onClick={() => setIndex(index + 1)}>Suivant</Button> : <Button variant="secondary" onClick={() => setCompleted(true)}>Voir le résultat</Button>}</div>
      {missingQuestions > 0 && <p className="mt-3 text-slate-600" role="status">{missingQuestions} question{missingQuestions > 1 ? "s" : ""} manquante{missingQuestions > 1 ? "s" : ""} sur {count}. <button className="underline" disabled={busy} onClick={() => void generateMissing()}>Générer les {missingQuestions} question{missingQuestions > 1 ? "s" : ""} manquante{missingQuestions > 1 ? "s" : ""}</button></p>}{error && <p role="alert" className="mt-3 text-red-600">{error}</p>}
      <button className="mt-4 text-sm text-indigo-700 underline" onClick={() => navigate("/correction", { state: { course, doc, question: q.prompt, answer: answers[q.question_id] || "" } })}>Envoyer cette question à Correction</button>
    </Card>}
  </div>;
}
