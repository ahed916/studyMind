import { useEffect, useState, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import { AlertCircle, BookOpenCheck, CalendarDays, ChevronDown, Clock3, LoaderCircle, Pencil, Play, Sparkles } from "lucide-react";
import { Badge, Button, Card, Field, Input, PageHeading, Select } from "../components/ui";
import { useApp } from "../context/AppContext";
import { api, type StudyPlan, type WeakTopic } from "../services/api";

function localDateValue(value: Date): string {
  const year = value.getFullYear();
  const month = String(value.getMonth() + 1).padStart(2, "0");
  const day = String(value.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}

function readableCourse(value: string): string {
  return value.replace(/^cours_/, "").replace(/_/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function readableDueDate(value: string): string {
  const [year, month, day] = value.slice(0, 10).split("-");
  return `${day}/${month}/${year}`;
}

function readableDate(value: string, options: Intl.DateTimeFormatOptions = { dateStyle: "full" }): string {
  return new Intl.DateTimeFormat("fr-FR", options).format(new Date(`${value}T12:00:00`));
}

function weekStart(value: string): string {
  const date = new Date(`${value}T12:00:00`);
  date.setDate(date.getDate() - ((date.getDay() + 6) % 7));
  return localDateValue(date);
}

function daysUntil(examDate: string, today: string): number {
  return Math.max(0, Math.round((new Date(`${examDate}T12:00:00`).getTime() - new Date(`${today}T12:00:00`).getTime()) / 86400000));
}

export function StudyPlanPage() {
  const { courses } = useApp();
  const navigate = useNavigate();
  const [course, setCourse] = useState("");
  const [examDate, setExamDate] = useState("");
  const [minutesPerDay, setMinutesPerDay] = useState("30");
  const [topics, setTopics] = useState<WeakTopic[]>([]);
  const [topicsLoading, setTopicsLoading] = useState(false);
  const [topicsError, setTopicsError] = useState("");
  const [plan, setPlan] = useState<StudyPlan | null>(null);
  const [editing, setEditing] = useState(true);
  const [openWeek, setOpenWeek] = useState(weekStart(localDateValue(new Date())));
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const today = localDateValue(new Date());

  useEffect(() => {
    if (!course) {
      setTopics([]);
      setTopicsError("");
      setTopicsLoading(false);
      return;
    }
    let active = true;
    setTopicsLoading(true);
    setTopicsError("");
    api.weakTopics(course, true)
      .then((response) => {
        if (active) setTopics(response.topics);
      })
      .catch((cause: unknown) => {
        if (active) setTopicsError(cause instanceof Error ? cause.message : "Impossible de charger les notions faibles.");
      })
      .finally(() => {
        if (active) setTopicsLoading(false);
      });
    return () => {
      active = false;
    };
  }, [course]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    const minutes = Number(minutesPerDay);
    if (!course || !examDate || examDate < today || !Number.isInteger(minutes) || minutes < 1 || minutes > 1440) {
      setError("Choisissez un cours, une date d’examen à venir et entre 1 et 1440 minutes par jour.");
      return;
    }
    setLoading(true);
    try {
      const nextPlan = await api.createStudyPlan(course, examDate, minutes);
      setPlan(nextPlan);
      setEditing(false);
      setOpenWeek(weekStart(today));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Le plan de révision n’a pas pu être créé.");
    } finally {
      setLoading(false);
    }
  }

  const weeks = plan ? [...new Set(plan.days.map((item) => weekStart(item.date)))] : [];
  const totalMinutes = plan?.days.reduce((total, item) => total + item.minutes, 0) ?? 0;
  const notionCount = plan ? new Set(plan.days.flatMap((item) => item.notions)).size : 0;
  const weakTopics = topics.filter((topic) => topic.mastery < 0.7);
  const topicsToMaintain = topics
    .filter((topic) => topic.mastery >= 0.7)
    .sort((first, second) => Date.parse(first.due_at) - Date.parse(second.due_at) || first.notion.localeCompare(second.notion));

  return (
    <div>
      <PageHeading
        eyebrow="Organisation des révisions"
        title="Plan de révision"
        description="Répartissez les notions à revoir jusqu’au jour de votre examen."
        action={<Badge tone="indigo"><CalendarDays size={13} />Plan sans génération IA</Badge>}
      />

      <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1.1fr)_minmax(320px,0.9fr)]">
        <div className="space-y-5">
          {editing ? (
            <Card className="p-5 sm:p-6">
              <form onSubmit={submit} className="space-y-4">
                <Field label="Cours">
                  <Select required value={course} onChange={(event) => setCourse(event.target.value)}>
                    <option value="">Choisir un cours importé</option>
                    {courses.map((item) => (
                      <option key={item.course} value={item.course}>
                        {readableCourse(item.course)} ({item.documents.length} document{item.documents.length === 1 ? "" : "s"})
                      </option>
                    ))}
                  </Select>
                </Field>
                <div className="grid gap-4 sm:grid-cols-2">
                  <Field label="Date de l’examen">
                    <Input
                      required
                      type="date"
                      min={today}
                      value={examDate}
                      onChange={(event) => setExamDate(event.target.value)}
                    />
                  </Field>
                  <Field label="Minutes par jour">
                    <Input
                      required
                      type="number"
                      min={1}
                      max={1440}
                      step={1}
                      value={minutesPerDay}
                      onChange={(event) => setMinutesPerDay(event.target.value)}
                    />
                  </Field>
                </div>
                {error && <p role="alert" className="flex items-start gap-2 text-sm text-red-600"><AlertCircle size={16} className="mt-0.5 shrink-0" />{error}</p>}
                <Button type="submit" disabled={loading || courses.length === 0}>
                  {loading ? <><LoaderCircle size={16} className="animate-spin" />Création du plan…</> : <><Sparkles size={16} />Créer mon plan</>}
                </Button>
                {courses.length === 0 && <p className="text-sm text-slate-500">Aucun cours importé. Importez d’abord un support dans Mes documents.</p>}
              </form>
            </Card>
          ) : plan ? (
            <Card className="flex flex-wrap items-center justify-between gap-4 p-5">
              <div>
                <p className="text-xs font-medium uppercase tracking-wide text-slate-500">Votre plan de révision</p>
                <h2 className="mt-1 font-semibold text-slate-900">{readableCourse(plan.course)}</h2>
                <p className="mt-1 text-sm text-slate-500">{readableDate(plan.exam_date)} · {plan.minutes_per_day} min par jour</p>
              </div>
              <Button variant="secondary" onClick={() => setEditing(true)}><Pencil size={15} />Modifier</Button>
            </Card>
          ) : null}

          {loading && <div role="status"><Card className="flex items-center gap-3 p-5 text-sm text-slate-500"><LoaderCircle size={18} className="animate-spin text-indigo-600" />Répartition des notions et des séances…</Card></div>}

          {!editing && !loading && plan && (
            !plan.has_results ? (
              <Card className="space-y-3 p-6">
                <h2 className="font-semibold text-slate-900">Aucun résultat pour ce cours</h2>
                <p className="text-sm text-slate-600">Faites un quiz diagnostic pour enregistrer vos premières notions et créer un plan personnalisé.</p>
                <Button onClick={() => navigate("/quiz")}><BookOpenCheck size={16} />Faire un quiz diagnostic</Button>
              </Card>
            ) : (
              <section aria-label="Plan par semaine" className="space-y-3">
                <div className="flex items-center justify-between gap-3">
                  <h2 className="text-base font-semibold text-slate-900">Votre calendrier</h2>
                  <Badge tone="slate">{weeks.length} semaine{weeks.length === 1 ? "" : "s"}</Badge>
                </div>
                <Card className="grid grid-cols-3 gap-3 p-4 text-center">
                  <div><p className="text-xl font-semibold text-slate-900">{daysUntil(plan.exam_date, today)}</p><p className="text-xs text-slate-500">jours restants</p></div>
                  <div><p className="text-xl font-semibold text-slate-900">{totalMinutes}</p><p className="text-xs text-slate-500">min prévues</p></div>
                  <div><p className="text-xl font-semibold text-slate-900">{notionCount}</p><p className="text-xs text-slate-500">notions à revoir</p></div>
                </Card>
                {weeks.map((week) => {
                  const weekDays = plan.days.filter((item) => weekStart(item.date) === week);
                  const weekEnd = new Date(`${week}T12:00:00`);
                  weekEnd.setDate(weekEnd.getDate() + 6);
                  const end = localDateValue(weekEnd);
                  const isOpen = openWeek === week;
                  return (
                    <Card key={week} className="overflow-hidden">
                      <button
                        type="button"
                        aria-expanded={isOpen}
                        onClick={() => setOpenWeek(isOpen ? "" : week)}
                        className="flex w-full items-center justify-between gap-3 p-4 text-left"
                      >
                        <span className="font-semibold text-slate-900">
                          Semaine du {readableDate(week, { day: "numeric", month: "long" })} au {readableDate(end, { day: "numeric", month: "long" })}
                        </span>
                        <ChevronDown size={17} className={`shrink-0 text-slate-500 transition-transform ${isOpen ? "rotate-180" : ""}`} />
                      </button>
                      {isOpen && <ul className="divide-y divide-slate-100 border-t border-slate-100">
                        {weekDays.map((item) => {
                          const isToday = item.date === today;
                          return (
                            <li key={item.date} className={`flex items-center gap-3 px-4 py-3 ${isToday ? "bg-indigo-50/70" : ""}`}>
                              <div className={`grid h-9 w-9 shrink-0 place-items-center rounded-lg ${isToday ? "bg-indigo-100 text-indigo-700" : "bg-slate-100 text-slate-500"}`}>
                                <CalendarDays size={17} />
                              </div>
                              <div className="min-w-0 flex-1">
                                <div className="flex flex-wrap items-center gap-2">
                                  <p className={`text-sm font-semibold ${isToday ? "text-indigo-900" : "text-slate-800"}`}>
                                    {readableDate(item.date, { weekday: "short", day: "numeric", month: "short" })}
                                  </p>
                                  {isToday && <Badge tone="indigo">Aujourd’hui</Badge>}
                                  {item.focus === "general_review" && <Badge tone="slate">Révision globale</Badge>}
                                  <span className="flex items-center gap-1 text-xs text-slate-500"><Clock3 size={13} />{item.minutes} min</span>
                                </div>
                                <p className="mt-1 truncate text-xs text-slate-600">
                                  {item.notions.join(" · ") || "Révision globale"}
                                </p>
                                <p className="mt-1 text-xs text-slate-500">
                                  {item.activities.map((activity) => `${activity.activity} ${activity.minutes} min`).join(" · ")}
                                </p>
                              </div>
                              <Button size="sm" onClick={() => navigate("/quiz")}><Play size={14} />Commencer</Button>
                            </li>
                          );
                        })}
                      </ul>}
                    </Card>
                  );
                })}
              </section>
            )
          )}

          {!loading && !plan && !error && (
            <Card className="p-8 text-center text-sm text-slate-500">
              Choisissez un cours, une date d’examen et votre temps de révision quotidien pour afficher le calendrier.
            </Card>
          )}
        </div>

        <Card className="p-5">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h2 className="font-semibold text-slate-900">Notions faibles</h2>
              <p className="mt-1 text-xs text-slate-500">{course ? readableCourse(course) : "Choisissez un cours pour consulter ses résultats."}</p>
            </div>
            {course && !topicsLoading && !topicsError && <Badge tone="slate">{weakTopics.length}</Badge>}
          </div>
          {topicsLoading && <p role="status" className="mt-5 flex items-center gap-2 text-sm text-slate-500"><LoaderCircle size={15} className="animate-spin" />Chargement des notions…</p>}
          {topicsError && <p role="alert" className="mt-5 text-sm text-red-600">{topicsError}</p>}
          {!topicsLoading && !topicsError && course && weakTopics.length === 0 && <p className="mt-5 text-sm text-slate-500">Aucune notion faible, continuez avec les rappels prévus</p>}
          {!topicsLoading && !topicsError && weakTopics.length > 0 && (
            <ul className="mt-4 divide-y divide-slate-100">
              {weakTopics.map((topic) => (
                <li key={topic.notion} className="flex items-start justify-between gap-3 py-3 first:pt-0 last:pb-0">
                  <div className="min-w-0">
                    <p className="break-words text-sm font-medium text-slate-800">{topic.notion}</p>
                    <p className="mt-1 text-xs text-slate-500">{topic.attempts} tentative{topic.attempts === 1 ? "" : "s"} · boîte {topic.box} · échéance {readableDueDate(topic.due_at)}</p>
                  </div>
                  <Badge tone="amber">{Math.round(topic.mastery * 100)} %</Badge>
                </li>
              ))}
            </ul>
          )}
          {!topicsLoading && !topicsError && topicsToMaintain.length > 0 && (
            <section className="mt-5">
              <div className="flex items-center justify-between gap-3 border-t border-slate-100 pt-4">
                <h3 className="font-semibold text-slate-900">À entretenir</h3>
                <Badge tone="slate">{topicsToMaintain.length}</Badge>
              </div>
              <ul className="mt-2 divide-y divide-slate-100">
                {topicsToMaintain.map((topic) => (
                  <li key={topic.notion} className="flex items-start justify-between gap-3 py-3 first:pt-0 last:pb-0">
                    <div className="min-w-0">
                      <p className="break-words text-sm font-medium text-slate-800">{topic.notion}</p>
                      <p className="mt-1 text-xs text-slate-500">{topic.attempts} tentative{topic.attempts === 1 ? "" : "s"} · boîte {topic.box} · échéance {readableDueDate(topic.due_at)}</p>
                    </div>
                    <Badge tone="slate">{Math.round(topic.mastery * 100)} %</Badge>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </Card>
      </div>
    </div>
  );
}
