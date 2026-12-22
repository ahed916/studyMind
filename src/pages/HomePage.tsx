import { ArrowRight, BookOpen, CheckCheck, FileText, MessageSquareText, Sparkles, UploadCloud } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useApp } from "../context/AppContext";
import { dateLabel } from "../lib/date";
import { Card, Badge } from "../components/ui";
import { api, type ApiStats, type WeakTopic } from "../services/api";

const actions = [
  {
    to: "/assistant",
    icon: MessageSquareText,
    title: "Poser une question",
    detail: "Obtenez une réponse fondée sur vos cours.",
    label: "Interroger mes cours",
    color: "bg-indigo-50 text-indigo-600",
  },
  {
    to: "/quiz",
    icon: BookOpen,
    title: "Générer un quiz",
    detail: "Entraînez-vous avec des questions ciblées.",
    label: "Créer un quiz",
    color: "bg-violet-50 text-violet-600",
  },
  {
    to: "/correction",
    icon: CheckCheck,
    title: "Corriger ma réponse",
    detail: "Progressez grâce à un retour détaillé.",
    label: "Obtenir une correction",
    color: "bg-emerald-50 text-emerald-600",
  },
];

export function HomePage() {
  const { courses, documents } = useApp();
  const [apiStats, setStats] = useState<ApiStats | null>(null);
  const [statsLoading, setStatsLoading] = useState(true);
  const [statsError, setStatsError] = useState("");
  const [selectedCourse, setSelectedCourse] = useState("");
  const [weakTopics, setWeakTopics] = useState<WeakTopic[]>([]);
  const [topicsLoading, setTopicsLoading] = useState(false);
  const [topicsError, setTopicsError] = useState("");

  useEffect(() => {
    let active = true;
    api.stats().then((result) => {
      if (active) setStats(result);
    }).catch((error: unknown) => {
      if (active) setStatsError(error instanceof Error ? error.message : "Impossible de charger les statistiques.");
    }).finally(() => {
      if (active) setStatsLoading(false);
    });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (!courses.some((course) => course.course === selectedCourse)) {
      setSelectedCourse(courses[0]?.course ?? "");
    }
  }, [courses, selectedCourse]);

  useEffect(() => {
    if (!selectedCourse) {
      setWeakTopics([]);
      setTopicsLoading(false);
      setTopicsError("");
      return;
    }
    let active = true;
    setTopicsLoading(true);
    setTopicsError("");
    api.weakTopics(selectedCourse).then((result) => {
      if (active) setWeakTopics(result.topics);
    }).catch((error: unknown) => {
      if (active) setTopicsError(error instanceof Error ? error.message : "Impossible de charger les notions.");
    }).finally(() => {
      if (active) setTopicsLoading(false);
    });
    return () => { active = false; };
  }, [selectedCourse]);

  const stats = [
    { label: "Documents importés", value: documents.length, icon: FileText, note: "supports indexés" },
    { label: "Corrections", value: statsLoading ? "…" : statsError ? "—" : apiStats?.attempts ?? "—", icon: MessageSquareText, note: "réponses évaluées" },
    { label: "Score moyen", value: statsLoading ? "…" : statsError ? "—" : apiStats?.mean_score ?? "—", icon: CheckCheck, note: apiStats?.mean_score === null ? "aucune note" : "points" },
  ];

  return (
    <div className="space-y-8">
      <section className="relative overflow-hidden rounded-2xl bg-gradient-to-br from-indigo-700 via-indigo-600 to-violet-600 px-6 py-8 text-white shadow-lg shadow-indigo-200/60 sm:px-9 sm:py-10">
        <div className="absolute -right-10 -top-20 h-64 w-64 rounded-full border-[34px] border-white/[0.07]" />
        <div className="absolute -bottom-28 right-40 h-64 w-64 rounded-full border-[30px] border-white/[0.06]" />
        <div className="relative max-w-[650px]">
          <div className="mb-4 inline-flex items-center gap-2 rounded-full bg-white/10 px-3 py-1.5 text-xs font-medium text-indigo-50 ring-1 ring-white/15">
            <Sparkles size={14} /> Votre compagnon de révision
          </div>
          <h1 className="text-[27px] font-bold leading-tight tracking-tight sm:text-[34px]">Bienvenue sur StudyMind AI</h1>
          <p className="mt-3 max-w-[570px] text-sm leading-6 text-indigo-100 sm:text-[15px]">
            Votre assistant intelligent pour comprendre vos cours et préparer vos examens.
          </p>
          <Link to="/documents" className="mt-6 inline-flex h-10 items-center gap-2 rounded-lg bg-white px-4 text-sm font-semibold text-indigo-700 shadow-sm transition hover:bg-indigo-50">
            <UploadCloud size={16} /> Importer mes cours <ArrowRight size={15} />
          </Link>
        </div>
      </section>

      <section className="grid gap-3 sm:grid-cols-3">
        {stats.map(({ label, value, icon: Icon, note }) => (
          <Card key={label} className="flex items-center gap-4 p-4 sm:p-5">
            <div className="grid h-11 w-11 shrink-0 place-items-center rounded-xl bg-slate-50 text-indigo-600"><Icon size={20} /></div>
            <div className="min-w-0 flex-1">
              <p className="text-xs font-medium text-slate-500">{label}</p>
              <p className="mt-1 flex items-baseline gap-2 text-2xl font-bold tracking-tight text-slate-900">
                {value}<span className="text-[11px] font-normal text-slate-400">{note}</span>
              </p>
            </div>
          </Card>
        ))}
      </section>
      {statsError && <p role="alert" className="-mt-5 text-sm text-red-600">Statistiques indisponibles : {statsError}</p>}

      <section>
        <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Notions à réviser</h2>
            <p className="mt-1 text-sm text-slate-500">Votre maîtrise réelle, classée des notions les moins acquises.</p>
          </div>
          {courses.length > 0 && (
            <select aria-label="Cours des notions" value={selectedCourse} onChange={(event) => setSelectedCourse(event.target.value)} className="h-10 min-w-48 rounded-lg border border-slate-200 bg-white px-3 text-sm text-slate-700">
              {courses.map((course) => <option key={course.course} value={course.course}>{course.course}</option>)}
            </select>
          )}
        </div>
        <Card className="divide-y divide-slate-100">
          {topicsLoading && <p role="status" className="px-5 py-8 text-center text-sm text-slate-500">Chargement des notions…</p>}
          {topicsError && <p role="alert" className="px-5 py-8 text-center text-sm text-red-600">Notions indisponibles : {topicsError}</p>}
          {!topicsLoading && !topicsError && courses.length === 0 && <p className="px-5 py-8 text-center text-sm text-slate-500">Aucun cours indexé pour le moment.</p>}
          {!topicsLoading && !topicsError && courses.length > 0 && weakTopics.length === 0 && <p className="px-5 py-8 text-center text-sm text-slate-500">Aucune donnée de maîtrise enregistrée pour ce cours.</p>}
          {!topicsLoading && !topicsError && weakTopics.map((topic) => (
            <div key={topic.notion} className="flex flex-wrap items-center gap-3 px-5 py-3.5">
              <span className="min-w-0 flex-1 truncate text-sm font-medium text-slate-800">{topic.notion}</span>
              <Badge tone={topic.mastery < 0.5 ? "amber" : "indigo"}>{Math.round(topic.mastery * 100)} % maîtrisé</Badge>
              <span className="text-xs text-slate-400">Boîte {topic.box} · échéance {new Date(topic.due_at).toLocaleDateString("fr-FR")}</span>
            </div>
          ))}
        </Card>
      </section>

      <section>
        <div className="mb-4 flex items-end justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Que souhaitez-vous faire ?</h2>
            <p className="mt-1 text-sm text-slate-500">Reprenez vos révisions là où vous en avez besoin.</p>
          </div>
        </div>
        <div className="grid gap-4 md:grid-cols-3">
          {actions.map(({ to, icon: Icon, title, detail, label, color }) => (
            <Link key={to} to={to} className="group">
              <Card className="h-full p-5 transition duration-200 group-hover:-translate-y-0.5 group-hover:border-indigo-200 group-hover:shadow-md group-hover:shadow-indigo-100/60">
                <div className={`mb-5 grid h-11 w-11 place-items-center rounded-xl ${color}`}><Icon size={21} /></div>
                <h3 className="text-[15px] font-semibold text-slate-900">{title}</h3>
                <p className="mt-1.5 min-h-10 text-sm leading-5 text-slate-500">{detail}</p>
                <span className="mt-4 inline-flex items-center gap-1.5 text-xs font-semibold text-indigo-600">{label}<ArrowRight size={14} className="transition-transform group-hover:translate-x-1" /></span>
              </Card>
            </Link>
          ))}
        </div>
      </section>

      <section>
        <div className="mb-4 flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Documents récents</h2>
            <p className="mt-1 text-sm text-slate-500">Vos supports prêts pour la révision.</p>
          </div>
          <Link to="/documents" className="inline-flex items-center gap-1 text-xs font-semibold text-indigo-600 hover:text-indigo-700">Voir tous <ArrowRight size={14} /></Link>
        </div>
        <Card className="divide-y divide-slate-100">
          {documents.slice(0, 3).map((document) => (
            <Link to="/documents" key={document.id} className="flex items-center gap-3 px-4 py-3.5 transition hover:bg-slate-50/80 sm:px-5">
              <span className="grid h-10 w-10 shrink-0 place-items-center rounded-lg bg-red-50 text-red-500"><FileText size={19} /></span>
              <span className="min-w-0 flex-1">
                <span className="block truncate text-sm font-medium text-slate-800">{document.name}</span>
                <span className="mt-0.5 block text-xs text-slate-400">{document.courseId} · {dateLabel(document.uploadedAt)}</span>
              </span>
              <span className="hidden text-xs text-slate-400 sm:block">{document.pages || "—"} pages</span>
              <Badge tone={document.status === "indexed" ? "green" : "amber"}>{document.status === "indexed" ? "Indexé" : "En cours"}</Badge>
            </Link>
          ))}
          {documents.length === 0 && <p className="px-5 py-8 text-center text-sm text-slate-500">Aucun document pour le moment.</p>}
        </Card>
      </section>
    </div>
  );
}
