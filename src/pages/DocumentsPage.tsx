import { useRef, useState, type DragEvent } from "react";
import { AlertCircle, Check, ChevronRight, Clock3, CloudUpload, FileText, HardDrive, LoaderCircle, Search, Sparkles } from "lucide-react";
import { useSearchParams } from "react-router-dom";
import { useApp } from "../context/AppContext";
import { dateLabel } from "../lib/date";
import { formatBytes } from "../lib/utils";
import { Badge, Button, Card, PageHeading } from "../components/ui";
import type { CourseDocument, DocumentType, ProcessingStatus } from "../types";

const pipeline = ["PDF", "Extraction du texte", "Découpage en chunks", "Génération des embeddings", "Indexation ChromaDB"];

const statusInfo: Record<ProcessingStatus, { label: string; tone: "amber" | "green" | "red" | "blue"; icon: typeof Clock3 }> = {
  pending: { label: "En attente", tone: "amber", icon: Clock3 },
  processing: { label: "En cours de traitement", tone: "blue", icon: LoaderCircle },
  indexed: { label: "Indexé", tone: "green", icon: Check },
  error: { label: "Erreur", tone: "red", icon: AlertCircle },
};

type UploadState =
  | { kind: "idle" }
  | { kind: "uploading"; fileName: string; pagesDone?: number; pagesTotal?: number }
  | { kind: "success"; message: string }
  | { kind: "error"; message: string };

function parseProgress(text: string): { pagesDone: number; pagesTotal: number } | null {
  const match = text.match(/^(\d+)\s*\/\s*(\d+)/);
  if (!match) return null;
  const pagesDone = Number(match[1]);
  const pagesTotal = Number(match[2]);
  if (!Number.isFinite(pagesDone) || !Number.isFinite(pagesTotal) || pagesTotal <= 0) return null;
  return { pagesDone, pagesTotal };
}

export function DocumentsPage() {
  const { documents, uploadDocument, deleteDocument } = useApp();
  const [searchParams] = useSearchParams();
  const [selectedId, setSelectedId] = useState<string | null>(searchParams.get("document"));
  const [dragging, setDragging] = useState(false);
  const [uploadState, setUploadState] = useState<UploadState>({ kind: "idle" });
  const [query, setQuery] = useState("");
  const [documentType, setDocumentType] = useState<DocumentType>("course");
  const inputRef = useRef<HTMLInputElement>(null);
  const selected = documents.find((document) => document.id === selectedId);
  const filtered = documents.filter((document) => document.name.toLowerCase().includes(query.toLowerCase()));

  async function handleFiles(files: FileList | File[]) {
    setUploadState({ kind: "idle" });
    const pdfs = Array.from(files);
    if (pdfs.length === 0) return;
    const invalid = pdfs.find((file) => (!file.name.toLowerCase().endsWith(".pdf") || file.type !== "application/pdf") || file.size > 20 * 1024 * 1024);
    if (invalid) {
      setUploadState({
        kind: "error",
        message: invalid.size > 20 * 1024 * 1024 ? `${invalid.name} dépasse la limite de 20 Mo.` : `${invalid.name} doit avoir l’extension .pdf et le type application/pdf.`,
      });
      return;
    }
    for (const file of pdfs) {
      setUploadState({ kind: "uploading", fileName: file.name });
      try {
        const uploaded = await uploadDocument(file, undefined, (p: string) => {
          const parsed = parseProgress(p);
          setUploadState({
            kind: "uploading",
            fileName: file.name,
            ...(parsed ? { pagesDone: parsed.pagesDone, pagesTotal: parsed.pagesTotal } : {}),
          });
        }, documentType);
        setSelectedId(uploaded.id);
        setUploadState({ kind: "success", message: `Document importé. Cours : ${uploaded.courseId}` });
      } catch (error) {
        setUploadState({ kind: "error", message: error instanceof Error ? error.message : "L’import du document a échoué." });
      }
    }
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    void handleFiles(event.dataTransfer.files);
  }

  return (
    <div>
      <PageHeading
        eyebrow="Bibliothèque de cours"
        title="Mes documents"
        description="Importez vos supports PDF. StudyMind les prépare pour retrouver les passages utiles à vos révisions."
        action={<Badge tone="indigo"><Sparkles size={13} /> Indexation RAG</Badge>}
      />

      <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1.35fr)_minmax(330px,0.8fr)]">
        <div className="space-y-5">
          <Card className="p-5 sm:p-6">
            <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">Importer un document</h2>
              </div>
              <label className="flex items-center gap-2 text-xs text-slate-500">
                Type
                <select
                  aria-label="Type de document"
                  value={documentType}
                  onChange={(event) => {
                    if (event.target.value === "course" || event.target.value === "exam") {
                      setDocumentType(event.target.value);
                    }
                  }}
                  className="h-8 rounded-md border border-slate-200 bg-white px-2 text-xs text-slate-700 outline-none focus:border-indigo-400 focus:ring-2 focus:ring-indigo-100"
                >
                  <option value="course">Cours</option>
                  <option value="exam">Examen</option>
                </select>
              </label>
            </div>
            <div
              onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
              className={`flex min-h-[185px] flex-col items-center justify-center rounded-xl border border-dashed px-5 py-7 text-center transition ${dragging ? "border-indigo-400 bg-indigo-50" : "border-slate-300 bg-slate-50/60 hover:border-indigo-300 hover:bg-indigo-50/30"}`}
            >
              <div className="mb-3 grid h-12 w-12 place-items-center rounded-full bg-white text-indigo-600 shadow-sm"><CloudUpload size={23} /></div>
              <p className="text-sm font-semibold text-slate-800">Glissez-déposez votre PDF ici</p>
              <p className="mt-1 text-xs text-slate-500">ou parcourez vos fichiers · 20 Mo maximum par fichier</p>
              <Button className="mt-4" variant="secondary" size="sm" onClick={() => inputRef.current?.click()}>Parcourir les fichiers</Button>
              <input ref={inputRef} type="file" accept="application/pdf,.pdf" multiple className="hidden" onChange={(event) => { if (event.target.files) void handleFiles(event.target.files); event.target.value = ""; }} />
            </div>
            {uploadState.kind === "uploading" && (
              <div role="status" aria-live="polite" className="mt-3 space-y-2 text-xs font-medium text-slate-600">
                <p className="flex items-center gap-2">
                  <LoaderCircle size={14} className="shrink-0 animate-spin text-indigo-600" />
                  <span>Importation de {uploadState.fileName} en cours…</span>
                </p>
                {uploadState.pagesTotal !== undefined && uploadState.pagesTotal > 0 && (
                  <div className="space-y-1">
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                      <div
                        className="h-full rounded-full bg-indigo-500 transition-all duration-300"
                        style={{ width: `${Math.min(100, Math.round(((uploadState.pagesDone ?? 0) / uploadState.pagesTotal) * 100))}%` }}
                      />
                    </div>
                    <p className="text-[11px] font-normal text-slate-500">
                      Indexation : {uploadState.pagesDone ?? 0} / {uploadState.pagesTotal} pages
                    </p>
                  </div>
                )}
              </div>
            )}
            {uploadState.kind === "success" && (
              <p role="status" aria-live="polite" className="mt-3 flex items-center gap-2 text-xs font-medium text-emerald-600">
                <Check size={14} className="shrink-0" />
                <span>{uploadState.message}</span>
              </p>
            )}
            {uploadState.kind === "error" && (
              <p role="alert" aria-live="polite" className="mt-3 flex items-center gap-2 text-xs font-medium text-red-600">
                <AlertCircle size={14} className="shrink-0" />
                <span>{uploadState.message}</span>
              </p>
            )}
          </Card>

          <Card className="overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 px-5 py-4">
              <div>
                <h2 className="text-sm font-semibold text-slate-900">Documents importés <span className="ml-1 text-xs font-normal text-slate-400">({documents.length})</span></h2>
              </div>
              <div className="relative w-full sm:w-56">
                <Search size={15} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" />
                <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Rechercher un document" className="h-9 w-full rounded-lg border border-slate-200 pl-9 pr-3 text-xs outline-none focus:border-indigo-400 focus:ring-2 focus:ring-indigo-100" />
              </div>
            </div>
            <div className="divide-y divide-slate-100">
              {filtered.map((document) => <div key={document.id} className="flex min-w-0 items-center"><div className="min-w-0 flex-1"><DocumentRow document={document} selected={selected?.id === document.id} onSelect={() => setSelectedId(document.id)} /></div><button className="mr-3 shrink-0 whitespace-nowrap rounded px-2 py-1 text-xs text-red-600 hover:bg-red-50" onClick={async () => { if (window.confirm(`Supprimer ${document.name} de l’index ?`)) { await deleteDocument(document.id); if (selectedId === document.id) setSelectedId(null); } }}>Supprimer</button></div>)}
              {filtered.length === 0 && <p className="px-5 py-10 text-center text-sm text-slate-500">{documents.length ? "Aucun document ne correspond à la recherche." : "Importez votre premier support de cours pour commencer."}</p>}
            </div>
          </Card>
        </div>

        <Card className="overflow-hidden">
          <div className="border-b border-slate-100 px-5 py-4">
            <p className="text-xs font-medium text-slate-400">APERÇU DU DOCUMENT</p>
            <h2 className="mt-1 truncate text-sm font-semibold text-slate-900">{selected?.name ?? "Aucun document sélectionné"}</h2>
          </div>
          {selected ? (
            <DocumentPreview document={selected} />
          ) : (
            <div className="grid min-h-[340px] place-items-center p-8 text-center text-sm text-slate-500">Sélectionnez un document pour consulter ses détails.</div>
          )}
        </Card>
      </div>
    </div>
  );
}

function DocumentRow({ document, selected, onSelect }: { document: CourseDocument; selected: boolean; onSelect: () => void }) {
  const status = statusInfo[document.status];
  const StatusIcon = status.icon;
  return (
    <button onClick={onSelect} className={`flex w-full items-center gap-3 border-l-2 px-4 py-3.5 text-left transition sm:px-5 ${selected ? "border-indigo-600 bg-indigo-50" : "border-transparent hover:bg-slate-50"}`}>
      <span className="grid h-10 w-10 shrink-0 place-items-center rounded-lg bg-red-50 text-red-500"><FileText size={19} /></span>
      <span className="min-w-0 flex-1">
        <span className="block truncate text-sm font-medium text-slate-800">{document.name}</span>
        <span className="mt-0.5 block truncate text-[11px] text-slate-400">{document.documentType === "exam" ? "Examen" : "Cours"} · {document.courseId} · {dateLabel(document.uploadedAt)}</span>
      </span>
      <span className="hidden text-xs text-slate-400 lg:block">{document.pages || "—"} p.</span>
      <Badge tone={status.tone}><StatusIcon size={12} className={document.status === "processing" ? "animate-spin" : ""} />{status.label}</Badge>
    </button>
  );
}

function DocumentPreview({ document }: { document: CourseDocument }) {
  const activeStage = document.status === "indexed" ? 5 : document.status === "processing" ? 3 : 1;
  return (
    <div className="p-5">
      <div className="mb-5 flex items-center gap-3 rounded-lg bg-slate-50 p-3.5">
        <div className="grid h-11 w-11 place-items-center rounded-lg bg-white text-red-500 shadow-sm"><FileText size={22} /></div>
        <div className="min-w-0">
          <p className="truncate text-xs font-semibold text-slate-800">{document.name}</p>
          <p className="mt-1 text-[11px] text-slate-500">{formatBytes(document.size)} · {document.pages || "En cours"} {document.pages ? "pages" : ""}</p>
        </div>
      </div>
      <div className="mb-5 grid grid-cols-2 gap-3">
        <div className="rounded-lg border border-slate-100 p-3">
          <p className="text-[11px] text-slate-400">Cours associé</p>
          <p className="mt-1 truncate text-xs font-medium text-slate-700">{document.courseId}</p>
        </div>
        <div className="rounded-lg border border-slate-100 p-3">
          <p className="text-[11px] text-slate-400">Date d’ajout</p>
          <p className="mt-1 text-xs font-medium text-slate-700">{dateLabel(document.uploadedAt)}</p>
        </div>
      </div>
      <div className="mb-3 flex items-center justify-between">
        <h3 className="text-xs font-semibold text-slate-800">Pipeline de traitement</h3>
        <Badge tone={document.status === "indexed" ? "green" : document.status === "error" ? "red" : "amber"}>{statusInfo[document.status].label}</Badge>
      </div>
      <div className="space-y-0">
        {pipeline.map((stage, index) => {
          const complete = index < activeStage;
          const current = index === activeStage - 1 && document.status === "processing";
          return (
            <div className="flex gap-3" key={stage}>
              <div className="flex w-5 shrink-0 flex-col items-center">
                <span className={`z-10 grid h-5 w-5 place-items-center rounded-full ${complete ? "bg-emerald-100 text-emerald-600" : "bg-slate-100 text-slate-400"}`}>
                  {current ? <LoaderCircle size={12} className="animate-spin text-indigo-600" /> : complete ? <Check size={12} /> : <span className="h-1 w-1 rounded-full bg-current" />}
                </span>
                {index < pipeline.length - 1 && <span className={`min-h-5 w-px ${complete ? "bg-emerald-200" : "bg-slate-200"}`} />}
              </div>
              <p className={`pb-3 text-xs ${complete ? "font-medium text-slate-700" : "text-slate-400"}`}>{stage}</p>
            </div>
          );
        })}
      </div>
      <div className="mt-2 flex items-center gap-2 border-t border-slate-100 pt-4 text-[11px] leading-5 text-slate-500">
        <HardDrive size={14} className="shrink-0 text-indigo-500" />
        Les passages indexés alimentent les réponses avec citations de l’assistant.
        <ChevronRight size={13} className="ml-auto shrink-0" />
      </div>
    </div>
  );
}
