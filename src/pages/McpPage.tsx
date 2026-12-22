import { Code2, Database, Server, Terminal } from "lucide-react";
import { Badge, Card, PageHeading } from "../components/ui";

const tools = [
  {
    name: "search_course",
    description: "Recherche une réponse citée dans les passages de cours indexés.",
    arguments: "query (requis), course (optionnel), top_k (optionnel, défaut 5; 1–10)",
  },
  {
    name: "generate_quiz",
    description: "Génère et enregistre des questions fondées sur les passages du cours.",
    arguments: "course (requis), n (défaut 5; 1–10), doc (optionnel), lang (défaut fr), types (mixed | mcq | short)",
  },
  {
    name: "grade_answer",
    description: "Corrige une réponse avec une question sauvegardée ou un passage du cours.",
    arguments: "student_answer (requis), question_id (optionnel), user_choice (optionnel), question (requis sans question_id), course (optionnel)",
  },
  {
    name: "get_weak_topics",
    description: "Retourne les notions faibles et leur état Leitner pour un utilisateur configuré.",
    arguments: "course (requis), limit (optionnel, défaut 10; 1–100)",
  },
  {
    name: "create_study_plan",
    description: "Construit un plan déterministe de révision jusqu'à la date d'examen.",
    arguments: "course (requis), exam_date (requis, YYYY-MM-DD), minutes_per_day (optionnel, défaut 30)",
  },
];

const resources = [
  { uri: "studymind://courses", detail: "Liste les cours indexés et leurs URI de passages." },
  { uri: "studymind://course/{course}/passages", detail: "Lit les passages indexés d'un cours, avec document et page." },
];

const prompts = [
  { name: "tutor_explain", arguments: "concept, course", detail: "Explication documentée d'un concept du cours." },
  { name: "quiz_me", arguments: "course, n (défaut 5)", detail: "Quiz interactif basé sur les passages indexés." },
  { name: "revision_plan", arguments: "course, exam_date", detail: "Consignes de planification de révision avant l'examen." },
];

const claudeConfig = `{
  "mcpServers": {
    "studymind": {
      "command": "C:\\\\path\\\\to\\\\StudyMind\\\\backend\\\\.venv\\\\Scripts\\\\python.exe",
      "args": ["-m", "mcp_server.server"],
      "cwd": "C:\\\\path\\\\to\\\\StudyMind\\\\backend",
      "env": {
        "MCP_USER_ID": "votre-utilisateur-existant",
        "LLM_PROVIDER": "ollama",
        "STRICT_LOCAL": "1",
        "OLLAMA_BASE_URL": "http://localhost:11434"
      }
    }
  }
}`;

export function McpPage() {
  return (
    <div>
      <PageHeading eyebrow="Intégration locale" title="MCP & Outils" description="Inventaire du serveur FastMCP local, de ses outils, ressources et prompts." />
      <Card className="mb-6 flex items-start gap-3 border-indigo-100 bg-indigo-50/60 p-4 text-sm text-indigo-900">
        <Server size={18} className="mt-0.5 shrink-0" />
        <p>Ce serveur MCP se teste avec un client externe (stdio), pas depuis le navigateur.</p>
      </Card>

      <section className="mb-7">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Outils</h2>
            <p className="mt-1 text-xs text-slate-500">Outils enregistrés par le serveur FastMCP.</p>
          </div>
          <Badge tone="indigo">5 outils</Badge>
        </div>
        <div className="grid gap-3 md:grid-cols-2">
          {tools.map((tool) => (
            <Card key={tool.name} className="p-4">
              <div className="mb-2 flex items-center gap-2">
                <Code2 size={16} className="text-indigo-600" />
                <h3 className="font-mono text-sm font-semibold text-slate-900">{tool.name}</h3>
              </div>
              <p className="text-sm text-slate-600">{tool.description}</p>
              <p className="mt-3 text-xs leading-5 text-slate-500"><span className="font-medium text-slate-700">Arguments : </span>{tool.arguments}</p>
            </Card>
          ))}
        </div>
      </section>

      <div className="grid gap-7 lg:grid-cols-2">
        <section>
          <div className="mb-3 flex items-center gap-2">
            <Database size={16} className="text-indigo-600" />
            <h2 className="text-base font-semibold text-slate-900">Ressources</h2>
          </div>
          <div className="space-y-3">
            {resources.map((resource) => (
              <Card key={resource.uri} className="p-4">
                <p className="break-all font-mono text-xs font-semibold text-slate-800">{resource.uri}</p>
                <p className="mt-2 text-sm text-slate-500">{resource.detail}</p>
              </Card>
            ))}
          </div>
        </section>
        <section>
          <div className="mb-3 flex items-center gap-2">
            <Terminal size={16} className="text-indigo-600" />
            <h2 className="text-base font-semibold text-slate-900">Prompts</h2>
          </div>
          <div className="space-y-3">
            {prompts.map((prompt) => (
              <Card key={prompt.name} className="p-4">
                <p className="font-mono text-sm font-semibold text-slate-800">{prompt.name}</p>
                <p className="mt-1 text-sm text-slate-500">{prompt.detail}</p>
                <p className="mt-2 text-xs text-slate-500">Arguments : {prompt.arguments}</p>
              </Card>
            ))}
          </div>
        </section>
      </div>

      <section className="mt-7 grid gap-5 lg:grid-cols-2">
        <Card className="overflow-hidden">
          <div className="border-b border-slate-100 px-4 py-3">
            <h2 className="text-sm font-semibold text-slate-900">Claude Desktop</h2>
            <p className="mt-1 text-xs text-slate-500">Remplacez les chemins d'exemple et définissez l'identifiant d'un compte existant.</p>
          </div>
          <pre className="overflow-x-auto bg-slate-950 p-4 text-[11px] leading-5 text-emerald-200"><code>{claudeConfig}</code></pre>
        </Card>
        <Card className="p-4">
          <h2 className="text-sm font-semibold text-slate-900">MCP Inspector</h2>
          <p className="mt-2 text-sm leading-6 text-slate-600">Depuis le dossier backend, lancez le serveur en transport stdio avec l'interpréteur de l'environnement virtuel.</p>
          <pre className="mt-3 overflow-x-auto rounded-lg bg-slate-950 p-3 text-xs leading-5 text-emerald-200"><code>npx -y @modelcontextprotocol/inspector</code></pre>
          <p className="mt-3 text-xs leading-5 text-slate-500">Dans Inspector, choisissez stdio, puis indiquez <code className="font-mono">.venv\Scripts\python.exe</code>, les arguments <code className="font-mono">-m mcp_server.server</code> et le dossier <code className="font-mono">backend</code>.</p>
        </Card>
      </section>
    </div>
  );
}
