import { useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  BookOpenCheck,
  BrainCircuit,
  CalendarDays,
  CheckCheck,
  FileStack,
  Home,
  Layers3,
  LogOut,
  Menu,
  Settings,
  Sparkles,
  X,
} from "lucide-react";
import { cn } from "../lib/utils";
import { useApp } from "../context/AppContext";
import { useAuth } from "../context/AuthContext";

const navItems = [
  { to: "/", label: "Accueil", icon: Home, end: true },
  { to: "/documents", label: "Mes documents", icon: FileStack },
  { to: "/assistant", label: "Assistant IA", icon: BrainCircuit },
  { to: "/quiz", label: "Générer un quiz", icon: BookOpenCheck },
  { to: "/study-plan", label: "Plan de révision", icon: CalendarDays },
  { to: "/correction", label: "Corriger une réponse", icon: CheckCheck },
  { to: "/mcp", label: "MCP & Outils", icon: Layers3 },
];

const titles: Record<string, string> = {
  "/": "Accueil",
  "/documents": "Mes documents",
  "/assistant": "Assistant IA",
  "/quiz": "Générer un quiz",
  "/study-plan": "Plan de révision",
  "/correction": "Corriger une réponse",
  "/mcp": "MCP & Outils",
};

export function AppShell() {
  const { status, apiError } = useApp();
  const { user, logout } = useAuth();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const location = useLocation();

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {mobileOpen && <button className="fixed inset-0 z-30 bg-slate-950/30 md:hidden" onClick={() => setMobileOpen(false)} aria-label="Fermer le menu" />}
      <aside
        className={cn(
          "fixed inset-y-0 left-0 z-40 flex w-[256px] flex-col border-r border-slate-200 bg-white transition-transform duration-200 md:translate-x-0",
          mobileOpen ? "translate-x-0" : "-translate-x-full md:translate-x-0",
        )}
      >
        <div className="flex h-[76px] items-center justify-between border-b border-slate-100 px-5">
          <NavLink to="/" className="flex items-center gap-3" onClick={() => setMobileOpen(false)}>
            <span className="grid h-10 w-10 place-items-center rounded-xl bg-indigo-600 text-white shadow-sm shadow-indigo-300">
              <Sparkles size={21} strokeWidth={2.2} />
            </span>
            <span>
              <span className="block text-[15px] font-bold tracking-tight text-slate-900">StudyMind <span className="text-indigo-600">AI</span></span>
              <span className="block text-[11px] font-medium text-slate-400">Votre espace de révision</span>
            </span>
          </NavLink>
          <button className="rounded-md p-1 text-slate-400 hover:bg-slate-100 md:hidden" onClick={() => setMobileOpen(false)} aria-label="Fermer le menu"><X size={18} /></button>
        </div>

        <div className="px-3 pt-7">
          <p className="mb-2 px-3 text-[10px] font-semibold uppercase tracking-[0.16em] text-slate-400">Espace de travail</p>
          <nav className="space-y-1">
            {navItems.map(({ to, label, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  cn(
                    "group flex items-center gap-3 rounded-lg px-3 py-2.5 text-[13px] font-medium transition-colors",
                    isActive ? "bg-indigo-50 text-indigo-700" : "text-slate-600 hover:bg-slate-50 hover:text-slate-900",
                  )
                }
              >
                {({ isActive }) => (
                  <>
                    <Icon size={18} strokeWidth={isActive ? 2.2 : 1.8} />
                    {label}
                  </>
                )}
              </NavLink>
            ))}
          </nav>
        </div>

        <div className="mt-auto px-3 pb-4">
          {settingsOpen && (
            <div className="mb-3 rounded-xl border border-slate-200 bg-white p-3 shadow-lg">
              <div className="flex items-center justify-between">
                <p className="text-xs font-semibold text-slate-800">Préférences</p>
                <button onClick={() => setSettingsOpen(false)} className="rounded p-1 text-slate-400 hover:bg-slate-100" aria-label="Fermer les préférences"><X size={14} /></button>
              </div>
              <p className="mt-2 text-[11px] leading-5 text-slate-500">Langue : Français<br />Thème : Clair<br />Mode : Démonstration locale</p>
            </div>
          )}
          <button onClick={() => setSettingsOpen((value) => !value)} className="mb-4 flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-[13px] font-medium text-slate-500 transition-colors hover:bg-slate-50 hover:text-slate-800">
            <Settings size={18} strokeWidth={1.8} /> Paramètres
          </button>
          <div className="rounded-xl border border-slate-100 bg-slate-50/70 px-3 py-3">
            <NavLink to="/account" className="block truncate text-xs font-semibold text-slate-800">{user?.display_name || user?.email}</NavLink>
            <p className="mt-1 truncate text-[11px] text-slate-500">{user?.email}</p>
            <button onClick={() => void logout()} className="mt-3 flex items-center gap-2 text-xs font-medium text-slate-600 hover:text-red-700"><LogOut size={14} />Se déconnecter</button>
          </div>
        </div>
      </aside>

      <div className="md:pl-[256px]">
        <header className="sticky top-0 z-20 flex h-[68px] items-center justify-between border-b border-slate-200/80 bg-white/90 px-4 backdrop-blur-md sm:px-7 lg:px-10">
          <div className="flex items-center gap-3">
            <button className="rounded-lg p-2 text-slate-500 hover:bg-slate-100 md:hidden" onClick={() => setMobileOpen(true)} aria-label="Ouvrir le menu"><Menu size={19} /></button>
            <h2 className="text-sm font-semibold text-slate-800">{titles[location.pathname] ?? "StudyMind AI"}</h2>
          </div>
          {(apiError || (status?.provider === "ollama" && status.ollama_reachable === false)) && <div className="text-xs text-amber-700">{apiError || "Ollama inaccessible"}</div>}
        </header>
        <main className="mx-auto max-w-[1440px] px-4 pb-7 pt-10 sm:px-7 sm:pb-9 sm:pt-12 lg:px-10">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
