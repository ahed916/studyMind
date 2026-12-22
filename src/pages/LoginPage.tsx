import { useState, type FormEvent } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

export function LoginPage() {
  const { user, login, loading } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();
  const from = (location.state as { from?: { pathname?: string; search?: string; hash?: string } } | null)?.from;
  const [email, setEmail] = useState(""); const [password, setPassword] = useState("");
  const [show, setShow] = useState(false); const [busy, setBusy] = useState(false); const [error, setError] = useState("");
  if (!loading && user) return <Navigate to={from?.pathname || "/"} replace />;
  async function submit(event: FormEvent) { event.preventDefault(); setBusy(true); setError(""); try { await login(email.trim(), password); navigate(`${from?.pathname || "/"}${from?.search || ""}${from?.hash || ""}`, { replace: true }); } catch (cause) { setError(cause instanceof Error ? cause.message : "Connexion impossible."); } finally { setBusy(false); } }
  return <main className="grid min-h-screen place-items-center bg-slate-50 p-4"><form onSubmit={submit} className="w-full max-w-md space-y-5 rounded-2xl border border-slate-200 bg-white p-7 shadow-sm">
    <div><Link to="/" className="text-sm font-semibold text-indigo-700">StudyMind</Link><h1 className="mt-3 text-2xl font-bold">Connexion</h1><p className="mt-1 text-sm text-slate-500">Connectez-vous pour retrouver votre espace de révision.</p></div>
    <label className="block text-sm font-medium">Adresse e-mail<input className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2" type="email" name="email" autoComplete="username" required value={email} onChange={(e) => setEmail(e.target.value)} /></label>
    <label className="block text-sm font-medium">Mot de passe<input className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2" type={show ? "text" : "password"} name="password" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} /></label>
    <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={show} onChange={(e) => setShow(e.target.checked)} />Afficher le mot de passe</label>
    {error && <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{error}</p>}
    <button disabled={busy} className="w-full rounded-lg bg-indigo-600 px-4 py-2.5 font-semibold text-white disabled:opacity-60">{busy ? "Connexion…" : "Se connecter"}</button>
    <p className="text-center text-sm text-slate-600">Pas encore de compte ? <Link className="font-medium text-indigo-700" to="/register">Créer un compte</Link></p>
  </form></main>;
}
