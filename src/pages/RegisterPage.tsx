import { useState, type FormEvent } from "react";
import { Link, Navigate, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../context/AuthContext";

export function RegisterPage() {
  const { user, register, loading } = useAuth(); const navigate = useNavigate(); const location = useLocation();
  const from = (location.state as { from?: { pathname?: string; search?: string; hash?: string } } | null)?.from;
  const [name, setName] = useState(""); const [email, setEmail] = useState(""); const [password, setPassword] = useState(""); const [confirm, setConfirm] = useState("");
  const [show, setShow] = useState(false); const [busy, setBusy] = useState(false); const [error, setError] = useState("");
  if (!loading && user) return <Navigate to={from?.pathname || "/"} replace />;
  async function submit(event: FormEvent) { event.preventDefault(); setError(""); const normalizedEmail = email.trim().toLowerCase(); if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(normalizedEmail)) { setError("Entrez une adresse e-mail valide."); return; } if (password.length < 10 || password.length > 128) { setError("Le mot de passe doit contenir de 10 à 128 caractères."); return; } if (["password123", "1234567890", "qwerty12345", "password1", "letmein1234"].includes(password.toLowerCase())) { setError("Choisissez un mot de passe moins courant."); return; } if (password.toLowerCase() === normalizedEmail) { setError("Le mot de passe ne doit pas être identique à l’adresse e-mail."); return; } if (password !== confirm) { setError("Les mots de passe ne correspondent pas."); return; } setBusy(true); try { await register(normalizedEmail, password, name.trim() || undefined); navigate(`${from?.pathname || "/"}${from?.search || ""}${from?.hash || ""}`, { replace: true }); } catch (cause) { setError(cause instanceof Error ? cause.message : "Création du compte impossible."); } finally { setBusy(false); } }
  return <main className="grid min-h-screen place-items-center bg-slate-50 p-4"><form onSubmit={submit} className="w-full max-w-md space-y-4 rounded-2xl border border-slate-200 bg-white p-7 shadow-sm">
    <div><Link to="/" className="text-sm font-semibold text-indigo-700">StudyMind</Link><h1 className="mt-3 text-2xl font-bold">Créer un compte</h1><p className="mt-1 text-sm text-slate-500">Votre compte reste sur cette installation StudyMind.</p></div>
    <label className="block text-sm font-medium">Nom affiché (facultatif)<input className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2" name="name" autoComplete="name" maxLength={60} value={name} onChange={(e) => setName(e.target.value)} /></label>
    <label className="block text-sm font-medium">Adresse e-mail<input className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2" type="email" name="email" autoComplete="username" required value={email} onChange={(e) => setEmail(e.target.value)} /></label>
    <label className="block text-sm font-medium">Mot de passe<input className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2" type={show ? "text" : "password"} name="password" autoComplete="new-password" minLength={10} maxLength={128} required value={password} onChange={(e) => setPassword(e.target.value)} /></label>
    <label className="block text-sm font-medium">Confirmer le mot de passe<input className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2" type={show ? "text" : "password"} name="confirm" autoComplete="new-password" required value={confirm} onChange={(e) => setConfirm(e.target.value)} /></label>
    <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={show} onChange={(e) => setShow(e.target.checked)} />Afficher les mots de passe</label>
    {error && <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{error}</p>}
    <button disabled={busy} className="w-full rounded-lg bg-indigo-600 px-4 py-2.5 font-semibold text-white disabled:opacity-60">{busy ? "Création…" : "Créer mon compte"}</button>
    <p className="text-center text-sm text-slate-600">Déjà inscrit ? <Link className="font-medium text-indigo-700" to="/login">Se connecter</Link></p>
  </form></main>;
}
