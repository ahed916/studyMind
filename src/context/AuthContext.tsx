import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { api, cancelAllPolling, type AuthUser } from "../services/api";

interface AuthContextValue {
  user: AuthUser | null;
  loading: boolean;
  login: (email: string, password: string) => Promise<void>;
  register: (email: string, password: string, displayName?: string) => Promise<void>;
  logout: () => Promise<void>;
  logoutAll: () => Promise<void>;
  changePassword: (currentPassword: string, newPassword: string) => Promise<void>;
}
const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [loading, setLoading] = useState(true);
  useEffect(() => {
    let live = true;
    // Le CSRF doit être obtenu avant /auth/me : sinon un 401 déclenche un
    // refresh concurrent sans jeton CSRF, ce qui produit le spam 403 au boot.
    void api.csrf().then(() => api.authMe()).then((result) => { if (live) setUser(result.user); }).catch(() => { if (live) setUser(null); }).finally(() => { if (live) setLoading(false); });
    const expire = () => { setUser(null); setLoading(false); };
    window.addEventListener("studymind:session-expired", expire);
    return () => { live = false; window.removeEventListener("studymind:session-expired", expire); };
  }, []);
  const value = useMemo<AuthContextValue>(() => ({ user, loading,
    async login(email, password) { const result = await api.login(email, password); setUser(result.user); },
    async register(email, password, displayName) { const result = await api.register(email, password, displayName); setUser(result.user); },
    async logout() { try { await api.logout(); } finally { cancelAllPolling(); setUser(null); localStorage.clear(); window.dispatchEvent(new Event("studymind:logout")); } },
    async logoutAll() { await api.logoutAll(); cancelAllPolling(); setUser(null); localStorage.clear(); window.dispatchEvent(new Event("studymind:logout")); },
    async changePassword(currentPassword, newPassword) { await api.changePassword(currentPassword, newPassword); },
  }), [user, loading]);
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() { const value = useContext(AuthContext); if (!value) throw new Error("useAuth must be used inside AuthProvider"); return value; }
