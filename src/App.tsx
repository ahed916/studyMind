import { BrowserRouter, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/AppShell";
import { AppProvider } from "./context/AppContext";
import { AssistantPage } from "./pages/AssistantPage";
import { CorrectionPage } from "./pages/CorrectionPage";
import { DocumentsPage } from "./pages/DocumentsPage";
import { HomePage } from "./pages/HomePage";
import { McpPage } from "./pages/McpPage";
import { QuizPage } from "./pages/QuizPage";
import { StudyPlanPage } from "./pages/StudyPlanPage";
import { AuthProvider } from "./context/AuthContext";
import { ProtectedRoute } from "./components/ProtectedRoute";
import { LoginPage } from "./pages/LoginPage";
import { RegisterPage } from "./pages/RegisterPage";
import { AccountPage } from "./pages/AccountPage";

export default function App() {
  return (
    <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
      <AuthProvider>
      <AppProvider>
        <Routes>
          <Route path="/login" element={<LoginPage />} />
          <Route path="/register" element={<RegisterPage />} />
          <Route element={<ProtectedRoute />}>
          <Route element={<AppShell />}>
            <Route index element={<HomePage />} />
            <Route path="documents" element={<DocumentsPage />} />
            <Route path="assistant" element={<AssistantPage />} />
            <Route path="quiz" element={<QuizPage />} />
            <Route path="study-plan" element={<StudyPlanPage />} />
            <Route path="correction" element={<CorrectionPage />} />
            <Route path="mcp" element={<McpPage />} />
            <Route path="account" element={<AccountPage />} />
          </Route>
          </Route>
        </Routes>
      </AppProvider>
      </AuthProvider>
    </BrowserRouter>
  );
}
