export type ProcessingStatus = "pending" | "processing" | "indexed" | "error";
export type DocumentType = "course" | "exam";

export interface Course {
  id: string;
  name: string;
  shortName: string;
}

export interface CourseDocument {
  id: string;
  name: string;
  courseId: string;
  documentType: DocumentType;
  uploadedAt: string;
  pages: number;
  status: ProcessingStatus;
  size: number;
  chunks?: number;
}

export interface Citation {
  documentId: string;
  documentName: string;
  courseName: string;
  page: number;
  similarity: number;
  excerpt?: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: string;
  citations?: Citation[];
  retrieval?: { chunks: number; similarity: number; sources: number };
  insufficient?: boolean;
}

export interface QuizQuestion {
  question_id?: string;
  position?: number;
  type?: "mcq" | "short";
  prompt: string;
  options?: string[];
  answer?: number;
  explanation?: string;
  page: number;
  source?: { doc: string; page: number };
}

export interface QuizResult {
  id: string;
  courseId: string;
  documentId: string;
  score: number;
  total: number;
  completedAt: string;
}

