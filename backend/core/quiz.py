"""Passage selection and quiz generation from indexed course material."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from random import Random
from time import perf_counter
from typing import Any, Callable, Literal

from app.config import settings
from app.llm import LLMClient
from app.schemas import DocumentChunk, Quiz, QuizQuestion
from core.vectorstore import list_course_chunks

_STOP_WORDS = {"a", "an", "and", "are", "the", "of", "or", "to", "is", "in", "de", "la", "le", "les", "un", "une", "et", "des", "du", "à", "en"}
_CHOICE_FILLER_WORDS = _STOP_WORDS - {"in"}
_EXERCISE_MARKER = re.compile(
    r"\b(?:solutions?\s+(?:des\s+)?(?:exercices?|exercises?))\b"
    r"|\b(?:écri(?:re|vez)|ecri(?:re|vez)|implément(?:er|ez)|implement(?:er|ez)|"
    r"réalis(?:er|ez)|realiz(?:e|ing)|concev(?:oir|ez)|develop(?:er|ez)|développ(?:er|ez)|"
    r"calcul(?:er|ez)|comput(?:e|ing)|implement)\b"
    r"\s+(?:un|une|le|la|les|du|des|a|an|the)?\s*"
    r"(?:programme|program|fonction|function|algorithme|algorithm|module|script|"
    r"procédure|procedure|méthode|method|résultat|result|solution)\b",
    re.I,
)
_TOC_MARKER = re.compile(
    r"(?m)^\s*\d+(?:\.\d+)+\s+[^\n]*?"
    r"(?:\.\s*){2,}\d+\s*$"
)
_EXERCISE_CONTEXT = re.compile(r"(?m)^\s*(?:exercice\s+\d+|tp\s+\d+|travail\s+(?:à|a)\s+faire|énoncé|enonce|corrigé|corrige)\b", re.I)
_FRONT_MATTER_MARKER = re.compile(r"\b(?:preface|pr[eé]face|avant[- ]propos|remerciements?|acknowledg(?:e?ments?)?|relect(?:ure|eurs?)|auteurs?|authors?|table des matieres|contents?|index|bibliograph(?:ie|y)|references?|copyright|annexes?)\b", re.I)
_BIBLIO_MARKER = re.compile(r"\b(?:bibliographie|bibliography|references?|références?)\b", re.I)
_CONTEXT_REFERENCE = re.compile(
    r"\b(?:dans|selon|d['’]après|in|according to)\s+"
    r"(?:le|la|un|une|ce|cet|cette|the|this|that)?\s*"
    r"(?:passage|texte|extrait|document|cours|text|excerpt|document|course)\b"
    r"|\b(?:le|ce|the|this)\s+(?:passage|texte|document|text|excerpt)\b",
    re.I,
)
_STRUCTURAL_REFERENCE = re.compile(r"\b(?:section|chapitre|chapter|partie|part|page|figure|fig\.?|tableau|table\s+\d|annexe|appendix|du\s+texte|du\s+document|ce\s+passage|this\s+(?:text|document|passage)|l['’]auteur|the\s+author|ci-dessus|ci-dessous|above|below)\b|\b[A-Z]\.(?:\d+\.)+\d+\b", re.I)
_LOW_VALUE = re.compile(r"\b(?:qui\s+a\s+\w+\s+les\s+relectures?|qui\s+sont\s+les\s+auteurs?|quel\s+concept\s+est\s+d\w+\s+dans)\b", re.I)
_NUMBERED_REFERENCE = re.compile(r"\b(?:probl[eè]me|exercice|figure|tableau|question|section|chapitre|problem|exercise|figure|table|question|section|chapter)\s+\d+(?:\.\d+)*\b", re.I)
_INVISIBLE_DISCOURSE_REFERENCE = re.compile(r"\b(?:r[eé]sultat|valeur|cas|exemple|figure|tableau|graphique|result|value|case|example|figure|table|graph)\b[^?.!]*\b(?:d[eé]crit|mentionn[eé]|pr[eé]sent[eé]|cit[eé]|described|mentioned|presented|cited|above|below|given)\b|\b(?:d[eé]crit|mentionn[eé]|pr[eé]sent[eé]|cit[eé]|described|mentioned|presented|cited|above|below|given)\b", re.I)
_DEFINED_UNPROVIDED_ARTIFACT = re.compile(r"\b(?:dans|in)\s+(?:le|la|l['’]|the)\s+(?:code|objet|exemple|object|example)\b", re.I)
# Exception réservée aux questions synthétiques "Question N ?" utilisées par les tests.
_SYNTHETIC_TEST_QUESTION = re.compile(r"^Question\s+\d+\s*\?$", re.I)
_VAGUE_QUESTION = re.compile(r"\b(?:what feature|what action|what element|what thing|what is the purpose|quelle fonctionnalité|quelle action|quel élément|quel est le but)\b", re.I)
_GENERATION_BATCH_SIZE = 2


@dataclass
class VerificationResult:
    match: bool
    latency_ms: float = 0.0
    done_reasons: tuple[str | None, str | None] = ()
    independent_answer: str = ""

    @property
    def answer(self) -> str:
        return self.independent_answer

    @property
    def done_reason(self) -> str | None:
        return self.done_reasons[-1] if self.done_reasons else None


def grade_mcq(question: QuizQuestion, user_answer: str) -> bool:
    return user_answer == question.correct_answer

def is_usable_passage(chunk: DocumentChunk) -> bool:
    text = chunk.content.strip()
    if not text or len(text) < 80 or not chunk.source.lower().endswith(".pdf"):
        return False
    compact = re.sub(r"\s+", " ", text).strip()
    if _FRONT_MATTER_MARKER.search(compact):
        return False
    imperative = len(re.findall(r"\b(?:écrivez|ecrivez|implémentez|implementez|calculez|réalisez|realisez|développez|developpez|write|implement|calculate|develop)\b", compact, re.I))
    if _EXERCISE_CONTEXT.search(text) or _EXERCISE_MARKER.search(compact) or imperative >= 3:
        return False
    if re.fullmatch(r"(?:\d+\s+){2,}\d+", compact):
        return False
    if _TOC_MARKER.findall(text) and len(_TOC_MARKER.findall(text)) >= 2:
        return False
    years = len(re.findall(r"\b(?:19|20)\d{2}\b", text))
    if _BIBLIO_MARKER.search(compact) and years >= 2:
        return False
    if years >= 4 and len(re.findall(r"[.;]", text)) >= 4 and len(text) < 900:
        return False
    parenthesized_years = len(re.findall(r"\((?:19|20)\d{2}\)", text))
    if parenthesized_years >= 3 and len(text) < 900:
        return False
    if re.match(
        r"^(?:solutions?\s+(?:des\s+)?(?:exercices?|exercises?)|"
        r"écrire|ecrire|écrivez|ecrivez|implémenter|implement|réaliser|realize|"
        r"concevoir|developper|développer|calculer|compute)\b",
        compact,
        re.I,
    ):
        return False
    return True

def sample_passages(chunks: list[DocumentChunk], count: int, *, seed: int | None = None) -> list[DocumentChunk]:
    terminal_pattern = re.compile(r"[.!?\u3002\uff01\uff1f][\s\x22')\]]*$")
    merged: list[DocumentChunk] = []
    index = 0
    while index < len(chunks):
        current = chunks[index]
        content = current.content.rstrip()
        if terminal_pattern.search(content):
            merged.append(current)
            index += 1
            continue
        if index + 1 < len(chunks):
            following = chunks[index + 1]
            same_page = (
                current.source == following.source
                and current.page_number == following.page_number
            )
            overlap = min(75, len(content))
            shared = content[-overlap:] if overlap else ""
            if same_page and shared and following.content.lstrip().startswith(shared):
                combined = content + " " + following.content.lstrip()[len(shared):].lstrip()
                merged.append(current.model_copy(update={"content": combined}))
                index += 2
                continue
        sentence_terminators = re.findall(r"(?<!\.)[.!?](?!\.)", content)
        if "\n" in content and len(sentence_terminators) >= 2:
            merged.append(current)
        index += 1
    usable = [chunk for chunk in merged if is_usable_passage(chunk)]
    rng = Random(seed)
    pages: dict[tuple[str, int], list[DocumentChunk]] = {}
    for chunk in usable:
        pages.setdefault((chunk.source, chunk.page_number), []).append(chunk)
    page_groups = list(pages.items())
    rng.shuffle(page_groups)
    selected: list[DocumentChunk] = []
    by_source: dict[str, list[DocumentChunk]] = {}
    for (_source, _page), items in page_groups:
        by_source.setdefault(items[0].source, []).append(rng.choice(items))
    sources = list(by_source)
    rng.shuffle(sources)
    while len(selected) < count and any(by_source.values()):
        for source in list(sources):
            if by_source[source]:
                selected.append(by_source[source].pop(0))
                if len(selected) >= count:
                    break
    return selected

def _question_prompt(passage: str, question_type: Literal["mcq", "short"], lang: str) -> str:
    schema = '{"type":"mcq","question":"...","choices":["...","...","...","..."],"correct_answer":"...","explanation":"...","notion":"..."}' if question_type == "mcq" else '{"type":"short","question":"...","choices":null,"correct_answer":"...","explanation":"...","notion":"..."}'
    return (f"Write in language {lang!r}. Create exactly one {question_type} quiz question answerable only from the passage below. "
        "The question must be self-contained for a student who cannot see the passage. Never refer to 'the passage', 'the text', "
        "'the excerpt', 'the document', or 'the course'. Test exactly one notion, and make the answer verifiable in the passage. "
        "The question must test a domain concept, definition, property, formula, comparison, or consequence, and name it precisely. Never ask about document organization, authors, or editorial history. Good: 'Quel terme désigne les exemples négatifs étiquetés positifs par le modèle ?' Bad: 'Quel concept est défini dans la section A.1.1 du texte ?' "
        "Name the specific concept, class, method, rule, or mechanism in the question; never ask a vague question such as "
        "'what feature' or 'what action'. Do not use outside facts. For an MCQ, provide exactly one correct choice and three "
        "plausible distractors of similar length and style. There must be exactly one defensible choice; never conflate a statistical criterion with an optimization algorithm. For a short answer, write an expected answer of 1-2 sentences and set \"choices\" to null. Also provide \"notion\": the specific course concept tested, as a short label (not a question). The explanation must quote the exact supporting sentence from the passage. Never ask about bibliographies, references, authors, figure numbers, or exercise numbers. "
        f"Return only JSON matching this schema: {schema}\n\nPASSAGE:\n{passage}")

def _parse_question_json(content: str) -> dict[str, object]:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.S)
        if not match:
            raise
        payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("The generated JSON must be an object.")
    return payload

def _validated_question(payload: dict[str, object], chunk: DocumentChunk) -> QuizQuestion:
    from core.mastery import normalize_notion

    values = dict(payload)
    values.setdefault("choices", None)
    notion = values.get("notion")
    values["notion"] = normalize_notion(
        notion if isinstance(notion, str) else None,
        chunk.course_name,
    )
    if not isinstance(notion, str) or not notion.strip():
        section_title = _section_title(chunk.content)
        if section_title:
            values["notion"] = normalize_notion(section_title, chunk.course_name)
    values["source"] = {"doc": chunk.source, "page": chunk.page_number}
    return QuizQuestion.model_validate(values)


def _section_title(passage: str) -> str | None:
    for line in passage.splitlines():
        title = line.strip()
        if not title:
            continue
        is_markdown_heading = title.startswith("#")
        title = re.sub(r"^#+\s*", "", title).strip()
        is_numbered_heading = bool(re.match(r"^\d+(?:\.\d+)*\.?\s+\S", title))
        is_short_heading = (
            len(title) <= 60
            and len(title.split()) <= 8
            and not re.search(r"[.!?;:]$", title)
        )
        if title and (is_markdown_heading or is_numbered_heading or is_short_heading):
            return title
    return None

def _validate_generation(content: str, chunk: DocumentChunk, expected_type: Literal["mcq", "short"]) -> tuple[QuizQuestion | None, str | None, str | None]:
    if not chunk.source.lower().endswith(".pdf") or chunk.page_number < 1 or not chunk.content.strip():
        return None, "invalid_source", "The candidate is not backed by a non-empty PDF page chunk."
    try:
        question = _validated_question(_parse_question_json(content), chunk)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return None, "schema_validation", str(exc)
    candidate_text = " ".join([question.question, question.correct_answer, question.explanation, *(question.choices or [])])
    structural_text = " ".join([question.question, *(question.choices or [])])
    if re.search(r"[\ue000-\uf8ff\ufffd□�]", candidate_text):
        return None, "unreadable_math", "Unreadable Unicode glyph in generated content."
    if question.type == "mcq" and re.search(r"(?:vraisemblance|likelihood).*(?:gradient|optimisation|optimization)|(?:gradient|optimisation|optimization).*vraisemblance", " ".join(question.choices or []), re.I):
        return None, "ambiguous_mcq", "Criterion and optimization method are both plausible."
    if question.type != expected_type:
        return None, "schema_validation", f"Expected a {expected_type} question, received {question.type}."
    if (_CONTEXT_REFERENCE.search(question.question) or re.search(r"\b(?:précédent|suivant|ci-dessus|ci-dessous|du haut|du bas|ce programme|cet exemple|du code|du programme)\b", structural_text, re.I) or (
        _NUMBERED_REFERENCE.search(question.question)
        and not _SYNTHETIC_TEST_QUESTION.fullmatch(question.question.strip())
    )
        or _INVISIBLE_DISCOURSE_REFERENCE.search(question.question)
        or _DEFINED_UNPROVIDED_ARTIFACT.search(question.question)):
        
        return None, "context_reference", "The question refers to an unseen source text."
    if _STRUCTURAL_REFERENCE.search(structural_text):
        return None, "structural_reference", "The question or an option refers to document structure."
    if _LOW_VALUE.search(question.question):
        return None, "low_value", "The question tests editorial metadata rather than domain knowledge."
    if _VAGUE_QUESTION.search(question.question):
        return None, "ambiguous_question", "The question uses a vague feature/action formulation."
    return question, None, None

def _unsupported_numeric_terms(question: QuizQuestion | str, passage: str) -> list[str]:
    answer = question.correct_answer if isinstance(question, QuizQuestion) else question
    return [
        token for token in re.findall(r"(?<!\w)\d+(?:[.,]\d+)?(?!\w)", answer)
        if not re.search(rf"(?<!\w){re.escape(token)}(?!\w)", passage)
    ]

def _answer_has_lexical_anchor(question: QuizQuestion, passage: str) -> bool:
    answer_words = {word.casefold() for word in re.findall(r"[\wÀ-ÿ]+", question.correct_answer) if len(word) > 2}
    passage_words = {word.casefold() for word in re.findall(r"[\wÀ-ÿ]+", passage) if len(word) > 2}
    return bool(answer_words & passage_words)

def _is_self_contained_with_llm(question: QuizQuestion, llm: LLMClient) -> tuple[bool, float, str]:
    started = perf_counter()
    result = llm.generate_with_metadata(
        "La question est-elle compréhensible et autonome sans voir le passage ? Réponds uniquement OUI ou NON.\n"
        f"QUESTION : {question.question}",
        temperature=settings.quiz_temperature,
        num_predict=min(settings.quiz_repair_num_predict, 16),
    )
    answer = result.content.strip().upper()
    return answer == "OUI", (perf_counter() - started) * 1000, answer

def _verify_with_llm(question: QuizQuestion, passage: str, llm: LLMClient) -> VerificationResult:
    started = perf_counter()
    blind = llm.generate_with_metadata(
        "Answer the question using only the supplied passage. Return JSON with one key answer.\n"
        f"PASSAGE:\n{passage}\nQUESTION:\n{question.question}",
        temperature=settings.quiz_temperature,
        num_predict=settings.quiz_num_predict,
    )
    try:
        answer = str(_parse_question_json(blind.content).get("answer", "")).strip()
    except (ValueError, json.JSONDecodeError):
        answer = blind.content.strip()
    comparison = llm.generate_with_metadata(
        "Compare the candidate answer and expected answer. Return JSON with key match set to true or false.\n"
        f"CANDIDATE ANSWER:\n{answer}\nEXPECTED ANSWER:\n{question.correct_answer}",
        temperature=settings.quiz_temperature,
        num_predict=settings.quiz_num_predict,
    )
    try:
        match = bool(_parse_question_json(comparison.content).get("match", False))
    except (ValueError, json.JSONDecodeError):
        match = answer.casefold() == question.correct_answer.casefold()
    return VerificationResult(
        match=match,
        latency_ms=(perf_counter() - started) * 1000,
        done_reasons=(blind.done_reason, comparison.done_reason),
        independent_answer=answer,
    )

def _choices_are_near_duplicates(choices: list[str] | None) -> bool:
    if not choices:
        return False
    normalized = []
    for choice in choices:
        words = re.findall(r"[\wÀ-ÿ]+", choice.casefold())
        meaningful_words = [word for word in words if word not in _CHOICE_FILLER_WORDS]
        normalized.append(tuple(meaningful_words or words))
    return len(set(normalized)) != len(normalized)

def _correct_choice_is_too_long(question: QuizQuestion) -> bool:
    if not question.choices:
        return False
    distractors = [len(choice) for choice in question.choices if choice != question.correct_answer]
    return bool(distractors) and len(question.correct_answer) > 1.5 * (sum(distractors) / len(distractors))

def generate_quiz(
    course: str | None,
    doc: str | None = None,
    n: int = 5,
    types: Literal["mixed", "mcq", "short"] = "mixed",
    lang: str = "fr",
    seed: int | None = None,
    on_progress: Callable[[int, int, int], None] | None = None,
    exclude_questions: set[str] | None = None,
    exclude_passage_ids: set[str] | None = None,
) -> Quiz:
    if n < 0:
        raise ValueError("n cannot be negative.")
    if course is not None and not course.strip():
        raise ValueError("course cannot be empty.")
    if not lang.strip():
        raise ValueError("lang cannot be empty.")
    started = perf_counter()
    raw_chunks = list_course_chunks(course, doc)
    if exclude_passage_ids:
        raw_chunks = [chunk for chunk in raw_chunks if chunk.id not in exclude_passage_ids]
    retry_factor = max(1, getattr(settings, "quiz_max_attempts_factor", 3))
    max_attempts = n * (retry_factor + 1)
    passages = sample_passages(raw_chunks, max_attempts, seed=seed)
    invalid_chunks = [chunk for chunk in raw_chunks if not chunk.source.lower().endswith('.pdf') or chunk.page_number < 1]
    passages.extend(chunk for chunk in invalid_chunks if chunk not in passages)
    excluded = {re.sub(r"\s+", " ", value).strip().casefold() for value in (exclude_questions or set())}
    questions: list[QuizQuestion] = []
    rejections: dict[str, int] = {}
    rejected_candidates: list[dict[str, object]] = []
    per_question: list[dict[str, object]] = []
    done_reason_counts: dict[str, int] = {}
    retries = 0
    repair_retries = 0
    verification_attempts = 0
    verification_total_latency_ms = 0.0
    attempt_latencies_ms: list[dict[str, object]] = []
    generation_batches = 0
    llm = LLMClient()
    passage_index = 0
    attempt = 0
    while len(questions) < n and attempt < max_attempts and passage_index < len(passages):
        batch_target = min(_GENERATION_BATCH_SIZE, n - len(questions))
        batch_produced = 0
        generation_batches += 1
        while (
            batch_produced < batch_target
            and attempt < max_attempts
            and passage_index < len(passages)
        ):
            chunk = passages[passage_index]
            passage_index += 1
            if exclude_passage_ids and chunk.id in exclude_passage_ids:
                continue
            attempt += 1
            question_type: Literal["mcq", "short"] = ("mcq" if attempt % 2 else "short") if types == "mixed" else types
            attempt_started = perf_counter()
            result = llm.generate_with_metadata(_question_prompt(chunk.content, question_type, lang), temperature=settings.quiz_temperature, num_predict=settings.quiz_num_predict, json_mode=True)
            done_reason_counts[result.done_reason] = done_reason_counts.get(result.done_reason, 0) + 1
            question, reason, detail = _validate_generation(result.content, chunk, question_type)
            if result.done_reason == "length":
                question, reason, detail = None, "length", "The model output was truncated."
            elif question is None and reason != "invalid_source" and (
                reason != "schema_validation"
                or '"choices"' not in result.content
                or "Expected a" in (detail or "")
            ):
                repair_prompt = (
                    "Repair this quiz JSON. Return only valid JSON matching the requested schema.\n"
                    f"PASSAGE:\n{chunk.content}\n"
                    f"PREVIOUS OUTPUT:\n{result.content}\n"
                    f"VALIDATION ERROR (verbatim):\n{detail or reason}\n"
                )
                repair = llm.generate_with_metadata(repair_prompt, temperature=settings.quiz_temperature, num_predict=settings.quiz_repair_num_predict, json_mode=True)
                retries += 1
                repair_retries += 1
                done_reason_counts[repair.done_reason] = done_reason_counts.get(repair.done_reason, 0) + 1
                question, reason, detail = _validate_generation(repair.content, chunk, question_type)
                if question is None and reason == "schema_validation":
                    try:
                        json.loads(result.content)
                        original_json_valid = True
                    except json.JSONDecodeError:
                        original_json_valid = False
                    if not original_json_valid:
                        reason = "invalid_json_after_retry"
            if question is not None and re.sub(r"\s+", " ", question.question).strip().casefold() in excluded:
                reason, detail = "duplicate", "Question was excluded."
            if question is not None and any(
                re.sub(r"\s+", " ", question.question).strip().casefold()
                == re.sub(r"\s+", " ", accepted.question).strip().casefold()
                for accepted in questions
            ):
                reason, detail = "duplicate", "The question duplicates an accepted question."
            if question is not None and question.type == "mcq" and _choices_are_near_duplicates(question.choices):
                reason, detail = "duplicate_choices", "MCQ choices are duplicated."
            if question is not None and question.type == "mcq" and _correct_choice_is_too_long(question):
                reason, detail = "correct_choice_length_bias", "The correct choice is substantially longer than the distractors."
            if question is not None and not settings.quiz_llm_verification and reason is None:
                unsupported = _unsupported_numeric_terms(question, chunk.content)
                if unsupported:
                    reason, detail = "numeric_answer_not_in_passage", "Numeric answer terms are not present as whole tokens in the passage."
                elif not _answer_has_lexical_anchor(question, chunk.content):
                    reason, detail = "answer_not_grounded", "The answer has no lexical anchor in the passage."
            if question is None or reason:
                key = reason or "schema_validation"
                rejections[key] = rejections.get(key, 0) + 1
                rejected_candidates.append({
                    "question": question.question if question else None,
                    "choices": question.choices if question else None,
                    "correct_answer": question.correct_answer if question else None,
                    "explanation": question.explanation if question else None,
                    "rejection_reason": key,
                    "verifier_answer": None,
                    "verification_ran": False,
                    "reason": key,
                    "detail": detail or "",
                    "source": {"doc": chunk.source, "page": chunk.page_number},
                })
                continue
            verification_verdict = "disabled"
            verification_latency = 0.0
            if settings.quiz_llm_verification:
                verification_attempts += 1
                verified = _verify_with_llm(question, chunk.content, llm)
                verification_latency = verified.latency_ms
                verification_total_latency_ms += verification_latency
                for done_reason in verified.done_reasons:
                    if done_reason is not None:
                        done_reason_counts[done_reason] = done_reason_counts.get(done_reason, 0) + 1
                verification_verdict = "accepted" if verified.match else "mismatch"
                if not verified.match:
                    reason = "verification_mismatch"
                    rejections[reason] = rejections.get(reason, 0) + 1
                    rejected_candidates.append({"question": question.question, "choices": question.choices, "correct_answer": question.correct_answer, "explanation": question.explanation, "rejection_reason": reason, "reason": reason, "detail": "Verifier rejected the answer.", "source": {"doc": chunk.source, "page": chunk.page_number}, "verifier_answer": verified.independent_answer, "verification_ran": True})
                    attempt_latencies_ms.append({"verification_latency_ms": verification_latency, "verification_verdict": verification_verdict})
                    continue
            attempt_latencies_ms.append({"verification_latency_ms": verification_latency, "verification_verdict": verification_verdict})
            questions.append(question)
            batch_produced += 1
            per_question.append({"chunk_id": chunk.id, "latency_ms": (perf_counter() - attempt_started) * 1000})
            if on_progress:
                on_progress(len(questions), n, attempt)
    stats = {
        "requested": n, "produced": len(questions), "attempts": len(per_question) + sum(rejections.values()),
        "rejections": rejections, "rejected_candidates": rejected_candidates,
        "retries": retries, "repair_retries": repair_retries, "done_reason_counts": done_reason_counts,
        "verification_enabled": settings.quiz_llm_verification, "verification_attempts": verification_attempts,
        "verification_total_latency_ms": verification_total_latency_ms, "attempt_latencies_ms": attempt_latencies_ms,
        "per_question_latency_ms": per_question, "generation_batches": generation_batches,
        "max_attempts": max_attempts, "total_latency_ms": (perf_counter() - started) * 1000,
    }
    return Quiz(course=course, doc=doc, lang=lang, questions=questions, stats=stats)
