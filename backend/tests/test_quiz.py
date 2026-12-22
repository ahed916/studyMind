import json
import os
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app.config import settings
from app.llm import GenerationResult
from app.schemas import DocumentChunk, Quiz, QuizQuestion
from core.quiz import (
    VerificationResult,
    _is_self_contained_with_llm,
    _question_prompt,
    _validate_generation,
    _choices_are_near_duplicates,
    _unsupported_numeric_terms,
    _verify_with_llm,
    generate_quiz,
    grade_mcq,
    is_usable_passage,
    sample_passages,
)


def test_duplicate_candidate_is_rejected(monkeypatch):
    chunks = [_chunk("cours.pdf", page, _passage()) for page in (1, 2)]
    _mock_quiz(monkeypatch, chunks, [(_mcq_response(), "stop", 10)] * 2, factor=1)
    quiz = generate_quiz("Python", n=2, types="mcq")
    assert quiz.stats["produced"] == 1
    assert quiz.stats["rejections"]["duplicate"] == 1


def test_navigation_points_are_excluded_but_normal_paragraph_is_kept():
    navigation = _chunk("cours.pdf", 5, "Sommaire\nIntroduction ........ 5\nModèles ........ 12")
    normal = _chunk("cours.pdf", 6, _passage())
    assert not is_usable_passage(navigation)
    assert is_usable_passage(normal)


def test_isolated_broken_glyph_does_not_discard_useful_passage():
    chunk = _chunk("cours.pdf", 7, _passage() + " Le symbole □β est secondaire.")
    assert is_usable_passage(chunk)


def test_underspecified_transformation_question_is_rejected():
    question = QuizQuestion.model_validate(_question(
        question="Quelle transformation permet de rendre la fonction de décision linéaire dans l'espace des caractéristiques ?"
    ))
    llm = Mock()
    llm.generate_with_metadata.return_value = GenerationResult("NON", "stop", 1)
    accepted, _, answer = _is_self_contained_with_llm(question, llm)
    assert accepted is False
    assert answer == "NON"


def test_prompt_preserves_requested_language():
    assert "language 'fr'" in _question_prompt("Un passage français.", "short", "fr")
    assert "language 'en'" in _question_prompt("An English passage.", "short", "en")


def test_vague_feature_question_is_rejected():
    result, reason, detail = _validate_generation(
        json.dumps(_question(question="What feature automatically handles these tasks?")),
        _chunk("cours.pdf", 121, _passage()),
        "mcq",
    )
    assert result is None
    assert reason == "ambiguous_question"
    assert "vague" in detail


@pytest.mark.parametrize("independent, match", [("accélérer la recherche en évitant toutes les distances", True), ("les arbres kd trient les données par date", False)])
def test_knn_objective_reformulation_is_not_literal_but_false_answer_is_rejected(independent, match):
    question = QuizQuestion.model_validate(_question(
        question="Quelle est l'idée sous-jacente des arbres kd / tables de hachage pour le KNN ?",
        correct_answer="regrouper les exemples proches",
        choices=["regrouper les exemples proches", "réduire les couleurs", "trier par date", "supprimer les données"],
    ))
    llm = Mock()
    llm.generate_with_metadata.side_effect = [
        GenerationResult(json.dumps({"answer": independent}), "stop", 1),
        GenerationResult(json.dumps({"match": match}), "stop", 1),
    ]
    result = _verify_with_llm(question, "Les exemples proches sont regroupés pour accélérer la recherche.", llm)
    assert result.match is match


def test_candidate_without_pdf_source_or_page_is_rejected(monkeypatch):
    chunk = _chunk("notes.txt", 1, _passage())
    _mock_quiz(monkeypatch, [chunk], [(_mcq_response(), "stop", 10)], factor=1)
    quiz = generate_quiz("Python", n=1, types="mcq")
    assert quiz.stats["produced"] == 0
    assert quiz.stats["rejections"]["invalid_source"] == 1


def test_accepted_questions_are_excluded_on_retry(monkeypatch):
    chunk = _chunk("cours.pdf", 1, _passage())
    _mock_quiz(monkeypatch, [chunk], [(_mcq_response(), "stop", 10)], factor=1)
    quiz = generate_quiz("Python", n=1, types="mcq", exclude_questions={"Que relie un dictionnaire ?"})
    assert quiz.stats["produced"] == 0
    assert quiz.stats["rejections"]["duplicate"] == 1
from scripts.quiz_demo import _save_run


def _question(**overrides):
    values = {
        "type": "mcq",
        "question": "Quel terme est utilisé ?",
        "choices": ["alpha", "beta", "gamma", "delta"],
        "correct_answer": "alpha",
        "explanation": "Le passage nomme alpha.",
        "source": {"doc": "cours.pdf", "page": 12},
    }
    values.update(overrides)
    return values


def _chunk(doc, page, content, chunk_id=None):
    return DocumentChunk(
        id=chunk_id or f"{doc}-{page}",
        document_id=doc,
        content=content,
        page_number=page,
        course_name="Python",
        document_type="course",
        source=doc,
    )


def _passage():
    return (
        "Un dictionnaire associe des cles a des valeurs. "
        "Les cles d'un dictionnaire sont uniques et permettent d'acceder "
        "aux valeurs correspondantes. "
    ) * 3


def _mcq_response(
    answer="cles et valeurs",
    choices=None,
    question="Que relie un dictionnaire ?",
):
    return json.dumps(
        {
            "type": "mcq",
            "question": question,
            "choices": choices
            or ["cles et valeurs", "des arbres", "des fichiers", "des classes"],
            "correct_answer": answer,
            "explanation": "Le passage indique que les cles sont associees aux valeurs.",
            "source": {"doc": "invented.pdf", "page": 999},
        }
    )


def _short_response(answer="cles et valeurs"):
    return json.dumps(
        {
            "type": "short",
            "question": "Que relie un dictionnaire ?",
            "choices": None,
            "correct_answer": answer,
            "explanation": "Le passage indique que les cles sont associees aux valeurs.",
        }
    )


def _mock_quiz(monkeypatch, chunks, responses, factor=3):
    llm = Mock()
    llm.generate_with_metadata.side_effect = [
        GenerationResult(
            content=response,
            done_reason=done_reason,
            eval_count=eval_count,
        )
        for response, done_reason, eval_count in responses
    ]
    monkeypatch.setattr(
        "core.quiz.list_course_chunks",
        Mock(return_value=chunks),
    )
    monkeypatch.setattr("core.quiz.LLMClient", lambda: llm)
    monkeypatch.setattr(settings, "quiz_max_attempts_factor", factor)
    monkeypatch.setattr(settings, "quiz_llm_verification", False)
    return llm


def test_quiz_accepts_valid_mcq_and_short_answer():
    mcq = QuizQuestion.model_validate(_question())
    short = QuizQuestion.model_validate(
        _question(
            type="short",
            choices=None,
            correct_answer="alpha",
        )
    )

    assert mcq.source.doc == "cours.pdf"
    assert short.choices is None


def test_short_answer_choices_default_to_none():
    values = _question(type="short", choices=None, correct_answer="alpha")
    del values["choices"]

    question = QuizQuestion.model_validate(values)

    assert question.choices is None


def test_mcq_without_choices_is_rejected():
    values = _question()
    del values["choices"]

    with pytest.raises(ValidationError):
        QuizQuestion.model_validate(values)


@pytest.mark.parametrize(
    "overrides",
    [
        {"choices": ["alpha", "beta", "gamma"]},
        {"choices": ["alpha", "beta", "gamma", ""]},
        {"choices": ["alpha", "beta", "gamma", "alpha"]},
        {"correct_answer": "epsilon"},
        {"choices": None},
    ],
)
def test_mcq_rejects_invalid_choices_or_answer(overrides):
    with pytest.raises(ValidationError):
        QuizQuestion.model_validate(_question(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"choices": ["alpha", "beta", "gamma", "delta"]},
        {"choices": None, "correct_answer": "  "},
    ],
)
def test_short_answer_requires_no_choices_and_nonempty_answer(overrides):
    values = _question(type="short", choices=None)
    values.update(overrides)
    with pytest.raises(ValidationError):
        QuizQuestion.model_validate(values)


def test_quiz_contains_typed_questions_and_stats():
    quiz = Quiz.model_validate(
        {
            "course": "Python",
            "doc": None,
            "lang": "fr",
            "questions": [_question()],
            "stats": {"requested": 1},
        }
    )

    assert isinstance(quiz.questions[0], QuizQuestion)
    assert quiz.stats["requested"] == 1


def test_demo_result_json_preserves_rejected_candidates(tmp_path, monkeypatch):
    candidates = [
        {
            "question": "Question?",
            "choices": None,
            "correct_answer": "Answer",
            "explanation": "Support.",
            "rejection_reason": "answer_not_grounded",
            "source": {"doc": "cours.pdf", "page": 4},
            "verifier_answer": "Independent answer",
        }
    ]
    quiz = Quiz(
        course="Python",
        lang="fr",
        questions=[],
        stats={"rejected_candidates": candidates},
    )
    monkeypatch.setattr("scripts.quiz_demo.RESULTS_DIR", tmp_path)

    path = _save_run("timestamp", "sample", quiz, {})
    payload = json.loads(path.read_text(encoding="utf-8"))

    assert payload["stats"]["rejected_candidates"] == candidates
    assert payload["rejected_candidates"] == candidates


def test_passage_sampling_skips_short_and_navigation_pages():
    prose = (
        "Une fonction reçoit des paramètres et renvoie une valeur. "
        "Elle permet de réutiliser un traitement dans plusieurs endroits. "
    ) * 3
    chunks = [
        _chunk("course.pdf", 1, prose[:100]),
        _chunk(
            "course.pdf",
            2,
            "Sommaire " + ("Chapitre 1 ............ 12\n" * 20),
        ),
        _chunk("course.pdf", 3, prose),
    ]

    selected = sample_passages(chunks, 3, seed=7)

    assert [chunk.page_number for chunk in selected] == [3]


def test_passage_sampling_skips_bibliography_and_exercise_chunks():
    prose = _passage()
    chunks = [
        _chunk("course.pdf", 1, prose),
        _chunk(
            "course.pdf",
            2,
            "Bibliographie\n" + ("Martin (1998), Dupont (2004). " * 12),
        ),
        _chunk(
            "course.pdf",
            3,
            "Solutions des exercices\n" + ("Exercice 4: calculez le résultat. " * 8),
        ),
        _chunk(
            "course.pdf",
            4,
            "Les auteurs publient leur résultat. " * 7
            + "(1998) (2004) (2012).",
        ),
    ]

    selected = sample_passages(chunks, 4, seed=4)

    assert [chunk.page_number for chunk in selected] == [1]
    assert all(is_usable_passage(chunk) for chunk in selected)


@pytest.mark.parametrize("instruction", [
    "Écrire un programme qui tire une carte.",
    "Écrire un programme qui tire une carte et doit afficher son nom.",
])
def test_exercise_instructions_are_excluded(instruction):
    content = instruction + " " + ("Consigne pratique. " * 30)
    assert not is_usable_passage(_chunk("cours.pdf", 1, content))


@pytest.mark.parametrize("word", ["calculer", "écrire", "afficher"])
def test_course_explanations_with_instruction_words_are_kept(word):
    content = (f"Dans ce chapitre, on explique comment {word} une valeur. " * 8)
    assert is_usable_passage(_chunk("cours.pdf", 1, content))


@pytest.mark.parametrize("content", [
    "Cette explication revient à l'exercice précédent, puis présente la notion. " * 8,
    "L'exercice licite de ces droits est décrit dans ce texte juridique. " * 8,
    "Exemple interactif : >>> n = 3 puis >>> print(n). " * 8,
])
def test_references_examples_and_legal_uses_of_exercice_are_kept(content):
    assert is_usable_passage(_chunk("cours.pdf", 1, content))


def test_spaced_dot_leader_table_of_contents_is_skipped():
    contents = (
        "3.1.3 Validation croisée . . . . . . . . . . 37\n"
        "3.1.4 Bootstrap . . . . . . . . . . . . . . 39\n"
        "3.2 Critères de performance . . . . . . . . 40\n"
        "3.2.1 Matrice de confusion et critères dérivés . . 41\n"
    ) * 3 + "Cette page se termine par une phrase complète."

    assert not is_usable_passage(_chunk("course.pdf", 1, contents))
    assert sample_passages([_chunk("course.pdf", 1, contents)], 1) == []


def test_incomplete_chunk_is_merged_with_overlapping_next_chunk():
    prefix = _passage().strip()
    incomplete = prefix[:-1] + " qui reste incomplète"
    suffix = incomplete[-75:] + " et se termine correctement."
    chunks = [
        _chunk("course.pdf", 9, incomplete, chunk_id="first"),
        _chunk("course.pdf", 9, suffix, chunk_id="second"),
    ]

    selected = sample_passages(chunks, 1, seed=5)

    assert len(selected) == 1
    assert selected[0].page_number == 9
    assert selected[0].id == chunks[0].id
    assert selected[0].content.endswith("correctement.")
    assert "qui reste incomplète et se termine" in selected[0].content


def test_incomplete_chunk_without_next_chunk_is_skipped():
    incomplete = _passage().strip()[:-1] + " sans terminaison"

    assert sample_passages([_chunk("course.pdf", 1, incomplete)], 1) == []


def test_passage_sampling_keeps_complete_text_before_multiline_footer():
    passage = _passage() + "\nSéance 1 · Chapitre · 12"

    selected = sample_passages([_chunk("course.pdf", 1, passage)], 1)

    assert len(selected) == 1
    assert selected[0].content == passage


def test_mcq_choices_with_only_filler_word_differences_are_duplicates():
    assert _choices_are_near_duplicates(["IN OUT", "IN ET OUT", "A", "B"])
    assert not _choices_are_near_duplicates(["IN", "OUT", "IN OUT", "OUT IN"])


def test_passage_sampling_is_seeded_unique_by_page_and_spread():
    prose = (
        "Une fonction reçoit des paramètres et renvoie une valeur. "
        "Elle permet de réutiliser un traitement dans plusieurs endroits. "
    ) * 3
    chunks = [
        _chunk("a.pdf", page, prose)
        for page in range(1, 11)
    ] + [_chunk("b.pdf", 1, prose), _chunk("b.pdf", 2, prose)]

    first = sample_passages(chunks, 6, seed=13)
    second = sample_passages(chunks, 6, seed=13)

    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
    assert len({(chunk.source, chunk.page_number) for chunk in first}) == 6
    assert {chunk.source for chunk in first} == {"a.pdf", "b.pdf"}
    assert len([chunk for chunk in first if chunk.source == "b.pdf"]) == 2


def test_generate_quiz_validates_result_and_uses_metadata_source(monkeypatch):
    passage = _passage()
    chunk = _chunk("cours.pdf", 27, passage)
    llm = _mock_quiz(
        monkeypatch, [chunk], [(_mcq_response(), "stop", 80)], factor=1
    )

    quiz = generate_quiz("Python", doc="cours.pdf", n=1, types="mcq", seed=3)

    assert len(quiz.questions) == 1
    assert quiz.questions[0].source.doc == "cours.pdf"
    assert quiz.questions[0].source.page == 27
    assert quiz.questions[0].correct_answer in quiz.questions[0].choices
    assert quiz.stats["produced"] == 1
    assert quiz.stats["done_reason_counts"] == {"stop": 1}
    llm.generate_with_metadata.assert_called_once()


def test_generate_quiz_accepts_valid_short_answer(monkeypatch):
    chunk = _chunk("cours.pdf", 1, _passage())
    _mock_quiz(monkeypatch, [chunk], [(_short_response(), "stop", 20)], factor=1)

    quiz = generate_quiz("Python", n=1, types="short")

    assert quiz.questions[0].type == "short"
    assert quiz.questions[0].choices is None


def test_generate_quiz_calls_progress_after_each_accepted_question(monkeypatch):
    chunks = [
        _chunk("cours.pdf", 1, _passage()),
        _chunk("cours.pdf", 2, _passage()),
    ]
    _mock_quiz(
        monkeypatch,
        chunks,
        [
            (_mcq_response(question="Que relie un dictionnaire ?"), "stop", 20),
            (_mcq_response(question="Que définit une variable ?"), "stop", 20),
        ],
        factor=1,
    )
    progress = []

    result = generate_quiz(
        "Python",
        n=2,
        types="mcq",
        on_progress=lambda produced, requested, attempts: progress.append(
            (produced, requested, attempts)
        ),
    )

    assert len(result.questions) == 2
    assert progress == [(1, 2, 1), (2, 2, 2)]


def test_mixed_type_sequence_advances_after_a_rejected_attempt(monkeypatch):
    chunks = [
        _chunk("cours.pdf", 1, _passage()),
        _chunk("cours.pdf", 2, _passage()),
    ]
    llm = _mock_quiz(
        monkeypatch,
        chunks,
        [
            (_short_response(), "stop", 20),
            (_short_response(), "stop", 20),
            (_short_response(), "stop", 20),
        ],
        factor=2,
    )

    quiz = generate_quiz("Python", n=1, types="mixed", seed=1)

    assert quiz.stats["attempts"] == 2
    assert quiz.stats["rejections"] == {"schema_validation": 1}
    assert quiz.stats["repair_retries"] == 1
    assert quiz.questions[0].type == "short"
    assert '"type":"mcq"' in llm.generate_with_metadata.call_args_list[0].args[0]
    assert '"type":"short"' in llm.generate_with_metadata.call_args_list[2].args[0]


def test_invalid_json_is_repaired_once_and_accepted(monkeypatch):
    chunk = _chunk("cours.pdf", 1, _passage())
    llm = _mock_quiz(
        monkeypatch,
        [chunk],
        [("{broken", "stop", 10), (_mcq_response(), "stop", 20)],
        factor=1,
    )

    quiz = generate_quiz("Python", n=1, types="mcq")

    assert quiz.stats["retries"] == 1
    assert quiz.stats["produced"] == 1
    repair_prompt = llm.generate_with_metadata.call_args_list[1].args[0]
    assert "PREVIOUS OUTPUT:\n{broken" in repair_prompt
    assert "VALIDATION ERROR (verbatim)" in repair_prompt
    assert "Expecting property name" in repair_prompt


def test_schema_failure_repair_includes_exact_error_and_previous_output(monkeypatch):
    chunk = _chunk("cours.pdf", 1, _passage())
    invalid = json.dumps(
        {
            "type": "mcq",
            "question": "Que relie un dictionnaire ?",
            "correct_answer": "cles et valeurs",
            "explanation": "Le passage le dit.",
        }
    )
    llm = _mock_quiz(
        monkeypatch,
        [chunk],
        [(invalid, "stop", 20), (_mcq_response(), "stop", 25)],
        factor=1,
    )
    monkeypatch.setattr(settings, "quiz_num_predict", 800)
    monkeypatch.setattr(settings, "quiz_repair_num_predict", 128)

    quiz = generate_quiz("Python", n=1, types="mcq")

    original_call, repair_call = llm.generate_with_metadata.call_args_list
    repair_prompt = repair_call.args[0]
    assert quiz.stats["repair_retries"] == 1
    assert invalid in repair_prompt
    assert "VALIDATION ERROR (verbatim)" in repair_prompt
    assert "MCQ questions must have exactly four choices." in repair_prompt
    assert repair_prompt.startswith("Repair this quiz JSON.")
    assert repair_prompt.index("PASSAGE:") < 350
    assert original_call.kwargs["num_predict"] == 800
    assert repair_call.kwargs["num_predict"] == 128
    assert repair_call.kwargs["num_predict"] < original_call.kwargs["num_predict"]


def test_prompt_requests_quoted_support_and_balanced_mcq_distractors():
    prompt = _question_prompt(_passage(), "mcq", "fr")
    short_prompt = _question_prompt(_passage(), "short", "fr")

    assert "similar length and style" in prompt
    assert "quote the exact supporting sentence" in prompt
    assert "authors, figure numbers, or exercise numbers" in prompt
    assert '"choices":null' in short_prompt
    assert 'set "choices" to null' in short_prompt


@pytest.mark.parametrize(
    "question",
    [
        "Que signifie ce résultat dans le contexte décrit ?",
        "Quelle méthode utiliser pour résoudre le problème 11.8 ?",
    ],
)
def test_non_self_contained_references_are_rejected(question):
    chunk = _chunk("cours.pdf", 1, _passage())
    payload_data = json.loads(_mcq_response())
    payload_data["question"] = question
    payload = json.dumps(payload_data)

    result, reason, detail = _validate_generation(payload, chunk, "mcq")

    assert result is None
    assert reason == "context_reference"
    assert detail


def test_explicit_concept_question_is_accepted():
    chunk = _chunk("cours.pdf", 1, _passage())
    question = (
        "Quelle est une cause possible d'erreurs dans les données "
        "d'apprentissage supervisé ?"
    )
    payload_data = json.loads(_mcq_response(
        answer="des erreurs dans les données d'apprentissage",
        choices=[
            "des erreurs dans les données d'apprentissage",
            "une absence totale de modèle",
            "un écran trop lumineux",
            "un fichier sans extension",
        ],
    ))
    payload_data["question"] = question
    payload = json.dumps(payload_data)

    result, reason, detail = _validate_generation(payload, chunk, "mcq")

    assert result is not None


@pytest.mark.parametrize(
    "question",
    [
        "What method is used in the code to obtain a unique identifier?",
        "Which method sets the cannon angle in the object?",
        "What is the role of the cannons in the game described?",
    ],
)
def test_invisible_example_context_is_rejected(question):
    payload = json.loads(_mcq_response())
    payload["question"] = question
    result, reason, detail = _validate_generation(
        json.dumps(payload), _chunk("cours.pdf", 1, _passage()), "mcq"
    )
    assert result is None
    assert reason == "context_reference"
    assert "unseen" in detail


@pytest.mark.parametrize(
    "question",
    [
        "What does the def instruction introduce in Python?",
        "What encoding standard represents French characters using UTF-8?",
        "Which SQL DELETE command removes a record from a table?",
    ],
)
def test_general_named_concepts_are_accepted(question):
    payload = json.loads(_mcq_response())
    payload["question"] = question
    result, reason, detail = _validate_generation(
        json.dumps(payload), _chunk("cours.pdf", 1, _passage()), "mcq"
    )
    assert result is not None, (reason, detail)
    assert reason is None
    assert detail is None


def test_self_containment_check_receives_only_question():
    question = QuizQuestion.model_validate(_question(question="Pourquoi ce concept est-il utile ?"))
    llm = Mock()
    llm.generate_with_metadata.return_value = GenerationResult("OUI", "stop", 3)

    accepted, _, answer = _is_self_contained_with_llm(question, llm)

    prompt = llm.generate_with_metadata.call_args.args[0]
    assert accepted is True
    assert answer == "OUI"
    assert question.question in prompt
    assert "PASSAGE" not in prompt
    assert "CHUNK" not in prompt


def test_verifier_uses_blind_answer_then_strict_equivalence_json():
    question = QuizQuestion.model_validate(_question())
    llm = Mock()
    llm.generate_with_metadata.side_effect = [
        GenerationResult('{"answer":"alpha"}', "stop", 8),
        GenerationResult('{"match":true}', "stop", 4),
    ]
    passage = "A passage about a term."

    result = _verify_with_llm(question, passage, llm)

    blind_prompt = llm.generate_with_metadata.call_args_list[0].args[0]
    comparison_prompt = llm.generate_with_metadata.call_args_list[1].args[0]
    assert passage in blind_prompt
    assert question.question in blind_prompt
    assert question.correct_answer not in blind_prompt
    assert "choices" not in blind_prompt
    assert question.correct_answer in comparison_prompt
    assert "alpha" in comparison_prompt
    assert passage not in comparison_prompt
    assert result.match is True
    assert result.independent_answer == "alpha"
    assert result.done_reasons == ("stop", "stop")


def test_verification_mismatch_is_rejected_and_latency_is_recorded(monkeypatch):
    chunk = _chunk("cours.pdf", 1, _passage())
    _mock_quiz(
        monkeypatch,
        [chunk],
        [(_mcq_response(), "stop", 30)],
        factor=1,
    )
    monkeypatch.setattr(settings, "quiz_llm_verification", True)
    monkeypatch.setattr(
        "core.quiz._verify_with_llm",
        Mock(
            return_value=VerificationResult(
                False, 27.5, ("stop", "stop"), "blind answer"
            )
        ),
    )

    quiz = generate_quiz("Python", n=1, types="mcq")

    assert quiz.questions == []
    assert quiz.stats["rejections"] == {"verification_mismatch": 1}
    assert quiz.stats["verification_attempts"] == 1
    assert quiz.stats["verification_total_latency_ms"] == 27.5
    assert quiz.stats["attempt_latencies_ms"][0]["verification_latency_ms"] == 27.5
    assert quiz.stats["done_reason_counts"] == {"stop": 3}
    candidate = quiz.stats["rejected_candidates"][0]
    assert candidate["verifier_answer"] == "blind answer"
    assert candidate["verification_ran"] is True


def test_verification_flag_disabled_skips_verifier(monkeypatch):
    chunk = _chunk("cours.pdf", 1, _passage())
    _mock_quiz(monkeypatch, [chunk], [(_mcq_response(), "stop", 30)], factor=1)
    verifier = Mock(side_effect=AssertionError("verification should be disabled"))
    monkeypatch.setattr("core.quiz._verify_with_llm", verifier)

    quiz = generate_quiz("Python", n=1, types="mcq")

    assert quiz.stats["verification_enabled"] is False
    assert quiz.stats["verification_attempts"] == 0
    assert quiz.stats["attempt_latencies_ms"][0]["verification_verdict"] == "disabled"
    verifier.assert_not_called()


def test_numeric_answer_absent_from_passage_is_rejected_when_verification_off(
    monkeypatch,
):
    chunk = _chunk("cours.pdf", 1, _passage())
    response = _mcq_response(
        answer="1/3",
        choices=["1/3", "1/2", "2/3", "3/4"],
    )
    _mock_quiz(monkeypatch, [chunk], [(response, "stop", 30)], factor=1)

    quiz = generate_quiz("Python", n=1, types="mcq")

    assert quiz.questions == []
    assert quiz.stats["rejections"] == {"numeric_answer_not_in_passage": 1}


def test_numeric_answer_matching_requires_a_whole_verbatim_token():
    assert _unsupported_numeric_terms("0.5", "The value is 0.50.") == ["0.5"]
    assert _unsupported_numeric_terms("1", "There are 11 items.") == ["1"]
    assert _unsupported_numeric_terms("0.5", "The value is 0.5.") == []


def test_verified_numeric_answer_may_be_absent_verbatim_from_passage(monkeypatch):
    chunk = _chunk("cours.pdf", 1, _passage())
    response = _mcq_response(
        answer="1/3",
        choices=["1/3", "1/2", "2/3", "3/4"],
    )
    llm = _mock_quiz(
        monkeypatch,
        [
            chunk,
        ],
        [
            (response, "stop", 30),
            ('{"answer":"one third"}', "stop", 10),
            ('{"match":true}', "stop", 5),
        ],
        factor=1,
    )
    monkeypatch.setattr(settings, "quiz_llm_verification", True)

    quiz = generate_quiz("Python", n=1, types="mcq")

    assert quiz.stats["produced"] == 1
    assert quiz.questions[0].correct_answer == "1/3"
    assert llm.generate_with_metadata.call_count == 3


def test_correct_choice_length_bias_has_a_distinct_rejection(monkeypatch):
    chunk = _chunk("cours.pdf", 1, _passage())
    long_answer = "the unusually long correct answer"
    response = _mcq_response(
        answer=long_answer,
        choices=[long_answer, "A", "B", "C"],
    )
    _mock_quiz(monkeypatch, [chunk], [(response, "stop", 30)], factor=1)

    quiz = generate_quiz("Python", n=1, types="mcq")

    assert quiz.questions == []
    assert quiz.stats["rejections"] == {"correct_choice_length_bias": 1}


def test_invalid_json_twice_is_rejected(monkeypatch):
    chunk = _chunk("cours.pdf", 1, _passage())
    _mock_quiz(
        monkeypatch,
        [chunk],
        [("{broken", "stop", 10), ("{still broken", "stop", 11)],
        factor=1,
    )

    quiz = generate_quiz("Python", n=1, types="mcq")

    assert quiz.questions == []
    assert quiz.stats["retries"] == 1
    assert quiz.stats["rejections"] == {"invalid_json_after_retry": 1}
    candidate = quiz.stats["rejected_candidates"][0]
    assert candidate["question"] is None
    assert candidate["choices"] is None
    assert candidate["correct_answer"] is None
    assert candidate["explanation"] is None
    assert candidate["rejection_reason"] == "invalid_json_after_retry"
    assert candidate["source"] == {"doc": "cours.pdf", "page": 1}


def test_truncated_output_is_rejected_without_json_repair(monkeypatch):
    chunk = _chunk("cours.pdf", 1, _passage())
    llm = _mock_quiz(
        monkeypatch,
        [chunk],
        [("{invalid partial", "length", 800)],
        factor=1,
    )

    quiz = generate_quiz("Python", n=1, types="mcq")

    assert quiz.questions == []
    assert quiz.stats["rejections"] == {"length": 1}
    assert quiz.stats["done_reason_counts"] == {"length": 1}
    assert quiz.stats["retries"] == 0
    llm.generate_with_metadata.assert_called_once()


@pytest.mark.parametrize(
    "response",
    [
        _mcq_response(answer="not a choice"),
        _mcq_response(choices=["one", "two", "three"]),
    ],
)
def test_invalid_mcq_schema_is_rejected(response, monkeypatch):
    chunk = _chunk("cours.pdf", 1, _passage())
    _mock_quiz(
        monkeypatch,
        [chunk],
        [(response, "stop", 30), (response, "stop", 30)],
        factor=1,
    )

    quiz = generate_quiz("Python", n=1, types="mcq")

    assert quiz.questions == []
    assert quiz.stats["rejections"] == {"schema_validation": 1}


def test_answer_not_grounded_in_passage_is_rejected(monkeypatch):
    chunk = _chunk("cours.pdf", 1, _passage())
    _mock_quiz(
        monkeypatch,
        [chunk],
        [
            (
                _mcq_response(
                    answer="quantum photon",
                    choices=[
                        "quantum photon",
                        "des arbres",
                        "des fichiers",
                        "des classes",
                    ],
                ),
                "stop",
                30,
            )
        ],
        factor=1,
    )

    quiz = generate_quiz("Python", n=1, types="mcq")

    assert quiz.questions == []
    assert quiz.stats["rejections"] == {"answer_not_grounded": 1}
    candidate = quiz.stats["rejected_candidates"][0]
    assert candidate["question"] == "Que relie un dictionnaire ?"
    assert candidate["choices"] == [
        "quantum photon",
        "des arbres",
        "des fichiers",
        "des classes",
    ]
    assert candidate["correct_answer"] == "quantum photon"
    assert candidate["explanation"] == (
        "Le passage indique que les cles sont associees aux valeurs."
    )
    assert candidate["rejection_reason"] == "answer_not_grounded"
    assert candidate["source"] == {"doc": "cours.pdf", "page": 1}
    assert candidate["verifier_answer"] is None


def test_lexical_miss_is_accepted_when_verifier_confirms_paraphrase(monkeypatch):
    chunk = _chunk("cours.pdf", 1, _passage())
    _mock_quiz(
        monkeypatch,
        [chunk],
        [(_short_response("a mapping between keys and values"), "stop", 30)],
        factor=1,
    )
    monkeypatch.setattr(settings, "quiz_llm_verification", True)
    verifier = Mock(
        return_value=VerificationResult(
            True, 19.5, ("stop", "stop"), "keys are associated with values"
        )
    )
    monkeypatch.setattr("core.quiz._verify_with_llm", verifier)

    quiz = generate_quiz("Python", n=1, types="short")

    assert quiz.stats["produced"] == 1
    assert quiz.stats["rejections"] == {}
    verifier.assert_called_once()


def test_quiz_never_generates_two_questions_from_same_page(monkeypatch):
    passage = _passage()
    chunks = [
        _chunk("cours.pdf", 1, passage),
        _chunk("cours.pdf", 1, passage + " Another valid chunk."),
        _chunk("cours.pdf", 2, passage),
        _chunk("cours.pdf", 3, passage),
    ]
    _mock_quiz(
        monkeypatch,
        chunks,
        [(_mcq_response(question=f"Question {index} ?"), "stop", 30) for index in range(3)],
        factor=3,
    )

    quiz = generate_quiz("Python", n=3, types="mcq", seed=2)

    assert len(quiz.questions) == 3
    assert len({(q.source.doc, q.source.page) for q in quiz.questions}) == 3


def test_seed_makes_quiz_sources_and_choice_order_deterministic(monkeypatch):
    chunks = [_chunk("cours.pdf", page, _passage()) for page in range(1, 8)]
    llm = Mock()
    llm.generate_with_metadata.return_value = GenerationResult(
        _mcq_response(), "stop", 30
    )
    monkeypatch.setattr(
        "core.quiz.list_course_chunks",
        Mock(return_value=chunks),
    )
    monkeypatch.setattr("core.quiz.LLMClient", lambda: llm)
    monkeypatch.setattr(settings, "quiz_max_attempts_factor", 1)
    monkeypatch.setattr(settings, "quiz_llm_verification", False)

    first = generate_quiz("Python", n=4, types="mcq", seed=19)
    second = generate_quiz("Python", n=4, types="mcq", seed=19)

    assert [
        (q.source.page, q.choices) for q in first.questions
    ] == [
        (q.source.page, q.choices) for q in second.questions
    ]


def test_fewer_questions_than_requested_are_reported_without_padding(monkeypatch):
    chunks = [
        _chunk("cours.pdf", 1, _passage()),
        _chunk("cours.pdf", 2, _passage()),
    ]
    _mock_quiz(
        monkeypatch,
        chunks,
        [
                (_mcq_response(question="Première question ?"), "stop", 30),
            (
                _mcq_response(
                    answer="unknown term",
                    choices=[
                        "unknown term",
                        "des arbres",
                        "des fichiers",
                        "des classes",
                    ],
                ),
                "stop",
                30,
            ),
        ],
        factor=1,
    )

    quiz = generate_quiz("Python", n=3, types="mcq", seed=1)

    assert quiz.stats["requested"] == 3
    assert quiz.stats["produced"] == 1
    assert len(quiz.questions) == 1
    assert quiz.stats["rejections"] == {"answer_not_grounded": 1}


def test_three_questions_retry_after_one_rejected_candidate(monkeypatch):
    """A rejected answer is discarded and generation continues to fill N."""
    chunks = [_chunk("cours.pdf", page, _passage()) for page in range(1, 5)]
    responses = [
        (_mcq_response(answer="unknown term", choices=["unknown term", "des arbres", "des fichiers", "des classes"]), "stop", 30),
        (_mcq_response(question="Question 1 ?"), "stop", 30),
        (_mcq_response(question="Question 2 ?"), "stop", 30),
        (_mcq_response(question="Question 3 ?"), "stop", 30),
    ]
    llm = _mock_quiz(monkeypatch, chunks, responses, factor=1)

    quiz = generate_quiz("Python", n=3, types="mcq", seed=1)

    assert len(quiz.questions) == 3
    assert quiz.stats["produced"] == 3
    assert quiz.stats["rejections"] == {"answer_not_grounded": 1}
    assert llm.generate_with_metadata.call_count == 4


def test_quiz_retries_only_unfilled_slots_in_bounded_small_batches(monkeypatch):
    chunks = [_chunk("cours.pdf", page, _passage()) for page in range(1, 5)]
    responses = [
        _mcq_response(answer="quantum photon", choices=[
            "quantum photon", "des arbres", "des fichiers", "des classes",
        ], question="Question rejetée ?"),
        _mcq_response(question="Que relie un dictionnaire ?"),
        _mcq_response(question="Quelle propriété caractérise les clés ?"),
        _mcq_response(question="Comment accède-t-on aux valeurs ?"),
    ]
    llm = _mock_quiz(
        monkeypatch,
        chunks,
        [(response, "stop", 20) for response in responses],
        factor=1,
    )

    quiz = generate_quiz("Python", n=3, types="mcq", seed=1)

    assert quiz.stats["produced"] == 3
    assert quiz.stats["attempts"] == 4
    assert quiz.stats["generation_batches"] == 2
    assert quiz.stats["max_attempts"] == 6
    assert quiz.stats["rejections"] == {"answer_not_grounded": 1}
    assert llm.generate_with_metadata.call_count == 4


def test_quiz_stops_after_the_configured_candidate_attempt_limit(monkeypatch):
    chunks = [_chunk("cours.pdf", page, _passage()) for page in range(1, 5)]
    rejected = _mcq_response(
        answer="quantum photon",
        choices=["quantum photon", "des arbres", "des fichiers", "des classes"],
        question="Question non ancrée ?",
    )
    llm = _mock_quiz(
        monkeypatch,
        chunks,
        [(rejected, "stop", 20)] * 2,
        factor=1,
    )

    quiz = generate_quiz("Python", n=1, types="mcq", seed=1)

    assert quiz.stats["produced"] == 0
    assert quiz.stats["max_attempts"] == 2
    assert quiz.stats["attempts"] == 2
    assert llm.generate_with_metadata.call_count == 2


def test_none_course_samples_across_course_names(monkeypatch):
    chunks = [
        _chunk("python.pdf", 1, _passage()),
        _chunk("ml.pdf", 1, _passage()),
    ]
    chunks[1] = chunks[1].model_copy(update={"course_name": "Machine Learning"})
    llm = Mock()
    llm.generate_with_metadata.side_effect = [
        GenerationResult(_mcq_response(question="Question Python ?"), "stop", 30),
        GenerationResult(_mcq_response(question="Question ML ?"), "stop", 30),
    ]
    monkeypatch.setattr(
        "core.quiz.list_course_chunks",
        Mock(return_value=chunks),
    )
    monkeypatch.setattr("core.quiz.LLMClient", lambda: llm)
    monkeypatch.setattr(settings, "quiz_max_attempts_factor", 1)
    monkeypatch.setattr(settings, "quiz_llm_verification", False)

    quiz = generate_quiz(None, n=2, types="mcq", seed=5)

    assert quiz.course is None
    assert {question.source.doc for question in quiz.questions} == {
        "python.pdf",
        "ml.pdf",
    }


def test_grade_mcq_uses_exact_answer_comparison():
    question = QuizQuestion.model_validate(_question())

    assert grade_mcq(question, "alpha") is True
    assert grade_mcq(question, "Alpha") is False


@pytest.mark.slow
@pytest.mark.skipif(
    os.getenv("RUN_QUIZ_OLLAMA_INTEGRATION") != "1",
    reason="set RUN_QUIZ_OLLAMA_INTEGRATION=1 to run against local Ollama",
)
def test_live_quiz_generation_against_courses_500_75():
    assert settings.collection_name == "courses_500_75"

    quiz = generate_quiz(
        "Python",
        doc="cours_python.pdf",
        n=1,
        types="mcq",
        seed=7,
    )

    assert len(quiz.questions) == 1
    assert quiz.questions[0].source.doc == "cours_python.pdf"
