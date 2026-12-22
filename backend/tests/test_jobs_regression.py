from api import main
from core.grading import _parse_grading


class _InlineExecutor:
    def submit(self, function, job_id, worker):
        function(job_id, worker)


def test_failed_job_releases_user_lock(monkeypatch):
    monkeypatch.setattr(main, "_JOB_EXECUTOR", _InlineExecutor())
    user_id = "regression-user"

    def fails(_job_id):
        raise RuntimeError("boom")

    first = main._submit_job(fails, {}, user_id=user_id)
    assert main._JOBS[first]["state"] == "error"
    second = main._submit_job(lambda _job_id: {"ok": True}, {}, user_id=user_id)
    assert main._JOBS[second]["state"] == "done"


def test_grading_parser_accepts_json_fence_and_preamble():
    content = '''Voici le résultat :\n```json\n{"key_points":[{"point":"p","status":"missing","student_span":"","quote":""}],"quote":"","model_score_0_10":0,"feedback":"À compléter"}\n```'''
    assert _parse_grading(content)["feedback"] == "À compléter"
