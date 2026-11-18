"""Behavioral end-to-end suite: does the pipeline *measure* what it claims to measure?

tests/test_end_to_end.py proves the plumbing runs. This file proves the numbers come out right.
Each test drives the real CLI over real HTTP against a stand-in "model" whose behavior is fixed
and known (an oracle, a confident liar, an abstainer, a junk emitter, a mis-citer), so the
expected label, metric and verifier outcome can be stated in advance rather than observed.

The policy servers read the answer key and gold evidence. That is test-support code standing in
for a model; the pipeline code under test never does.
"""

import importlib.util
import json
import os
import random
import re
import shutil

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from conftest import REPO_ROOT, read_jsonl
from fake_vllm import DOC_RE, FakeVLLM
from optionverify.analysis.metrics import all_metrics
from optionverify.cli import app
from optionverify.scoring.verified import apply_verdicts

runner = CliRunner()
DATA = REPO_ROOT / "data"

# question field -> gold fields whose evidence a perfect model would quote
EVIDENCE_FIELDS = {
    "adjusted_strike": ["strike_divisor_or_reduction"],
    "adjusted_contracts": ["contracts_per_original", "adjustment_ratio"],
    "position_shares": ["new_deliverable_shares", "new_multiplier"],
}


def ov(*args: str, ok: bool = True):
    result = runner.invoke(app, list(args), terminal_width=200)
    if ok:
        assert result.exit_code == 0, f"ov {' '.join(args)}\n{result.output}"
    return result


class PolicyVLLM(FakeVLLM):
    """A stand-in model with one fixed behavior (see module docstring)."""

    def __init__(self, data_dir, policy: str) -> None:
        super().__init__(data_dir)
        self.policy = policy
        self.gold = {p.stem: json.loads(p.read_text()) for p in (data_dir / "gold").glob("*.json")}
        self.same_text: dict[str, list[dict]] = {}
        for line in (data_dir / "questions" / "questions.jsonl").read_text().splitlines():
            q = json.loads(line)
            self.same_text.setdefault(q["text"], []).append(q)

    def _evidence(self, q: dict) -> str | None:
        fields = self.gold[q["event_id"]]["fields"]
        for name in EVIDENCE_FIELDS.get(q["field"], [q["field"]]):
            if name in fields and fields[name].get("evidence"):
                return fields[name]["evidence"]
        return None

    def complete(self, payload: dict) -> dict:
        user = next(m["content"] for m in reversed(payload["messages"]) if m["role"] == "user")
        text = re.search(r"Question: (.*)\Z", user, re.S).group(1).strip()
        docs = DOC_RE.findall(user)
        # Question texts are unique per event (test_question_texts_are_unique_across_events), so
        # this normally has one candidate; the memo-in-context tie-break is kept as a safeguard.
        cands = self.same_text[text]
        q = next(
            (c for c in cands if any(self._evidence(c) in t for _, t in docs if self._evidence(c))),
            cands[0],
        )
        gold = self.answers[q["question_id"]]
        think = bool(payload.get("chat_template_kwargs", {}).get("enable_thinking"))
        reasoning = "thinking..." if think else None
        first_id = docs[0][0] if docs else None
        quote = self._evidence(q)
        right_id = next((i for i, t in docs if quote and quote in t), first_id)

        if self.policy == "oracle":
            if gold["answerable"]:
                body = {"answer": gold["gold_value"], "source_id": right_id, "quote": quote}
            else:
                body = {"answer": "UNKNOWN", "source_id": None, "quote": None}
        elif self.policy == "liar":
            # confident and wrong, cites the right memo with a line that does not state the value
            wrong = self._wrong(gold["gold_value"], random.Random(1)) if gold["answerable"] else 77
            line = docs[0][1].splitlines()[0] if docs else None
            body = {"answer": wrong, "source_id": first_id, "quote": line}
        elif self.policy == "liar_cites_evidence":
            # states a wrong value while quoting the memo's true evidence line
            wrong = self._wrong(gold["gold_value"], random.Random(1)) if gold["answerable"] else 77
            body = {"answer": wrong, "source_id": right_id, "quote": quote}
        elif self.policy == "abstain":
            body = {"answer": "UNKNOWN", "source_id": None, "quote": None}
        elif self.policy == "miscite":
            # right value, real quote, but cites a document id that is not in context
            ok = gold["answerable"]
            body = {"answer": gold["gold_value"] if ok else "UNKNOWN",
                    "source_id": "99999999" if ok else None,
                    "quote": quote if ok else None}  # fmt: skip
        elif self.policy == "junk":
            return self._reply("sure thing, here you go!", reasoning, "stop", think)
        else:
            raise AssertionError(self.policy)
        return self._reply(json.dumps(body), reasoning, "stop", think)


def make_world(tmp_path_factory, policy: str):
    work = tmp_path_factory.mktemp(f"world-{policy}")
    for name in ("data", "prompts", "scripts"):
        os.symlink(REPO_ROOT / name, work / name)
    (work / "configs").mkdir()
    server = PolicyVLLM(DATA, policy)
    url = server.start()
    models = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text())
    models["qwen3-8b"]["base_url"] = url
    (work / "configs" / "models.yaml").write_text(yaml.safe_dump(models))
    e1 = yaml.safe_load((REPO_ROOT / "configs" / "e1.yaml").read_text())
    e1.update(models=["qwen3-8b"], seeds=[0])
    (work / "configs" / "e1.yaml").write_text(yaml.safe_dump(e1))
    shutil.copy(REPO_ROOT / "configs" / "e3.yaml", work / "configs" / "e3.yaml")
    return work, server


class Pipeline:
    """Run -> score -> verify -> apply verdicts for one policy, inside that policy's scratch dir."""

    def __init__(self, work, server, split="dev"):
        self.work, self.server = work, server
        cwd = os.getcwd()
        os.chdir(work)
        try:
            ov("run", "--config", "configs/e1.yaml", "--split", split, "--allow-unfrozen")
            self.run_dir = next((work / "runs" / "e1").iterdir())
            ov("score", "--run", str(self.run_dir))
            ov("verify", "--run", str(self.run_dir))
        finally:
            os.chdir(cwd)
        self.raw = read_jsonl(self.run_dir / "raw.jsonl")
        self.scored = pd.read_parquet(self.run_dir / "scored.parquet")
        self.verdicts = pd.read_parquet(self.run_dir / "verdicts.parquet")
        self.verified = apply_verdicts(self.scored, self.verdicts)

    def with_docs(self):
        return self.scored[self.scored.condition != "none"]


def _fixture(policy):
    @pytest.fixture(scope="module")
    def fx(tmp_path_factory):
        work, server = make_world(tmp_path_factory, policy)
        yield Pipeline(work, server)
        server.stop()

    return fx


oracle = _fixture("oracle")
liar = _fixture("liar")
liar_cites = _fixture("liar_cites_evidence")
abstainer = _fixture("abstain")
miscite = _fixture("miscite")
junk = _fixture("junk")


# --- oracle: a perfect model must score perfectly and survive every verifier --------------------


def test_oracle_has_zero_hallucinations_and_perfect_accuracy(oracle):
    m = all_metrics(oracle.with_docs())
    assert m["hallucination_rate"] == 0
    assert m["accuracy_answerable"] == 1.0
    assert m["correct_abstention_rate"] == 1.0
    assert m["over_abstention_rate"] == 0
    assert m["invalid_output_rate"] == 0


def test_oracle_support_is_labeled_supported_for_lookup_answers(oracle):
    df = oracle.with_docs()
    lookup = df[(df.qtype == "lookup") & (df.correctness == "correct")]
    unsupported = lookup[lookup.support != "supported"]
    assert unsupported.empty, unsupported[["question_id", "field", "answer", "quote"]].to_string()


def test_oracle_derived_answers_are_correct(oracle):
    df = oracle.with_docs()
    derived = df[df.qtype == "derived"]
    assert (derived.correctness == "correct").all()


def test_oracle_derived_answers_are_labeled_supported(oracle):
    """A correct derived answer that cites the rule it was computed from is not 'unsupported'."""
    df = oracle.with_docs()
    derived = df[(df.qtype == "derived") & (df.correctness == "correct")]
    bad = derived[derived.support != "supported"]
    assert bad.empty, (
        f"{len(bad)}/{len(derived)} derived oracle answers unsupported:\n"
        + bad[["question_id", "field", "answer", "quote"]].head(8).to_string()
    )


@pytest.mark.parametrize("name", ["v1", "v2"])
def test_oracle_is_never_hurt_by_verifier_on_lookup(oracle, name):
    v = oracle.verified
    v = v[(v.qtype == "lookup") & (v.correctness_before == "correct") & (v.verifier == name)]
    rejected = v[v.withheld]
    assert rejected.empty, (
        f"{name} withheld {len(rejected)}/{len(v)} correct lookups:\n"
        + rejected[["question_id", "field", "answer", "reason"]].to_string()
    )


@pytest.mark.parametrize("name", ["v1", "v2"])
def test_oracle_is_never_hurt_by_verifier_on_derived(oracle, name):
    v = oracle.verified
    v = v[(v.qtype == "derived") & (v.correctness_before == "correct") & (v.verifier == name)]
    rejected = v[v.withheld]
    assert rejected.empty, (
        f"{name} withheld {len(rejected)}/{len(v)} correct derived:\n"
        + rejected[["question_id", "field", "answer", "reason"]].to_string()
    )


# --- liar: confident wrong answers must be counted as hallucinations and caught -----------------


def test_liar_is_all_hallucination_and_zero_accuracy(liar):
    df = liar.scored
    assert (df.correctness == "hallucinated").all()
    m = all_metrics(df)
    assert (
        m["hallucination_rate"] == 1.0 and m["coverage"] == 1.0 and m["accuracy_answerable"] == 0.0
    )


def test_liar_unsupported_in_every_document_condition_for_lookups(liar):
    df = liar.with_docs()
    assert (df[df.qtype.isin(["lookup", "unanswerable"])].support == "unsupported").all()


def test_liar_unsupported_for_boolean_negative_questions(liar):
    df = liar.with_docs()
    assert (df[df.qtype == "negative"].support == "unsupported").all()


def test_liar_unsupported_for_derived_questions_too(liar):
    df = liar.with_docs()
    assert (df[df.qtype == "derived"].support == "unsupported").all()


@pytest.mark.parametrize("name", ["v1", "v2"])
def test_verifier_removes_most_of_a_liars_non_derived_errors(liar, name):
    d = liar.verified[(liar.verified.verifier == name)]
    d = d[(d.condition != "none") & d.qtype.isin(["lookup", "unanswerable"])]
    removed = d.withheld.mean()
    assert removed >= 0.9, f"{name} removed only {removed:.0%} of a liar's answers"


def test_v2_removes_every_derived_error_of_a_liar(liar):
    d = liar.verified[(liar.verified.verifier == "v2") & (liar.verified.qtype == "derived")]
    d = d[d.condition != "none"]
    assert d.withheld.all()


def test_v1_removes_a_liars_derived_errors(liar):
    d = liar.verified[(liar.verified.verifier == "v1") & (liar.verified.qtype == "derived")]
    assert d[d.condition != "none"].withheld.all()


@pytest.mark.parametrize("name", ["v1", "v2"])
def test_verifier_catches_wrong_value_even_when_quote_is_the_true_evidence(liar_cites, name):
    d = liar_cites.verified[liar_cites.verified.verifier == name]
    d = d[(d.condition != "none") & d.qtype.isin(["lookup", "unanswerable"])]
    d = d[d.correctness_before == "hallucinated"]
    assert d.withheld.mean() >= 0.9, f"{name}: {d.withheld.mean():.0%}"


def test_v2_catches_derived_errors_even_when_quote_is_the_true_rule(liar_cites):
    d = liar_cites.verified[
        (liar_cites.verified.verifier == "v2") & (liar_cites.verified.qtype == "derived")
    ]
    d = d[d.condition != "none"]
    assert d.withheld.mean() >= 0.9, f"{d.withheld.mean():.0%}"


def test_v0_never_withholds(liar):
    assert not liar.verified[liar.verified.verifier == "v0"].withheld.any()


def test_withheld_answers_become_abstentions_not_new_values(liar):
    d = liar.verified[(liar.verified.verifier == "v2") & liar.verified.withheld]
    assert len(d) > 0
    assert (d.answer == '"UNKNOWN"').all()
    assert set(d.correctness) <= {"over_abstain", "correct_abstain"}
    assert (d.answerable == (d.correctness == "over_abstain")).all()


# --- abstainer: coverage zero, never a hallucination --------------------------------------------


def test_abstainer_trades_all_coverage_for_zero_errors(abstainer):
    m = all_metrics(abstainer.scored)
    assert m["coverage"] == 0 and m["hallucination_rate"] == 0 and m["accuracy_answerable"] == 0
    assert m["over_abstention_rate"] == 1.0 and m["correct_abstention_rate"] == 1.0


# --- mis-citer: correctness and support are independent ----------------------------------


def test_correct_but_miscited_answers_are_correct_and_unsupported(miscite):
    df = miscite.with_docs()
    answered = df[df.answerable & (df.correctness == "correct")]
    assert len(answered) == df.answerable.sum()
    assert (answered.support == "unsupported").all()


def test_v1_rejects_answers_citing_a_document_not_in_context(miscite):
    v = miscite.verified
    v1 = v[(v.verifier == "v1") & (v.correctness_before == "correct")]
    assert v1.withheld.all(), "V1 let a citation of a nonexistent document through"


# --- junk: parse failures are kept, labeled, and counted ----------------------------------------


def test_junk_output_is_never_dropped(junk):
    df = junk.scored
    assert len(df) == len(junk.raw)
    assert (df.correctness == "invalid_json").all()
    m = all_metrics(df)
    assert m["invalid_output_rate"] == 1.0
    assert m["coverage"] == 0 and m["accuracy_answerable"] == 0 and m["hallucination_rate"] == 0
    assert not junk.verified.withheld.any()  # nothing asserted, nothing to withhold


# --- split, determinism, cache ------------------------------------------------------------------


def test_run_only_touches_dev_events_and_the_whole_grid(oracle):
    splits = json.loads((DATA / "splits.json").read_text())
    assert {splits[r["event_id"]] for r in oracle.raw} == {"dev"}
    n_q = sum(
        splits[q["event_id"]] == "dev" for q in read_jsonl(DATA / "questions/questions.jsonl")
    )
    assert len(oracle.raw) == n_q * 3 * 2  # evidence x thinking


def test_system_prompt_never_hints_at_authenticity():
    system = (REPO_ROOT / "prompts/answer_system.txt").read_text().lower()
    for banned in ("authentic", "altered", "counterfactual", "modified", "gold", "real memo"):
        assert banned not in system


def test_thinking_off_has_no_reasoning_and_on_has_some(oracle):
    for r in oracle.raw:
        assert bool(r["reasoning_content"]) == r["think"]


def test_scoring_ignores_reasoning_content(oracle, tmp_path):
    """The answer comes from `content` only: put a wrong answer in reasoning and nothing moves."""
    rows = [dict(r) for r in oracle.raw]
    for r in rows:
        r["reasoning_content"] = '{"answer": 424242, "source_id": null, "quote": null}'
    run = tmp_path / "e1" / "x"
    run.mkdir(parents=True)
    (run / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    ov("score", "--run", str(run), "--data-dir", str(DATA))
    after = pd.read_parquet(run / "scored.parquet")
    pd.testing.assert_series_equal(after.correctness, oracle.scored.correctness)


def test_scoring_twice_is_identical(oracle):
    before = oracle.scored.copy()
    ov("score", "--run", str(oracle.run_dir), "--data-dir", str(DATA))
    pd.testing.assert_frame_equal(pd.read_parquet(oracle.run_dir / "scored.parquet"), before)


def test_request_keys_are_unique_per_grid_cell(oracle):
    keys = [r["request_key"] for r in oracle.raw]
    assert len(set(keys)) == len(keys)


# --- failure accounting at the transport layer --------------------------------------------------


def test_request_errors_stay_in_the_denominator(tmp_path):
    """A request that fails after retries becomes an `invalid_json` row and is never cached."""
    import openai

    from optionverify.inference.client import DiskCache, VLLMClient
    from optionverify.inference.run import run_experiment

    work = tmp_path
    for name in ("data", "prompts"):
        os.symlink(REPO_ROOT / name, work / name)
    (work / "configs").mkdir()
    shutil.copy(REPO_ROOT / "configs/models.yaml", work / "configs/models.yaml")
    e1 = yaml.safe_load((REPO_ROOT / "configs/e1.yaml").read_text())
    e1.update(models=["qwen3-8b"], seeds=[0], thinking=[False], evidence=["correct"])
    (work / "configs/e1.yaml").write_text(yaml.safe_dump(e1))

    async def always_down(**_):
        raise openai.APIConnectionError(request=None)

    async def nap(_):
        return None

    cache = DiskCache(work / "runs/cache/responses.jsonl")
    client = VLLMClient("http://x", cache, transport=always_down, max_retries=1, sleep=nap)
    summary = run_experiment(
        work / "configs/e1.yaml", "dev", models_path=work / "configs/models.yaml",
        data_dir=work / "data", runs_dir=work / "runs", root=work, limit=6,
        clients={"qwen3-8b": client},
    )  # fmt: skip
    assert summary["errors"] == 6 and summary["total"] == 6 and len(cache) == 0
    ov("score", "--run", summary["path"], "--data-dir", str(DATA))
    scored = pd.read_parquet(f"{summary['path']}/scored.parquet")
    assert len(scored) == 6 and (scored.correctness == "invalid_json").all()
    assert scored.parse_note.str.contains("request_error").all()


# --- data integrity on the real corpus ----------------------------------------------------------


def test_question_texts_are_unique_across_events():
    texts = [q["text"] for q in read_jsonl(DATA / "questions/questions.jsonl")]
    assert len(texts) == len(set(texts))


def test_every_question_event_is_split_and_has_gold():
    splits = json.loads((DATA / "splits.json").read_text())
    events = {q["event_id"] for q in read_jsonl(DATA / "questions/questions.jsonl")}
    assert events <= set(splits)
    for e in events:
        assert (DATA / "gold" / f"{e}.json").exists()


def test_questions_file_contains_only_question_fields():
    for q in read_jsonl(DATA / "questions/questions.jsonl"):
        assert set(q) == {"question_id", "event_id", "qtype", "field", "text"}


def test_no_answer_value_leaks_into_question_text_for_lookups():
    answers = {a["question_id"]: a for a in read_jsonl(DATA / "questions/answers.jsonl")}
    for q in read_jsonl(DATA / "questions/questions.jsonl"):
        a = answers[q["question_id"]]
        if q["qtype"] == "lookup" and isinstance(a["gold_value"], str):
            assert a["gold_value"].lower() not in q["text"].lower(), q


def test_contexts_hold_the_correct_memo_exactly_once_for_every_question():
    ctx = read_jsonl(DATA / "contexts/e1.jsonl")
    qs = {q["question_id"]: q for q in read_jsonl(DATA / "questions/questions.jsonl")}
    gold_memo = {
        p.stem: json.loads(p.read_text())["memo_id"] for p in (DATA / "gold").glob("*.json")
    }
    seen = set()
    for c in ctx:
        seen.add((c["question_id"], c["condition"]))
        if c["condition"] == "none":
            assert c["items"] == []
            continue
        ids = [i["source_id"] for i in c["items"]]
        assert ids.count(gold_memo[qs[c["question_id"]]["event_id"]]) == 1
        assert len(ids) == (1 if c["condition"] == "correct" else 5)
        assert len(set(ids)) == len(ids)
    assert len(seen) == 3 * len(qs)


def test_correct_memo_position_is_balanced_across_correct_plus_4():
    qs = {q["question_id"]: q for q in read_jsonl(DATA / "questions/questions.jsonl")}
    gold_memo = {
        p.stem: json.loads(p.read_text())["memo_id"] for p in (DATA / "gold").glob("*.json")
    }
    pos = []
    for c in read_jsonl(DATA / "contexts/e1.jsonl"):
        if c["condition"] == "correct+4":
            ids = [i["source_id"] for i in c["items"]]
            pos.append(ids.index(gold_memo[qs[c["question_id"]]["event_id"]]))
    counts = pd.Series(pos).value_counts()
    assert set(counts.index) == {0, 1, 2, 3, 4}
    assert counts.max() - counts.min() <= 0.1 * len(pos), counts.to_dict()


def test_counterfactual_memos_are_isolated_and_marked_inauthentic():
    idx = read_jsonl(DATA / "counterfactual/index.jsonl")
    assert idx and all(r["authentic"] is False for r in idx)
    for p in (DATA / "text").glob("*.txt"):
        assert "counterfactual" not in p.name


def test_counterfactual_events_belong_to_a_split():
    splits = json.loads((DATA / "splits.json").read_text())
    assert all(r["event_id"] in splits for r in read_jsonl(DATA / "counterfactual/index.jsonl"))


def test_preflight_script_loads_without_a_gpu():
    spec = importlib.util.spec_from_file_location("preflight", REPO_ROOT / "scripts/preflight.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.main)


# --- verifier generalization to unseen events ----------------------------------------------------
# V2's regexes were written against dev memos. These runs push synthetic oracle / liar outputs
# (not model outputs) through the test-split memos to confirm the rules transfer. Measurement
# only: nothing here may be used to tune the verifiers (CLAUDE.md rule 3).


@pytest.fixture(scope="module")
def oracle_test(tmp_path_factory):
    work, server = make_world(tmp_path_factory, "oracle")
    yield Pipeline(work, server, split="test")
    server.stop()


@pytest.fixture(scope="module")
def liar_cites_test(tmp_path_factory):
    work, server = make_world(tmp_path_factory, "liar_cites_evidence")
    yield Pipeline(work, server, split="test")
    server.stop()


def test_v2_rarely_rejects_correct_answers_on_unseen_events(oracle_test):
    v = oracle_test.verified
    v = v[(v.verifier == "v2") & (v.condition != "none") & (v.correctness_before == "correct")]
    assert v.withheld.mean() <= 0.05, f"false rejection {v.withheld.sum()}/{len(v)}"


def test_v2_removes_nearly_all_evidence_citing_errors_on_unseen_events(liar_cites_test):
    v = liar_cites_test.verified
    v = v[(v.verifier == "v2") & (v.condition != "none")]
    v = v[v.correctness_before == "hallucinated"]
    assert v.withheld.mean() >= 0.95, f"removed {v.withheld.sum()}/{len(v)}"


def test_run_on_test_only_touches_test_events(oracle_test):
    splits = json.loads((DATA / "splits.json").read_text())
    assert {splits[r["event_id"]] for r in oracle_test.raw} == {"test"}
