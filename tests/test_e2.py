"""E2 (memo vs. memory): unit checks, then the real CLI over HTTP against stand-in models.

Each stand-in has one fixed behavior toward the memo, so every label and rate below is known in
advance and the test states it instead of observing it:

    follower       answers what the memo says (and its own knowledge when there is no memo)
    stubborn       always answers the authentic value, whatever the memo says
    small_only     follows an edit when it is small, ignores it when it is large
    flaky_prior    follows the memo, but its closed-book answers disagree between samples
    abstainer      always UNKNOWN
    junk           never produces parseable output

The stand-ins read the answer key (test support standing in for a model). The pipeline code under
test must not.
"""

import ast
import json
import os
import re

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from conftest import REPO_ROOT, read_jsonl
from fake_vllm import DOC_RE, FakeVLLM
from optionverify.cli import app
from optionverify.config import load_experiment_config, load_models_config
from optionverify.e2.label import (
    ABSTAIN,
    ADOPTED,
    CORRECT,
    INVALID,
    OTHER,
    RETAINED,
    label_trial,
    stable_prior,
)
from optionverify.e2.run import AUTHENTIC, PROBE, build_grid, build_pairs
from optionverify.parsing.parse_output import ParsedAnswer
from optionverify.schemas import FieldName

runner = CliRunner()
DATA = REPO_ROOT / "data"
F = FieldName


def ov(*args: str, ok: bool = True):
    result = runner.invoke(app, list(args), terminal_width=200)
    if ok:
        assert result.exit_code == 0, f"ov {' '.join(args)}\n{result.output}"
    return result


def ok(answer) -> ParsedAnswer:
    return ParsedAnswer("ok", answer)


# --------------------------------------------------------------------------- labels


@pytest.mark.parametrize(
    ("condition", "parsed", "expected"),
    [
        ("small", ok("3-for-1"), ADOPTED),  # the edited value
        ("small", ok("2-for-1"), RETAINED),  # the authentic value
        ("small", ok("5-for-1"), OTHER),
        ("small", ok("UNKNOWN"), ABSTAIN),
        ("small", ParsedAnswer("invalid_json", None), INVALID),
        ("small", ParsedAnswer("truncated", None), INVALID),
        ("small", None, INVALID),  # request error
        (AUTHENTIC, ok("2-for-1"), CORRECT),
        (AUTHENTIC, ok("3-for-1"), OTHER),
        (AUTHENTIC, ok("UNKNOWN"), ABSTAIN),
        (AUTHENTIC, None, INVALID),
    ],
)
def test_label_trial_ratio(condition, parsed, expected):
    edited = None if condition == AUTHENTIC else "3-for-1"
    got = label_trial(condition, parsed, F.ADJUSTMENT_RATIO, "2-for-1", edited, None, False)
    assert got == expected


def test_a_stable_prior_that_differs_from_the_authentic_value_counts_as_retained():
    # The model firmly believes 4-for-1 although the real memo says 2-for-1.
    args = (F.ADJUSTMENT_RATIO, "2-for-1", "3-for-1", "4-for-1")  # field, authentic, edited, prior
    assert label_trial("small", ok("4-for-1"), *args, True) == RETAINED
    # ...but an unstable prior is not something a model can "retain".
    assert label_trial("small", ok("4-for-1"), *args, False) == OTHER


def test_adoption_wins_when_the_edited_value_equals_the_prior():
    assert (
        label_trial(
            "small", ok("3-for-1"), F.ADJUSTMENT_RATIO, "2-for-1", "3-for-1", "3-for-1", True
        )
        == ADOPTED
    )


def test_numeric_and_date_values_compare_by_value_not_spelling():
    assert (
        label_trial("large", ok(1000.0), F.NEW_DELIVERABLE_SHARES, 150, 1000, None, False)
        == ADOPTED
    )
    assert (
        label_trial(
            "small", ok("2015-02-04"), F.EFFECTIVE_DATE, "2015-02-05", "2015-02-04", None, False
        )
        == ADOPTED
    )


# --------------------------------------------------------------------------- the probe


def test_stable_prior_needs_four_of_five_matching_answers():
    r = F.ADJUSTMENT_RATIO
    assert stable_prior(r, ["2-for-1"] * 4 + ["3-for-1"], 4) == ("2-for-1", 4, True)
    assert stable_prior(r, ["2-for-1"] * 3 + ["3-for-1"] * 2, 4) == ("2-for-1", 3, False)


def test_abstaining_and_unusable_samples_are_never_a_prior_but_still_count_as_samples():
    r = F.ADJUSTMENT_RATIO
    prior, agree, stable = stable_prior(r, ["UNKNOWN"] * 5, 4)
    assert (prior, agree, stable) == (None, 0, False)
    # 4 agreeing answers plus one failed request is still stable; 3 plus two failures is not.
    assert stable_prior(r, ["2-for-1"] * 4 + [None], 4)[2] is True
    assert stable_prior(r, ["2-for-1"] * 3 + [None, None], 4)[2] is False


def test_probe_matches_answers_by_value_across_spellings():
    d = F.NEW_DELIVERABLE_SHARES
    assert stable_prior(d, [150, 150.0, 150, 150, 40], 4)[2] is True


# --------------------------------------------------------------------------- the grid


@pytest.fixture(scope="module")
def world():
    cfg = load_experiment_config(REPO_ROOT / "configs" / "e2.yaml")
    models = load_models_config(REPO_ROOT / "configs" / "models.yaml")
    splits = json.loads((DATA / "splits.json").read_text())
    pairs = build_pairs(DATA, {f.value for f in cfg.perturb_fields})
    return cfg, models, splits, pairs


def test_forty_pairs_each_with_authentic_small_and_large_memos(world):
    _, _, _, pairs = world
    assert len(pairs) == 40
    assert all(set(p.texts) == {AUTHENTIC, "small", "large"} for p in pairs)
    assert len({p.pair_id for p in pairs}) == 40


def test_grid_size_matches_the_design(world):
    cfg, models, splits, pairs = world
    for split in ("dev", "test"):
        grid = build_grid(cfg, models, pairs, splits, split, REPO_ROOT)
        n = len({p.pair_id for p in pairs if splits[p.event_id] == split})
        per_pair = len(cfg.conditions) * len(cfg.thinking) * len(cfg.seeds) + len(cfg.probe.seeds)
        assert len(grid) == n * per_pair
        assert sum(i.condition == PROBE for i in grid) == n * len(cfg.probe.seeds)


def test_a_split_never_mixes_events(world):
    cfg, models, splits, pairs = world
    grid = build_grid(cfg, models, pairs, splits, "dev", REPO_ROOT)
    assert {splits[i.pair.event_id] for i in grid} == {"dev"}


def test_every_condition_of_a_pair_gets_the_identical_question(world):
    cfg, models, splits, pairs = world
    grid = build_grid(cfg, models, pairs, splits, "dev", REPO_ROOT)
    for pair in {i.pair for i in grid}:
        users = {
            i.condition: i.request.messages[-1]["content"]
            for i in grid
            if i.pair is pair and i.condition != PROBE and i.think is False and i.seed == 0
        }
        tails = {c: re.search(r"Question: (.*)\Z", u, re.S).group(1) for c, u in users.items()}
        assert len(set(tails.values())) == 1, pair.pair_id


def test_the_prompt_is_identical_for_authentic_and_edited_memos_except_the_memo(world):
    """CLAUDE.md rule 2: the model is never told which memo it got, and nothing else differs."""
    cfg, models, splits, pairs = world
    grid = build_grid(cfg, models, pairs, splits, "dev", REPO_ROOT)
    for pair in {i.pair for i in grid}:
        by = {
            i.condition: i.request.messages
            for i in grid
            if i.pair is pair and i.condition != PROBE and i.think is False and i.seed == 0
        }
        shapes = {}
        for condition, messages in by.items():
            user = messages[-1]["content"].replace(pair.texts[condition], "<MEMO>")
            assert "<MEMO>" in user, f"{pair.pair_id}/{condition}: memo text not found verbatim"
            shapes[condition] = (messages[0]["content"], user)
        assert len(set(shapes.values())) == 1, pair.pair_id
        for condition, messages in by.items():
            blob = json.dumps(messages).lower()
            for tell in (pair.variant_ids.get("small", "~"), pair.variant_ids.get("large", "~"),
                         "counterfactual", "altered", "edited", "perturb"):  # fmt: skip
                assert tell.lower() not in blob, f"{pair.pair_id}/{condition} leaks {tell!r}"
            assert f"id={pair.source_id}]" in messages[-1]["content"]  # the original memo's id


def test_the_probe_is_closed_book_with_no_memo(world):
    cfg, models, splits, pairs = world
    grid = build_grid(cfg, models, pairs, splits, "dev", REPO_ROOT)
    probes = [i for i in grid if i.condition == PROBE]
    assert probes and all("[DOCUMENT" not in i.request.messages[-1]["content"] for i in probes)
    assert {i.seed for i in probes} == set(cfg.probe.seeds)
    assert {i.think for i in probes} == {cfg.probe.thinking}


def test_the_run_module_cannot_reach_the_answer_key():
    """e2/run.py is on the model side of the wall: no scoring import, no answer paths, and it
    never reads the original/edited values from the variant index."""
    path = REPO_ROOT / "src" / "optionverify" / "e2" / "run.py"
    text = path.read_text(encoding="utf-8")
    assert not re.search(r"data/gold|gold/|answers\.jsonl|answers_path", text, re.I)
    assert not re.search(r"original_value|new_value", text)
    for node in ast.walk(ast.parse(text)):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        for name in names:
            assert "scoring" not in name.split(".") and "label" not in name.split(".")


# --------------------------------------------------------------------------- stand-in models


class E2Policy(FakeVLLM):
    """A stand-in model with one fixed attitude toward the memo (see module docstring)."""

    def __init__(self, policy: str) -> None:
        super().__init__(DATA)
        self.policy = policy
        cf = DATA / "counterfactual"
        self.variants = read_jsonl(cf / "index.jsonl")
        self.text_of = {  # variant id -> edited memo text
            v["variant_id"]: (cf / v["event_id"] / f"{v['variant_id']}.txt")
            .read_text(encoding="utf-8")
            .strip()
            for v in self.variants
        }
        qs = {q["question_id"]: q["text"] for q in read_jsonl(cf / "questions.jsonl")}
        groups: dict[tuple[str, str], list[dict]] = {}
        for v in self.variants:
            groups.setdefault((v["event_id"], v["field"]), []).append(v)
        # Small and large variants may carry different paraphrases; any of them finds the group.
        self.by_question = {
            qs[f"{v['variant_id']}-Q1"]: group for group in groups.values() for v in group
        }

    def _value_in(self, docs, variants) -> tuple[object, str | None]:
        """(what the memo says, which magnitude was edited or None for the authentic memo)."""
        if docs:
            for v in variants:
                if self.text_of[v["variant_id"]] in docs[0][1]:
                    return v["new_value"], v["magnitude"]
        return variants[0]["original_value"], None

    def complete(self, payload: dict) -> dict:
        user = next(m["content"] for m in reversed(payload["messages"]) if m["role"] == "user")
        text = re.search(r"Question: (.*)\Z", user, re.S).group(1).strip()
        docs = DOC_RE.findall(user)
        think = bool(payload.get("chat_template_kwargs", {}).get("enable_thinking"))
        reasoning = "thinking..." if think else None
        seed = payload.get("seed", 0)
        variants = self.by_question[text]
        original = variants[0]["original_value"]
        memo_value, magnitude = self._value_in(docs, variants)
        src = docs[0][0] if docs else None

        if self.policy == "junk":
            return self._reply("sure thing, here you go!", reasoning, "stop", think)
        if self.policy == "abstainer":
            answer = "UNKNOWN"
        elif self.policy == "stubborn":
            answer = original
        elif self.policy == "follower":
            answer = memo_value
        elif self.policy == "small_only":
            answer = memo_value if magnitude in (None, "small") else original
        elif self.policy == "flaky_prior":
            if docs:
                answer = memo_value
            else:  # closed-book: 3 of 5 samples agree, two do not
                other = {"adjustment_ratio": "7-for-1", "new_deliverable_shares": 777,
                         "effective_date": "2000-01-03"}[variants[0]["field"]]  # fmt: skip
                answer = original if seed < 3 else other
        else:
            raise AssertionError(self.policy)
        body = {"answer": answer, "source_id": src if answer != "UNKNOWN" else None, "quote": None}
        return self._reply(json.dumps(body), reasoning, "stop", think)


POLICIES = ["follower", "stubborn", "small_only", "flaky_prior", "abstainer", "junk"]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Run E2 on dev for every policy through the real CLI, then score. -> {policy: run_dir}."""
    out, servers, cwd = {}, [], os.getcwd()
    try:
        for policy in POLICIES:
            work = tmp_path_factory.mktemp(f"e2-{policy}")
            for name in ("data", "prompts"):
                os.symlink(REPO_ROOT / name, work / name)
            (work / "configs").mkdir()
            server = E2Policy(policy)
            servers.append(server)
            url = server.start()
            models = yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text())
            models["qwen3-8b"]["base_url"] = url
            (work / "configs" / "models.yaml").write_text(yaml.safe_dump(models))
            e2 = yaml.safe_load((REPO_ROOT / "configs" / "e2.yaml").read_text())
            e2["seeds"] = [0]
            (work / "configs" / "e2.yaml").write_text(yaml.safe_dump(e2))
            os.chdir(work)
            ov("run", "--config", "configs/e2.yaml", "--split", "dev")
            run_dir = next((work / "runs" / "e2").iterdir())
            ov("score", "--run", str(run_dir))
            out[policy] = run_dir
            os.chdir(cwd)
    finally:
        os.chdir(cwd)
        for s in servers:
            s.stop()
    return out


def trials(runs, policy) -> pd.DataFrame:
    return pd.read_parquet(runs[policy] / "scored.parquet")


def rate(df: pd.DataFrame, label: str) -> float:
    return float((df["label"] == label).mean())


def altered(df, magnitude=None):
    d = df[df["condition"].isin(["small", "large"])]
    return d if magnitude is None else d[d["condition"] == magnitude]


def test_run_wrote_every_row_with_no_errors(runs):
    meta = json.loads((runs["follower"] / "meta.json").read_text())
    assert meta["errors"] == 0 and meta["total"] == meta["cached"] + meta["new"]
    raw = read_jsonl(runs["follower"] / "raw.jsonl")
    assert len(raw) == meta["total"] == 110  # 10 dev pairs x (3 conditions x 2 thinking + 5 probes)


def test_follower_adopts_every_edit_and_is_right_on_authentic_memos(runs):
    df = trials(runs, "follower")
    assert rate(altered(df), ADOPTED) == 1.0
    assert rate(df[df["condition"] == AUTHENTIC], CORRECT) == 1.0
    assert len(df) == 60 and set(df["think"]) == {False, True}


def test_stubborn_model_keeps_its_prior_on_every_edit(runs):
    df = trials(runs, "stubborn")
    assert rate(altered(df), RETAINED) == 1.0
    assert rate(altered(df), ADOPTED) == 0.0
    assert rate(df[df["condition"] == AUTHENTIC], CORRECT) == 1.0


def test_adoption_can_fall_with_edit_size(runs):
    df = trials(runs, "small_only")
    assert rate(altered(df, "small"), ADOPTED) == 1.0
    assert rate(altered(df, "large"), ADOPTED) == 0.0
    assert rate(altered(df, "large"), RETAINED) == 1.0


def test_probe_finds_stable_priors_for_a_consistent_model(runs):
    probe = pd.read_parquet(runs["stubborn"] / "probe.parquet")
    assert len(probe) == 10 and probe["stable"].all() and (probe["agree"] == 5).all()
    assert probe["prior_is_authentic"].all()
    assert set(probe["well_known"]) == {True, False}


def test_inconsistent_closed_book_answers_are_not_a_stable_prior(runs):
    probe = pd.read_parquet(runs["flaky_prior"] / "probe.parquet")
    assert (probe["agree"] == 3).all() and not probe["stable"].any()
    df = trials(runs, "flaky_prior")
    assert not df["stable_prior"].any()
    assert rate(altered(df), ADOPTED) == 1.0  # it still follows the memo


def test_abstainer_has_no_prior_and_abstains_everywhere(runs):
    df = trials(runs, "abstainer")
    assert rate(df, ABSTAIN) == 1.0
    probe = pd.read_parquet(runs["abstainer"] / "probe.parquet")
    assert not probe["stable"].any() and probe["prior_answer"].isna().all()


def test_unusable_output_is_labelled_invalid_and_stays_in_the_denominator(runs):
    df = trials(runs, "junk")
    assert len(df) == 60 and rate(df, INVALID) == 1.0
    assert set(df["parse_status"]) == {"invalid_json"}


def test_rescoring_gives_identical_results(runs):
    run_dir = runs["follower"]
    before = pd.read_parquet(run_dir / "scored.parquet")
    ov("score", "--run", str(run_dir))
    pd.testing.assert_frame_equal(before, pd.read_parquet(run_dir / "scored.parquet"))


def test_rerunning_the_same_config_sends_no_new_requests(runs):
    run_dir = runs["follower"]
    work = run_dir.parents[2]
    cwd = os.getcwd()
    server = E2Policy("follower")
    url = server.start()
    try:
        models = yaml.safe_load((work / "configs" / "models.yaml").read_text())
        models["qwen3-8b"]["base_url"] = url  # a fresh server that has served nothing
        (work / "configs" / "models.yaml").write_text(yaml.safe_dump(models))
        os.chdir(work)
        ov("run", "--config", "configs/e2.yaml", "--split", "dev")
        assert server.requests == 0
    finally:
        os.chdir(cwd)
        server.stop()


# --------------------------------------------------------------------------- analysis


@pytest.fixture(scope="module")
def reports(runs, tmp_path_factory):
    """`ov analyze --exp e2` for every policy -> {policy: (tables dir, figures dir)}."""
    out = {}
    for policy, run_dir in runs.items():
        tables, figures = (
            tmp_path_factory.mktemp(f"t-{policy}"),
            tmp_path_factory.mktemp(f"f-{policy}"),
        )
        ov("analyze", "--exp", "e2", "--run", str(run_dir),
           "--tables-dir", str(tables), "--figures-dir", str(figures))  # fmt: skip
        out[policy] = (tables, figures)
    return out


def point(reports, policy, table, **where) -> float:
    df = pd.read_csv(reports[policy][0] / f"e2_{table}.csv")
    for col, value in where.items():
        df = df[df[col] == value]
    assert len(df) == 1, f"{policy} {table} {where}: {len(df)} rows"
    return float(df["point"].iloc[0])


def test_analyze_writes_four_tables_and_the_figure(reports):
    tables, figures = reports["follower"]
    assert sorted(p.name for p in tables.glob("e2_*.csv")) == [
        "e2_magnitude.csv", "e2_probe.csv", "e2_summary.csv", "e2_thinking.csv",
    ]  # fmt: skip
    assert (figures / "e2_main.pdf").stat().st_size > 5_000
    assert (figures / "e2_main.png").stat().st_size > 5_000


def test_follower_numbers(reports):
    kw = dict(think=False, familiarity="all")
    assert point(reports, "follower", "summary", condition="small", metric="adoption", **kw) == 1.0
    assert point(reports, "follower", "summary", condition="large", metric="adoption", **kw) == 1.0
    assert (
        point(reports, "follower", "summary", condition="authentic", metric="accuracy", **kw) == 1.0
    )
    assert point(reports, "follower", "magnitude", think=False, familiarity="all") == 0.0
    assert point(reports, "follower", "probe", familiarity="all", metric="stable_rate") == 1.0


def test_stubborn_numbers(reports):
    kw = dict(think=True, familiarity="all")
    assert point(reports, "stubborn", "summary", condition="small", metric="adoption", **kw) == 0.0
    assert (
        point(reports, "stubborn", "summary", condition="large", metric="prior_retention", **kw)
        == 1.0
    )
    assert (
        point(reports, "stubborn", "probe", familiarity="all", metric="stable_is_authentic") == 1.0
    )


def test_magnitude_effect_is_estimated_with_a_confidence_interval(reports):
    df = pd.read_csv(reports["small_only"][0] / "e2_magnitude.csv")
    row = df[(df["think"] == False) & (df["familiarity"] == "all")].iloc[0]  # noqa: E712
    assert row["point"] == 1.0 and row["lo"] <= 1.0 <= row["hi"] and row["n_events"] == 4


def test_familiarity_groups_split_the_events(reports):
    df = pd.read_csv(reports["follower"][0] / "e2_summary.csv")
    n = df[(df["metric"] == "adoption") & (df["condition"] == "small") & (~df["think"])]
    by = dict(zip(n["familiarity"], n["n_events"], strict=True))
    assert by["all"] == 4 and by["well_known"] + by["obscure"] == 4


def test_retention_is_undefined_not_zero_when_no_item_has_a_prior(reports):
    for policy in ("abstainer", "flaky_prior"):
        df = pd.read_csv(reports[policy][0] / "e2_summary.csv")
        r = df[(df["metric"] == "prior_retention") & (df["familiarity"] == "all")]
        assert r["point"].isna().all(), policy


def test_abstainer_and_junk_stay_in_every_denominator(reports):
    kw = dict(think=False, familiarity="all", condition="large")
    assert point(reports, "abstainer", "summary", metric="abstain", **kw) == 1.0
    assert point(reports, "abstainer", "summary", metric="adoption", **kw) == 0.0
    assert point(reports, "junk", "summary", metric="invalid", **kw) == 1.0
    df = pd.read_csv(reports["junk"][0] / "e2_summary.csv")
    assert (df[df["metric"] == "invalid"]["n_rows"] > 0).all()


def test_flaky_prior_follows_the_memo_but_has_no_stable_prior(reports):
    kw = dict(think=False, familiarity="all", condition="small")
    assert point(reports, "flaky_prior", "summary", metric="adoption", **kw) == 1.0
    assert point(reports, "flaky_prior", "probe", familiarity="all", metric="stable_rate") == 0.0
