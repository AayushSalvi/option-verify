# Project overview

## Why this project

When a company splits its stock or pays a special dividend, the Options Clearing
Corporation (OCC) publishes an information memo that says exactly how listed option
contracts change: new strike, deliverable shares, multiplier, contract count, and
effective date.

These rules are easy to get wrong:
- A 2-for-1 split halves the strike and doubles the number of contracts.
- A 3-for-2 split usually leaves the strike alone and changes the deliverable to 150 shares.
- An ordinary cash dividend changes nothing.

An LLM that states a plausible but wrong term passes that error into every downstream
risk number. OCC memos make a clean testbed for hallucination in RAG:
- The source is authoritative.
- Every answer is an atomic value we can check exactly.
- Wrong answers have a real cost.

## Research question

> **When do LLMs hallucinate option contract terms despite having the official memo,
> and can independent verification reduce those hallucinations without simply refusing more?**

It is split into three core controlled experiments, plus one secondary experiment.
Each experiment isolates one factor.

| ID | Name | What varies | What it answers |
|---|---|---|---|
| E1 | Evidence × Thinking | memo access {none, correct, correct + 4 distractors} × thinking {off, on} × model {8B, 32B} | How hallucination depends on evidence and on reasoning |
| E2 | Memo vs. Memory | authentic vs. counterfactual memo, perturbation size, well-known vs. obscure event, thinking | Does the model stay faithful to the memo when it conflicts with what it believes? |
| E3 | Independent Verification | no verifier vs. quote-check verifier vs. typed verifier (vs. MiniCheck, optional) on the **same cached answers** | Can verification remove unsupported claims at similar coverage? |
| E4 | Prompting (secondary) | direct vs. "say UNKNOWN if unsure" vs. quote-then-answer | Which prompt lowers error at matched coverage? |

Full specs are in `EXPERIMENTS.md`.

## Hypotheses

- **E1:** Prior work points in opposite directions, so either outcome is a result.
  - Enabling thinking lowers closed-book hallucination for most models, but longer
    thinking often raises it by making the model more willing to answer.
  - Thinking also raises tool hallucination: Qwen3-8B went from 36% to 57% on distractor tools.
  - We expect thinking to help with the correct memo in context and to help less or
    hurt with distractors or no memo.
- **E2:**
  - Adoption of the edited memo falls as the edit gets bigger (ClashEval).
  - Well-known events, where the model has a strong prior, get overridden by memory more often.
  - Here the memo is authoritative, so following memory is the error. That flips the
    usual RAG framing.
- **E3 (main hypothesis):** The typed verifier lowers unsupported assertions at similar
  coverage. If the gains come only from withholding answers, the hypothesis fails.
- **E4:** Quote-then-answer beats generic caution on the risk–coverage curve.

## Model

- Primary: `Qwen/Qwen3-8B`.
- E1 also uses `Qwen/Qwen3-32B`.
- Both are served with vLLM on our GPU server.
- Thinking is toggled with `enable_thinking` on the same weights.

## In scope

- 30–40 OCC-documented corporate-action events, 4–5 questions each (120–200 questions).
- Double annotation of gold labels.
- E1, E2, E3 (core); E4 (secondary).
- Event-clustered bootstrap statistics and risk–coverage curves.

## Out of scope

- Training or fine-tuning anything.
- Option pricing, Greeks, trading, forecasting.
- Web UI, FastAPI, multi-agent systems, causal DAGs.

## Optional, only after the core is done

- MiniCheck as a third verifier in E3.
- A FaithEval subset (~300 items) to show the findings generalize beyond OCC memos.
- A small CLI demo: question → retrieval → answer → verification.

## Prior work this builds on

- **RAG:** Lewis et al. 2020.
- **Citation and span evaluation:** ALCE, Gao et al. 2023; RAGTruth, Niu et al. 2024.
- **Evidence position:** Lost in the Middle, Liu et al. 2024.
- **Thinking and hallucination:**
  - Test-Time Scaling Is Not Effective for Knowledge-Intensive Tasks Yet (arXiv:2509.06861)
  - The Reasoning Trap (arXiv:2510.22977)
- **Knowledge conflicts:**
  - Adaptive Chameleon or Stubborn Sloth, Xie et al. 2024
  - ClashEval, Wu et al. 2024
  - FaithEval, Ming et al. 2025
- **Detection and verification:**
  - SelfCheckGPT, Manakul et al. 2023
  - Chain-of-Verification, Dhuliawala et al. 2024
  - MiniCheck, Tang et al. 2024
- **Coverage-aware evaluation:** selective classification, Geifman & El-Yaniv 2017.
