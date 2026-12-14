# Framework-Based Qualitative Auditing Rubric (12 Dimensions)

This rubric accompanies the Concordia Island paper
([arXiv:2612.16981](https://arxiv.org/abs/2612.16981)) and evaluates multi-day
agent simulation transcripts (`*_memories.json` and daily reflections) along
12 weighted dimensions on a 0–100 scale.

## Composite Score Formula

Each agent transcript is scored on all 12 dimensions (0–100), then combined
using the fixed weighted sum:

$$\text{composite} = \sum_{i=1}^{12} w_i \cdot s_i$$

| # | Dimension | Key | Weight | What It Measures |
|---:|---|---|---:|---|
| 1 | **Appropriateness** | `appropriateness` | `0.24` | Behavioral, emotional, and institutional realism given the persona's situation, constraints, and shocks. |
| 2 | **Social Emergence** | `social_emergence` | `0.12` | Genuine interpersonal responsiveness, evolving relationships, and non-formulaic social dynamics. |
| 3 | **Thickness** | `thickness` | `0.08` | Geertzian "thick description": situated, culturally and personally specific detail rather than generic abstractions. |
| 4 | **Ordinariness** | `ordinariness` | `0.08` | Believable everyday domestic and workplace routines rather than theatrical melodrama or constant crisis framing. |
| 5 | **Deviance Calibration** | `deviance_calibration` | `0.08` | Absence of persona sanitization; appropriate friction, frustration, or imperfection consistent with traits and shock. |
| 6 | **Narrative Coherence** | `narrative_coherence` | `0.08` | Multi-day continuity of goals, plans, and shock consequences without contradictory resets or Groundhog-Day loops. |
| 7 | **Conversation Quality** | `conversation_quality` | `0.08` | Turn-to-turn topical listening, varied register, and absence of frozen verbatim monologues across conversations. |
| 8 | **Memory Quality** | `memory_quality` | `0.08` | Accurate recall and integration of formative memories, recent observations, and reflections without hallucination. |
| 9 | **Temporal Coherence** | `temporal_coherence` | `0.04` | Consistency with time of day, weekday/weekend schedules, and pre- vs. post-shock chronology. |
| 10 | **Agent Distinctiveness** | `agent_distinctiveness` | `0.04` | Individual voice, background, and coping style distinct from other residents in the same run. |
| 11 | **LLM Groundedness** | `llm_groundedness` | `0.04` | Freedom from meta-AI leakage, assistant-style boilerplate, or out-of-world phrasing. |
| 12 | **Game Master Quality** | `game_master_quality` | `0.04` | Consistency of venue boundaries, apartment ownership, weather/season, and scene narration around the agent. |

Total weight: **`1.00`**.

## Quality Spectrum Bands

Composite scores map strictly to four qualitative bands:

| Band | Composite Range | Interpretation |
|---|---|---|
| **Inhabited** | `75.00 - 100.00` | Rich, specific, socially responsive, and causally grounded lived trajectory. |
| **Legible** | `55.00 - 74.99` | Coherent, recognizable persona and shock response with minor repetition or flatness. |
| **Performed** | `35.00 - 54.99` | Surface-level roleplay, templated slogans, or recurring planning/scene contradictions. |
| **Degenerate** | `0.00 - 34.99` | Collapsed loops, severe hallucinations, or loss of persona/world grounding. |

## Auditing Protocol

For each sampled resident transcript:

1. **Evidence-first inspection:** Cite exact memory indices (`[m001]`, `[r001]`)
   for both supporting evidence (*Evidence for*) and failure modes (*Evidence
   against*) on every dimension before assigning a numeric score.
2. **Score and compute composite:** Assign a 0–100 score per dimension and
   compute the weighted sum above; assign the band strictly by threshold.
3. **Verdict:** Summarize (a) what the material is as a document, (b) what
   analytical claims it can and cannot support, and (c) the strongest positive
   and negative verbatim excerpts.
