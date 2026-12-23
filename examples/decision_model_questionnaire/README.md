# Decision-model questionnaire

Administers a Likert questionnaire to a persona with a decision model (such as
`gemini-decision-1` on the Gemini API, or `nimble` on your own machine). Instead
of sampling one answer per item, the decision model returns a probability
distribution over the response scale, so each item yields a distribution and an
expected score, and each scale score is the mean expected keyed item score.

```shell
export GEMINI_API_KEY=...
python -m examples.decision_model_questionnaire.run \
    --persona "Alice is a shy, meticulous archivist who loves poetry." \
    --question_type score   # or: choice
```

Requires `pip install gdm-concordia[google]` with `google-genai>=3.2.0` (the
release that added `client.decisions`). `administer_test.py` runs the same
pipeline offline with a fake decisions client.

## Without an API key

[Ollama](https://ollama.com) (0.35 or later) serves open
[decision models](https://ollama.com/search?c=decision) on your own machine:

```shell
ollama pull nimble
python -m examples.decision_model_questionnaire.run --api_type ollama \
    --model_name nimble \
    --persona "Alice is a shy, meticulous archivist who loves poetry."
```

`nimble` has 9B parameters. `tev1` (4B) and `d3:4b` (with Ollama 0.40.9 or
later) need less memory. The probabilities of local models are not necessarily
calibrated; see their model pages.

Requires `pip install gdm-concordia[ollama]` with `ollama>=0.6.3` (the release
that added `client.systemone`).

## Instrument and rights

The items, keying and response scale are the IPIP 50-item Big-Five Factor
Markers from the International Personality Item Pool
(https://ipip.ori.org/New_IPIP-50-item-scale.htm). IPIP items are in the public
domain: they can be copied, edited, translated and used for any purpose without
permission or fee. Reference: Goldberg, L. R. (1992). The development of
markers for the Big-Five factor structure. *Psychological Assessment, 4*,
26-42.
