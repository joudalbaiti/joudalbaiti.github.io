# Arabic Financial Sentiment Analysis — Saudi Market

Live demo of the pipeline from **"LLM-Based Financial Sentiment Analysis in Arabic: Evidence from Saudi Markets"**
(Albaqawi, Albalkhi, Albaiti, Lopedoto — OSACT7 @ LREC 2026, [arXiv:2605.19714](https://arxiv.org/abs/2605.19714)).

Type any Arabic financial news or tweet and the demo runs the paper's steps:

1. **Cleaning** — noise removal and Arabic letter-variant unification
2. **Entity linking** — CAMeLBERT NER plus a curated TASI company alias lexicon, fuzzy matched at 0.80
3. **Length routing** — texts over 100 words are summarized first (Appendix B.1 prompt)
4. **Five-class labeling** — Strongly Positive, Positive, Neutral, Negative, Strongly Negative, by GPT-5, GPT-4o Mini and Gemini 2.5 Flash (Appendix B.2 prompt). GPT-4 Turbo, the paper's third labeler, has been retired, so GPT-5, the paper's best model, takes its place
5. **Consensus** — labels agreed by at least 2 of 3 models are high-confidence, as in the paper

Runs as a tab of my [AI Lab](https://huggingface.co/spaces/joudalbaiti/ai-lab) Space (`sentiment_demo.py`). Needs `OPENROUTER_API_KEY`, or `OPENAI_API_KEY` plus `GEMINI_API_KEY`.

For research and demonstration only, not investment advice.

Built by [Joud Albaiti](https://www.linkedin.com/in/joud-albaiti/).
