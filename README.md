# Intellecta2

I build web applications and study how machine learning systems behave when the test conditions change. I’m seeking **research internships at IITs** in multilingual information retrieval, graph learning and trustworthy AI.

## Research projects

### [Nyaya Search](https://github.com/Intellecta2/nyaya-search) · Hindi and English retrieval

Can a small set of bilingual questions help search English constitutional passages? On IndicConBench, a mapping learned from 372 paired prompts retrieved the target in the top five for **24 of 47 held-out Hindi prompts**, compared with 19 for nearest-question transfer. The corpus contains 465 passages.

### [Graph Recovery](https://github.com/Intellecta2/graph-recovery) · Citation networks

Which model best recovers missing Cora links? Across five splits, a graph autoencoder led on random non-links with **0.840 average precision**. When non-links shared a neighbour, text similarity led instead, scoring 0.670 versus 0.598 for the autoencoder.

### [Verity Calibration](https://github.com/Intellecta2/verity-calibration) · Confidence under distribution shift

When should a model defer a decision? On UCI Wine Quality, a random forest’s error among accepted predictions rose **from 17.9% to 37.5%** when moving from white to red wines. Neither sigmoid nor isotonic calibration improved mean Brier score.

Each independent, AI-assisted study includes Python code, data checksums, tests, benchmark outputs and limitations.

## Software projects

| Project | What to look for |
| --- | --- |
| [Verity](https://github.com/Intellecta2/verity) | How a release check connects a user-facing promise to evidence from tests. |
| [RegOS](https://github.com/Intellecta2/RegOS) | A hackathon prototype that turns regulatory obligations into tasks. |
| [JanSetu](https://github.com/Intellecta2/JanSet) | A multilingual civic-service kiosk prototype designed for local use. |

## Experiments

[Applied ML lab](https://github.com/Intellecta2/intellecta2/tree/main/ResearchLab) includes reproducible Python comparisons, tests and raw results. One example explores why a one-pixel shift can break a handwritten digit classifier and how training with translated images changes the result.
