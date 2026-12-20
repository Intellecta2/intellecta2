# Applied ML lab

Ten small, AI-assisted experiments. The common question is when a simple baseline breaks. Start with [search](lab/search.py), [classification](lab/models.py) or [simulation and graphs](lab/systems.py).

## Reproduce

From this directory with Python 3.13, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
python lab/search.py "pani leak"
```

[Results](results.json) include every missed query and each seeded run. Summary pairs are mean and sample standard deviation over seeds 0–9. Repeated splits overlap. The two search tests are fixed examples. The CLI combines both search enhancements for exploration.

## Findings and open questions

1. **Civic document retrieval** · On 20 English queries against ten fictional rules, word TF-IDF ranked 10 correctly first. Character sequences of length 3–5 got 18. “Garbage collection” still misses “waste pickup”. Try independently written paraphrases with no shared terms. Equal scores favor earlier rows.
2. **Confidence-based review** · A random forest scored 97.16% on all test digits. Accepting predictions above or at the validation confidence 20th percentile gave 99.95% accuracy on 81.24% of cases. The remaining cases need review. Measure errors by digit before choosing a threshold.
3. **Hinglish query expansion** · Adding a small glossary raised first-place matches from 9 to 14 of 20 Romanized queries. The glossary and prompts were designed together. Freeze the dictionary before testing with new speakers.
4. **Sensor fault ranking** · On 40 injected spikes among 800 simulated readings, comparing with 24 steps earlier raised average precision from .328 to .559 versus deviation from the training mean. A spike can trigger another alert a cycle later. Test a median over multiple cycles.
5. **Missing links** · Hide one fifth of the edges of the NetworkX Les Misérables character graph. Rank all missing pairs using only retained edges. Adamic–Adar scored .561 average precision versus .102 for degree product. Random removal tests reconstruction. Temporal prediction would require dated edges.
6. **Image shift robustness** · Shifting digits one pixel right cut forest accuracy from 97.16% to 47.93%. Adding left and right translations to training recovered 96.80% on shifted inputs. Clean accuracy reached 97.47%. Test unseen rotations to check whether robustness transfers.
7. **Traffic scheduling** · Serving the longer queue reduced mean backlog from 126.61 to 2.50 vehicles across 2,000 simulated ticks per seed. The busy lane receives .63 arrivals per tick and alternating service gives it only .50 capacity. Compare against a demand-weighted schedule with switching delays before drawing practical conclusions.
8. **Bandit exploration** · Four simulated Bernoulli arms over 3,000 decisions gave mean pseudo-regret of 141.4 for greedy and 110.0 for UCB1. Greedy's standard deviation was 141.2. More seeds and randomized tie breaking are needed before claiming a stable advantage.
9. **Compact recognition** · Replacing 1,010 training vectors with ten class means cut feature storage from 517,120 to 5,120 bytes. Nearest-neighbor accuracy fell from 98.24% to 90.44%. These counts exclude runtime overhead. Try several prototypes per class.
10. **Seasonal forecasting** · On 800 simulated one-step forecasts, lagged ridge regression reduced mean absolute error from .575 to .447 versus repeating yesterday's value. Training uses the first 1,600 timestamps. Earlier test readings become available as time advances. Test a change in season length next.

The three digit studies use [scikit-learn digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) with stratified train, validation and test counts of 1,010, 337 and 450. The [NetworkX graph](https://networkx.org/documentation/stable/reference/generated/networkx.generators.social.les_miserables_graph.html) is unweighted here. All other inputs are fictional or simulated. No external API or personal data is needed.
