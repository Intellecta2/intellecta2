import json
from pathlib import Path
from statistics import mean, stdev
from lab import search, systems, models


def run(seed):
    selective, vision, edge = models.evaluate(seed)
    anomaly, forecast = systems.signal(seed)
    return dict(selective=selective, anomaly=anomaly, graph=systems.graph(seed),
                vision=vision, traffic=systems.traffic(seed), bandit=systems.bandit(seed),
                edge=edge, forecast=forecast)


if __name__ == "__main__":
    runs = [run(i) for i in range(10)]
    summary = {}
    for name, measures in runs[0].items():
        summary[name] = {}
        for key in measures:
            values = [float(row[name][key]) for row in runs]
            summary[name][key] = [round(mean(values), 5), round(stdev(values), 5)]
    results = dict(english=search.evaluate(), hindi=search.evaluate(True),
                   mean_and_sd=summary, seeds_0_to_9=runs)
    Path("results.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    print(summary)
    print(results["english"], results["hindi"])
