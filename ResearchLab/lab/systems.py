"""Graph ranking and three controlled simulations plus forecasting."""
import networkx as nx
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.linear_model import Ridge


def graph(seed):
    g = nx.les_miserables_graph()
    rng = np.random.default_rng(seed)
    edges = list(g.edges())
    held = [edges[i] for i in rng.choice(len(edges), len(edges)//5, replace=False)]
    train = g.copy()
    train.remove_edges_from(held)
    pairs = list(nx.non_edges(train))
    truth = [g.has_edge(*p) for p in pairs]
    def score(method):
        values = [s for a, b, s in method(train, pairs)]
        return average_precision_score(truth, values)
    return dict(degree=score(nx.preferential_attachment), adamic=score(nx.adamic_adar_index))


def signal(seed):
    rng = np.random.default_rng(seed)
    t = np.arange(2400)
    clean = 3*np.sin(t*2*np.pi/24) + .002*t + rng.normal(0, .5, len(t))
    noisy = clean.copy()
    faults = rng.choice(np.arange(1600, 2400), 40, replace=False)
    noisy[faults] += rng.choice([-4, 4], len(faults))
    target = np.isin(t[1600:], faults)
    def ap(series):
        return average_precision_score(target, np.abs(series[1600:]))
    detection = dict(global_ap=ap(noisy-clean[:1600].mean()),
                     seasonal_ap=ap(noisy-np.roll(noisy, 24)))
    # Rolling one-step forecasts. Observations up to t-1 are available.
    x = np.column_stack([np.roll(clean, lag) for lag in (1, 23, 24, 25, 48)])
    model = Ridge().fit(x[48:1600], clean[48:1600])
    def mae(pred):
        return np.abs(pred-clean[1600:]).mean()
    return detection, dict(seasonal=mae(x[1600:, 2]), ridge=mae(np.einsum("ij,j->i", x[1600:], model.coef_) + model.intercept_))


def traffic(seed):
    arrivals = np.random.default_rng(seed).poisson([.63, .23], (2000, 2))
    result = {}
    for adaptive in (False, True):
        queue = np.zeros(2, dtype=int)
        history = []
        for tick, incoming in enumerate(arrivals):
            queue += incoming
            lane = queue.argmax() if adaptive else tick % 2
            queue[lane] = max(0, queue[lane]-1)
            history.append(queue.copy())
        key = "longest" if adaptive else "fixed"
        result[key] = np.mean(history, axis=0).sum()
        result[key+"_peak"] = int(np.max(history))
    return result


def bandit(seed):
    # Matched potential outcomes for all policies, observed only for chosen arm.
    probabilities = np.array([.42, .47, .56, .50])
    outcomes = np.random.default_rng(seed).random((3000, 4)) < probabilities
    result = {}
    for explore in (False, True):
        counts, wins = np.zeros(4), np.zeros(4)
        for t, rewards in enumerate(outcomes):
            if t < 4:
                arm = t
            else:
                bonus = np.sqrt(2*np.log(t)/counts) if explore else 0
                arm = (wins/counts + bonus).argmax()
            counts[arm] += 1
            wins[arm] += rewards[arm]
        result["ucb" if explore else "greedy"] = (probabilities.max()-probabilities) @ counts
    return result
