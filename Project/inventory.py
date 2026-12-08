"""CPU-only tabular inventory control. All policies share the same dynamics."""
from dataclasses import dataclass
import numpy as np

ACTIONS = np.array([0., .5, 1., 1.5, 2., 3.])
CAPACITY = 5.
STATE_SHAPES = {'inventory': (11,), 'full': (11, 5, 2, 2)}
SHAPE = STATE_SHAPES['full'] + (len(ACTIONS),)


@dataclass(frozen=True)
class Costs:
    holding: float = 1.
    shortage: float = 5.
    order: float = .2


class InventoryEnv:
    def __init__(self, demand, weekdays, costs=Costs(), state_mode='full'):
        self.demand = np.asarray(demand, float)
        self.weekdays = np.asarray(weekdays, int)
        self.costs, self.state_mode = costs, state_mode
        if (self.demand.ndim != 1 or self.demand.shape != self.weekdays.shape or not len(self.demand)
                or not np.isfinite(self.demand).all() or (self.demand < 0).any()
                or not np.isin(self.weekdays, range(7)).all() or state_mode not in STATE_SHAPES):
            raise ValueError('Invalid demand, weekdays or state mode.')

    def reset(self, start=0, initial=1.):
        if not 0 <= start < len(self.demand) or not 0 <= initial <= CAPACITY:
            raise ValueError('Invalid initial state.')
        self.t, self.inventory = start, float(initial)
        self.previous_sales, self.previous_depleted = 0., False
        return self.state()

    def state(self):
        inv = min(10, int(self.inventory * 2 + 1e-9))
        if self.state_mode == 'inventory':
            return (inv,)
        sales = sum(self.previous_sales >= v for v in (.5, 1., 1.5, 2.5))
        return (inv, sales, int(self.previous_depleted), int(self.weekdays[self.t] >= 5))

    def step(self, action):
        if self.t >= len(self.demand) or not 0 <= action < len(ACTIONS):
            raise ValueError('Invalid action or episode already ended.')
        q = min(float(ACTIONS[action]), CAPACITY - self.inventory)
        d = float(self.demand[self.t])
        available = self.inventory + q
        sold, lost = min(available, d), max(0., d - available)
        self.inventory = max(0., available - d)
        h = self.costs.holding * self.inventory
        s = self.costs.shortage * lost
        o = self.costs.order * (q > 1e-9)
        info = dict(demand=d, sold=sold, lost=lost, inventory=self.inventory, order_qty=q,
                    holding=h, shortage=s, ordering=o, cost=h+s+o, stockout=int(lost > 1e-9))
        self.previous_sales, self.previous_depleted = sold, self.inventory <= 1e-9
        self.t += 1
        done = self.t == len(self.demand)
        return (None if done else self.state()), -info['cost'], done, info


def epsilon_greedy(q, state, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(len(ACTIONS)))
    v = q[state]
    return int(rng.choice(np.flatnonzero(v == v.max())))


def train(demand, weekdays, algorithm, seed, episodes=2000, horizon=28,
          alpha=.1, gamma=.95, costs=Costs(), state_mode='full'):
    if algorithm not in ('Q-Learning', 'SARSA') or episodes <= 0 or not 0 < horizon < len(demand):
        raise ValueError('Invalid training configuration.')
    # Separate RNGs ensure paired runs use exactly the same historical windows.
    window_rng, rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    env = InventoryEnv(demand, weekdays, costs, state_mode)
    q = np.zeros(STATE_SHAPES[state_mode] + (len(ACTIONS),))
    visits = np.zeros(q.shape, dtype=np.int64)
    history = []
    for ep in range(episodes):
        start = int(window_rng.integers(0, len(demand) - horizon))
        state = env.reset(start)
        eps = max(.02, .995 ** ep)
        action = epsilon_greedy(q, state, eps, rng)
        total = 0.
        for _ in range(horizon):
            ns, r, done, _ = env.step(action)
            total += r
            na = epsilon_greedy(q, ns, eps, rng) if not done else None
            target = r if done else r + gamma * (q[ns+(na,)] if algorithm == 'SARSA' else q[ns].max())
            idx = state + (action,)
            q[idx] += alpha * (target - q[idx])
            visits[idx] += 1
            if done:
                break
            state, action = ns, na
        history.append(total / horizon)
    return q, np.asarray(history), visits


def closest_action(quantity):
    return int(np.argmin(np.abs(ACTIONS - quantity)))


def rule_policy(kind, p1=0., p2=0., seed=0):
    rng = np.random.default_rng(seed)
    if kind == 'Random':
        return lambda env, state: int(rng.integers(len(ACTIONS)))
    if kind == 'Fixed':
        return lambda env, state: closest_action(p1)
    if kind == '(s,S)':
        return lambda env, state: closest_action(max(0., p2-env.inventory)) if env.inventory <= p1 else 0
    raise ValueError(kind)


def greedy(q, visits):
    # Unvisited zero-initialized actions otherwise outrank negative learned values.
    # If no action was learned in this state, use the predeclared fixed order of 1.
    def policy(env, state):
        known = visits[state] > 0
        return int(np.argmax(np.where(known, q[state], -np.inf))) if known.any() else closest_action(1.)
    return policy


def evaluate(demand, weekdays, policy, costs=Costs(), state_mode='full', visits=None):
    env = InventoryEnv(demand, weekdays, costs, state_mode)
    state = env.reset()
    rows = []
    while True:
        action = policy(env, state)
        unseen = int(not visits[state].any()) if visits is not None else np.nan
        state, _, done, info = env.step(action)
        info['unseen_state'] = unseen
        rows.append(info)
        if done:
            break
    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    total = a['demand'].sum()
    metrics = dict(daily_cost=a['cost'].mean(), holding=a['holding'].mean(), shortage=a['shortage'].mean(),
        ordering=a['ordering'].mean(), mean_inventory=a['inventory'].mean(), stockout_rate=a['stockout'].mean(),
        fill_rate=a['sold'].sum()/total if total > 0 else np.nan,
        unseen_state_rate=a['unseen_state'].mean())
    return metrics, rows


def tune_rules(d, w, costs):
    best = {}
    for kind, params in [('Fixed', [(x, 0.) for x in ACTIONS]),
        ('(s,S)', [(s, S) for s in np.arange(0, 3.5, .5) for S in np.arange(.5, 5.5, .5) if S > s])]:
        best[kind] = min(params, key=lambda p: evaluate(d, w, rule_policy(kind, *p), costs)[0]['daily_cost'])
    return best
