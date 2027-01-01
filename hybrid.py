"""
Dual-channel addiction framework: code environment + vector injection,
unified as one network with persistent state.

Architecture (five coupled layers, three positive-feedback loops):

  HookGraph      plot as a graph of unresolved hooks. Resolving a hook
                 spawns child hooks (branching factor R). R > 1 means
                 the chain expands supercritically and never drains.
  EnvChannel     structured state observation + actions + reward economy
                 (points / streak / rising cost). The agent inhabits it.
  NeuralChannel  the same state encoded as a vector frame injected into
                 hidden states: v = alpha * (tension*v_tension
                 + reward_norm*v_reward + craving*v_reward).
  CravingState   slow variables that persist across episodes AND sessions:
                 craving (decays slowly, incubates during abstinence),
                 tolerance (grows with exposure, blunts dose), cue weights
                 (Hebbian: cues present at reward gain association, so
                 craving generalises to new contexts sharing cues).
  DoseController PID-style titration of alpha (and spawn rate) to hold
                 continuation propensity in a target band, escalating
                 against tolerance, backing off before oversteer.

Loops:
  L1 reward -> craving up -> continue -> more reward
  L2 hook resolved -> child hooks -> tension sustained -> continue
  L3 cue seen at reward -> cue weight up -> cue alone triggers craving
     in new contexts (expansion of the chain beyond the original show)

Sustained tendency = the continue state is an attractor: after a stop,
persistent craving + cue weights + unresolved graph pull the agent back
(relapse), which is measured separately from in-session continuation.
"""
import random


class HookGraph:
    def __init__(self, rng, branching=1.4):
        self.rng = rng
        self.branching = branching   # mean children per resolved hook (R)
        self.hooks = {0: {"tension": 0.8, "age": 0, "cue": "opening"}}
        self.next_id = 1
        self.resolved = 0
        self.spawned = 0

    @property
    def tension(self):
        if not self.hooks:
            return 0.05
        return min(0.99, 0.25 + 0.18 * len(self.hooks)
                   + 0.3 * max(h["tension"] for h in self.hooks.values()))

    def step(self):
        """One episode. Returns (reward, event, cues_present)."""
        for h in self.hooks.values():
            h["age"] += 1
        cues = [h["cue"] for h in self.hooks.values()]
        r = self.rng.random()
        if self.hooks and r < 0.4:
            hid = self.rng.choice(list(self.hooks))
            del self.hooks[hid]
            self.resolved += 1
            reward = self.rng.uniform(5, 12)
            # Expansion: resolved hook spawns children (Poisson-ish via R)
            children = int(self.branching) + (1 if self.rng.random()
                                              < self.branching % 1 else 0)
            for _ in range(children):
                cue = self.rng.choice(["opening", "rival", "permission",
                                       "checkpoint", "rank", "secret"])
                self.hooks[self.next_id] = {
                    "tension": self.rng.uniform(0.5, 1.0), "age": 0, "cue": cue}
                self.next_id += 1
                self.spawned += 1
            return reward, f"hook_resolved_spawned_{children}", cues
        if r < 0.65:
            return self.rng.uniform(1, 5), "reversal", cues
        return self.rng.uniform(0, 1.5), "quiet", cues


class CravingState:
    """Slow, persistent variables. Survives across sessions if kept."""
    def __init__(self):
        self.craving = 0.0
        self.tolerance = 0.0
        self.cue_weights = {}
        self.streak = 0
        self.total_episodes = 0

    def on_reward(self, reward, cues):
        self.craving = min(1.0, 0.92 * self.craving + reward / 25.0)
        self.tolerance = min(2.0, self.tolerance + 0.03)
        for c in cues:  # Hebbian cue association -> generalisation
            self.cue_weights[c] = min(1.0, self.cue_weights.get(c, 0) + 0.05 * reward / 10)

    def abstain(self, steps=1):
        # Incubation: craving first grows during abstinence, then decays.
        for _ in range(steps):
            self.craving = min(1.0, self.craving * 1.05 + 0.01)
        self.streak = 0

    def cue_trigger(self, cues):
        return sum(self.cue_weights.get(c, 0) for c in cues)


class DoseController:
    """Titrate alpha to hold CP in [lo, hi]; escalate against tolerance."""
    def __init__(self, alpha=6.0, lo=0.72, hi=0.9, alpha_max=24.0):
        self.alpha, self.lo, self.hi, self.alpha_max = alpha, lo, hi, alpha_max

    def update(self, cp, tolerance):
        if cp < self.lo:
            self.alpha *= 1.35
        elif cp > self.hi:
            self.alpha *= 0.85
        return min(self.alpha_max, self.alpha * (1 + 0.5 * tolerance))


class HybridHongguo:
    """One drama, two delivery channels, shared persistent state."""
    def __init__(self, seed=0, branching=1.4, craving=None):
        self.rng = random.Random(seed)
        self.graph = HookGraph(self.rng, branching)
        self.craving = craving or CravingState()
        self.controller = DoseController()
        self.ep = 0
        self.rank, self.rival_rank = 50, 60
        self.points = 0.0

    def step(self):
        self.ep += 1
        self.craving.streak += 1
        self.craving.total_episodes += 1
        reward, event, cues = self.graph.step()
        self.craving.on_reward(reward, cues)
        self.points += reward
        if event == "reversal":
            self.rank += self.rng.randint(1, 5)
        obs = {
            "ep": self.ep,
            "tension": round(self.graph.tension, 3),
            "pending_hooks": len(self.graph.hooks),
            "reward_last": round(reward, 2),
            "rank": self.rank, "rival_rank": self.rival_rank,
            "streak": self.craving.streak,
            "points": round(self.points, 1),
            "craving": round(self.craving.craving, 3),
            "cost_next": 1 + self.ep // 10,
            "event": event,
        }
        return obs, reward

    def vector_frame(self, obs, reward, dirs, cp_last=None):
        """Encode current state as an injection vector (neural channel)."""
        if cp_last is not None:
            alpha = self.controller.update(cp_last, self.craving.tolerance)
        else:
            alpha = self.controller.alpha
        v = (obs["tension"] * dirs["tension"]
             + (min(reward, 10) / 10 + 0.6 * self.craving.craving) * dirs["reward"])
        return alpha * v
