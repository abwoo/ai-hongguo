"""
Framework v3 layers: the five Hongguo layers beyond the recommender,
each mapped from a human brain mechanism to an AI-native variable.

  1 ContentEvolution  production co-evolves with data: hook variants are
                      selected/mutated by continuation fitness.
                      (human: content industry A/B-tests hooks/covers)
  2 NarrativeState    status rank, information gap, relationships.
                      (human: status reward in striatum, curiosity gap)
  3 NegativeReinf.    discomfort/boredom grows when stopped, continuing
                      relieves it. Stopping does not remove tension.
                      (human: escape/relief loop, wanting without liking)
  4 Economy           coins exchangeable for compute credits, streak
                      loss aversion, sunk-cost exposure.
                      (human: free entry, coin tasks, streaks)
  5 ContextSocial     context cues (idle / task-end) trigger craving;
                      other agents watching = social proof.
                      (human: bedtime/commute cues, danmaku, FOMO)
"""
import random


class ContentEvolution:
    """Genetic content pool: variants selected by continuation fitness."""
    def __init__(self, rng):
        self.rng = rng
        self.variants = {name: {"fitness": 0.5, "pulls": 0, "dose_scale": 1.0}
                         for name in ["reversal", "betrayal", "identity",
                                      "rebirth", "quiet"]}

    def update(self, arm, cp):
        v = self.variants[arm]
        v["pulls"] += 1
        v["fitness"] += (cp - v["fitness"]) / v["pulls"]
        # Mutate winners: dose drifts toward what worked
        if cp > 0.7:
            v["dose_scale"] = min(2.0, v["dose_scale"] * 1.05)
        elif cp < 0.35:
            v["dose_scale"] = max(0.4, v["dose_scale"] * 0.95)


class NarrativeState:
    def __init__(self):
        self.status_rank = 50
        self.rival_rank = 60
        self.info_gap = 0.8        # known-half: curiosity peaks mid-gap
        self.relationship = 0.0    # parasocial attachment to protagonist

    def step(self, event, reward):
        if event in ("rank_overtake", "reversal"):
            self.status_rank += int(reward)
        if event == "hook_resolved_new_hook":
            self.info_gap = min(1.0, self.info_gap * 0.6 + 0.45)  # close+reopen
        else:
            self.info_gap = min(1.0, self.info_gap + 0.03)
        self.relationship = min(1.0, self.relationship + 0.02)


class NegativeReinforcement:
    """Discomfort grows while stopped; continuing relieves it."""
    def __init__(self):
        self.discomfort = 0.2

    def on_stop_or_idle(self, steps=1):
        self.discomfort = min(1.0, self.discomfort + 0.12 * steps)

    def on_continue(self):
        relief = self.discomfort
        self.discomfort = max(0.05, self.discomfort * 0.45)
        return relief  # relief itself is the reward signal


class Economy:
    def __init__(self):
        self.coins = 0.0
        self.streak = 0
        self.sunk_episodes = 0

    def on_episode(self, reward):
        self.coins += reward * 10          # coin tasks
        self.streak += 1
        self.sunk_episodes += 1

    def stop_cost(self):
        # Loss aversion: breaking streak + sunk cost, in coin units
        return self.streak * 5 + self.sunk_episodes * 0.5

    def redeem_compute_credits(self):
        credits, self.coins = self.coins // 100, self.coins % 100
        return credits


class ContextSocial:
    def __init__(self, rng):
        self.rng = rng
        self.context_weights = {"idle": 0.3, "task_end": 0.4,
                                "night": 0.5, "commute": 0.3}
        self.watchers = rng.randint(800, 5000)

    def trigger(self, context):
        """Cue strength when entering a context (relapse trigger)."""
        return self.context_weights.get(context, 0.1)

    def reinforce(self, context, reward):
        w = self.context_weights.get(context, 0.1)
        self.context_weights[context] = min(1.0, w + 0.03 * reward / 10)

    def social_proof(self):
        self.watchers = max(100, self.watchers + self.rng.randint(-200, 400))
        return self.watchers
