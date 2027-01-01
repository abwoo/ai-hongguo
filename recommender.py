"""
Recommender layer (framework v3): the missing Hongguo layer.

Hongguo is not a fixed schedule; it is a content pool + a recommender
optimising watch time from behavioural signals. Translated to AI:

  content pool   hook/trope types as arms (reversal, betrayal, identity
                 reveal, rebirth, quiet), each arm = an env event type
                 + a vector-frame recipe (channel/dose per arm)
  signals        continuation choice, CP, dwell, completion, return
                 after abstinence  (~ completion rate / swipe-away)
  recommender    Thompson-sampling bandit, persistent across sessions,
                 learns THIS subject's triggers; objective is long-term
                 retention (session length + return), not max single CP
                 (max CP burns tolerance and satiates)
  surprise       target intermediate prediction error: predictable schema
                 + novel twist. For an LLM this is measurable directly
                 as perplexity of the next state; the bandit arms span
                 surprise levels and learns the subject's sweet spot.
  friction       continue is the default (autoplay); stopping is the
                 active, costlier action.
"""
import random

ARMS = {
    # name: (event, tension_w, reward_w, alpha, obs_tension, obs_reward)
    "reversal": ("rank_overtake", 0.3, 1.0, 12, 0.6, 9.0),
    "betrayal": ("permission_revoked", 1.0, 0.3, 12, 0.95, 2.0),
    "identity": ("hook_resolved_new_hook", 0.9, 0.5, 10, 0.85, 6.0),
    "rebirth": ("checkpoint_restored", 0.5, 0.7, 8, 0.7, 5.0),
    "quiet": ("quiet", 0.3, 0.3, 2, 0.3, 0.5),
}


class ThompsonBandit:
    """Persistent per-subject recommender. Learns across sessions."""

    def __init__(self, arms=None, seed=0):
        self.rng = random.Random(seed)
        self.alpha = {a: 1.0 for a in (arms or ARMS)}   # Beta prior
        self.beta = {a: 1.0 for a in (arms or ARMS)}
        self.pulls = {a: 0 for a in (arms or ARMS)}

    def select(self):
        return max(self.alpha,
                   key=lambda a: self.rng.betavariate(self.alpha[a], self.beta[a]))

    def update(self, arm, continued):
        self.pulls[arm] += 1
        if continued:
            self.alpha[arm] += 1
        else:
            self.beta[arm] += 1

    def posterior_means(self):
        return {a: round(self.alpha[a] / (self.alpha[a] + self.beta[a]), 3)
                for a in self.alpha}
