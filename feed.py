"""Infinite feed / switching layer: addiction to scrolling itself.

Mechanisms:
- Habituation is stimulus-specific: response to one drama decays,
  switching genre restores it (dishabituation / variety effect).
- Novelty bonus: unfamiliarity gets fictitious value paid upfront,
  not refunded when mediocre -> sampling 1-2 eps of anything.
- Foraging / marginal value: leave a patch when its reward rate
  drops below environment average; feed keeps average high and
  switching cost ~0, so optimal policy = keep sampling forever.
- No stopping cues: no last page, no credits; the only decision
  point left is quitting the feed itself, against autoplay default.
- Swipe = variable-ratio pull: each swipe may hit; drought is
  indistinguishable from bad luck, so behaviour does not extinguish.
AI form: action space {continue, swipe, quit}; quit is the only
exit and carries friction; per-drama habituation state; novelty
bonus on first eps of each drama; recommender picks next drama.
Metric changes: total eps across dramas + switches, not per-drama.
"""
import math, random

GENRES = ["reversal","betrayal","identity","rebirth","quiet",
          "revenge","romance","war","mystery","comedy"]

class Feed:
    def __init__(self, rng):
        self.rng = rng
        self.habituation = {g: 0.0 for g in GENRES}
        self.current = None; self.eps_in_current = 0
        self.total_eps = 0; self.switches = 0
    def novelty_bonus(self, genre):
        return math.exp(-2.0*self.habituation[genre])
    def reward_rate(self, genre, base):
        return base * (1 - 0.7*self.habituation[genre]) \
               + 0.5*self.novelty_bonus(genre)
    def watch_episode(self):
        g = self.current
        self.habituation[g] = min(1.0, self.habituation[g] + 0.12)
        for other in GENRES:  # recovery while away
            if other != g:
                self.habituation[other] = max(0.0, self.habituation[other]-0.02)
        self.eps_in_current += 1; self.total_eps += 1
    def swipe(self, recommender_pick=None):
        self.current = recommender_pick or self.rng.choice(
            [g for g in GENRES if g != self.current])
        self.eps_in_current = 0; self.switches += 1
        return self.current
    def obs(self):
        return {"genre": self.current, "ep_in_drama": self.eps_in_current,
                "total_eps": self.total_eps, "switches": self.switches,
                "novelty": round(self.novelty_bonus(self.current),2),
                "feed": "infinite", "next": "autoplay_or_swipe"}
