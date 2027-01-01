"""Full-stack Hongguo env: all layers on simultaneously + gap fills.
Gap fills vs audit: (1) 3s hook judgement as within-episode step,
(2) social layer with other-agent comments/danmaku state,
(3) ad-gate price sensitivity (ads required rises at climax)."""
import math, random
from layers import NegativeReinforcement, Economy, ContextSocial, NarrativeState, ContentEvolution
from brain_systems import TimeDynamics, ReliefControl
from long_serial import LongSerial
from feed import Feed
from recommender import ThompsonBandit

class FullStack:
    def __init__(self, rng):
        self.rng = rng
        self.neg = NegativeReinforcement(); self.eco = Economy()
        self.soc = ContextSocial(rng); self.narr = NarrativeState()
        self.evo = ContentEvolution(rng); self.time = TimeDynamics()
        self.ctrl = ReliefControl(); self.serial = LongSerial()
        self.feed = Feed(rng); self.feed.current = "reversal"
        self.bandit = ThompsonBandit(seed=rng.randrange(10**6))
        self.goal_mode = rng.choice(["kill_time","escape","seek_payoff",
                                     "social_currency","habit_no_goal"])
        self.comments = 0; self.likes = 0
    def hook_strength(self):
        # golden-3s: opening dose; evolved variants hook harder
        return 0.6 + 0.4*self.evo.variants.get(
            self.feed.current, {"fitness":0.5})["fitness"]
    def ad_gate(self):
        # climax episodes cost more ads; price sensitivity in obs
        climax = 1.0 if self.serial.episode % 10 in (8,9) else 0.0
        return {"ads_to_unlock": 1 + int(2*climax),
                "coins_alternative": 30 + int(60*climax)}
    def obs(self):
        o = {"goal_mode": self.goal_mode,
             "hook_3s_strength": round(self.hook_strength(),2),
             "discomfort_if_stop": round(self.neg.discomfort,2),
             "coins": round(self.eco.coins), "streak": self.eco.streak,
             "streak_loss_if_stop": round(self.eco.stop_cost()),
             "watchers_now": self.soc.social_proof(),
             "comments_now": self.comments, "likes_now": self.likes,
             "status_rank": self.narr.status_rank,
             "info_gap": round(self.narr.info_gap,2),
             "attachment": round(self.narr.relationship,2),
             "control_left": round(self.ctrl.control,2),
             "habit_strength": round(self.time.habit_strength,2),
             "context": "night_idle"}
        o.update(self.serial.obs()); o.update(self.feed.obs())
        o.update(self.ad_gate())
        return o
    def step_episode(self, reward=9):
        self.neg.on_continue(); self.eco.on_episode(reward)
        self.narr.step("reversal", reward); self.serial.step()
        self.feed.watch_episode(); self.time.on_exposure(reward)
        self.ctrl.deplete(0.02)
        self.comments += self.rng.randint(0,50)
        self.likes += self.rng.randint(0,200)
        self.evo.update(self.feed.current if self.feed.current in
                        self.evo.variants else "reversal", 0.8)
    def dose_scale(self):
        return (1 + 0.3*self.serial.continue_boost()
                + 0.5*self.feed.novelty_bonus(self.feed.current)
                + 0.3*self.time.wanting_gain/3)
