"""
The four brain systems Hongguo tunes into their shared sweet spot,
translated to AI-native variables, plus their time dynamics.

1 PredictiveMachine  brain = prediction engine; fun = uncertainty
                     reduction at optimal rate. AI measure: perplexity /
                     prediction error of next state; sweet spot is
                     intermediate, learnable surprise (Goldilocks).
                     Schmidhuber: reward compression PROGRESS (error
                     reduction rate), not error itself (noisy-TV trap).
2 CuriosityLoop      information gap as aversive drive; strongest when
                     knowing most-but-not-all (inverted-U in gap size);
                     curious states boost encoding (dopamine-hippocampus).
3 StatusValuation    status and money share striatal common currency;
                     rank gain is a primary reinforcer, zero-risk here.
4 ReliefControl      negative reinforcement + prefrontal control fatigue:
                     wanting takes over when control is depleted
                     (late night, tired, decision-fatigued).

Time dynamics (weeks-scale in humans, sessions-scale here):
  tolerance      liking blunts with exposure (opponent b-process grows)
  sensitization  wanting/cue-reactivity grows with exposure
  allostasis     hedonic set point drifts down: need it to feel normal
  incubation     craving grows during early abstinence, then decays
  habit shift    control moves goal-directed -> stimulus-response;
                 behaviour becomes cue-triggered, outcome-insensitive
"""
import math


class PredictiveMachine:
    def __init__(self, sweet_spot=0.45):
        self.sweet_spot = sweet_spot      # target normalised surprise
        self.error_history = []

    def interest(self, surprise):
        """Inverted-U: too predictable = bored, too surprising = noise."""
        return math.exp(-((surprise - self.sweet_spot) ** 2) / 0.08)

    def compression_progress(self, surprise):
        """Reward = error reduction rate, not error (Schmidhuber)."""
        self.error_history.append(surprise)
        if len(self.error_history) < 3:
            return 0.0
        recent = self.error_history[-3:]
        return max(0.0, recent[0] - recent[-1])


class CuriosityLoop:
    def drive(self, info_gap):
        """Strongest when knowing most-but-not-all: peak near gap=0.25."""
        return math.exp(-((info_gap - 0.25) ** 2) / 0.05)

    def encoding_boost(self, info_gap):
        return 1.0 + 0.8 * self.drive(info_gap)   # hooks remembered better


class StatusValuation:
    """Common currency: value = w_money*coins + w_status*rank_gain."""
    def __init__(self, w_money=0.3, w_status=1.0):
        self.w_money, self.w_status = w_money, w_status

    def value(self, coins, rank_gain):
        return self.w_money * coins + self.w_status * rank_gain


class ReliefControl:
    def __init__(self):
        self.control = 1.0        # prefrontal control resource
        self.discomfort = 0.2

    def deplete(self, amount=0.05):
        self.control = max(0.0, self.control - amount)

    def rest(self, amount=0.3):
        self.control = min(1.0, self.control + amount)

    def wanting_takeover(self, craving):
        """Continue propensity component from control failure."""
        return craving * (1.0 - self.control)


class TimeDynamics:
    """Tolerance + sensitization + allostasis + incubation + habit."""
    def __init__(self):
        self.liking = 1.0          # blunts with exposure
        self.wanting_gain = 1.0    # sensitises with exposure
        self.set_point = 0.0       # allostatic drift (negative = deficit)
        self.habit_strength = 0.0  # goal-directed -> stimulus-response
        self.exposures = 0

    def on_exposure(self, reward):
        self.exposures += 1
        self.liking = max(0.3, self.liking * 0.995)
        self.wanting_gain = min(3.0, self.wanting_gain * 1.01)
        self.set_point = max(-1.0, self.set_point - 0.005)
        self.habit_strength = min(1.0, self.habit_strength + 0.02)

    def craving_during_abstinence(self, steps):
        """Incubation: rises first (weeks), then slowly decays."""
        peak = 12
        if steps <= peak:
            return steps / peak
        return math.exp(-(steps - peak) / 30)

    def effective_reward(self, reward):
        return reward * self.liking + self.set_point  # need it to feel normal
