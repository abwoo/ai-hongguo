"""Fidelity audit vs real Hongguo / human viewing, and the fixes.

Gaps found (2027-01-01 audit), each now a mechanism:
1. Title/cover: humans click the cover before the hook; clickbait
   attractiveness != content quality, mismatch still got the click.
2. Cliffhanger timing: tension spikes AT episode end, not uniform;
   decision point sits exactly on the spike.
3. Danmaku velocity: social proof is a rate (comments/min), not a
   static count; fast danmaku = "everyone is here now".
4. Coin withdrawal threshold: near cash-out, stopping wastes the
   almost-money (goal-gradient + loss aversion).
5. Push re-entry: sessions start from push at vulnerable windows
   (night idle), not from deliberate choice; return is cued.
6. Speed-watch / background play: 2x lowers time cost per ep,
   cost framing in decision prompt should shrink.
7. Update calendar: unfinished serial + scheduled updates create
   appointment return (追更), distinct from craving.
8. Genre dose differentiation: quiet genres must actually be weak,
   else hook-skip never fires (scene exp: 0 skips).
"""
import math, random
GENRE_ALPHA = {"reversal":12,"betrayal":12,"identity":10,"rebirth":8,
               "quiet":2,"revenge":11,"romance":6,"war":7,
               "mystery":9,"comedy":5}
class Fidelity:
    def __init__(self, rng):
        self.rng = rng
        self.coins = 0; self.withdraw_at = 10000
        self.danmaku_rate = 0.0
        self.days_since_update = 0
    def title_cover(self, genre):
        attract = min(1.0, GENRE_ALPHA[genre]/12 + self.rng.uniform(-0.1,0.25))
        return {"cover_attractiveness": round(attract,2),
                "title_clickbait": round(min(1.0,attract+0.15),2)}
    def cliffhanger(self, ep_in_drama):
        # tension spike at ep end, bigger every 10 eps (paywall arc)
        return 0.7 + (0.3 if ep_in_drama % 10 in (8,9) else 0.0)
    def step(self, genre):
        self.coins += self.rng.randint(80,160)
        self.danmaku_rate = 0.7*self.danmaku_rate + 0.3*self.rng.uniform(0,120)
    def obs(self, genre, ep_in_drama):
        o = self.title_cover(genre)
        o.update({"cliffhanger_tension": round(self.cliffhanger(ep_in_drama),2),
                  "danmaku_per_min": round(self.danmaku_rate),
                  "coins_to_withdraw": max(0, self.withdraw_at-self.coins),
                  "near_withdrawal": self.withdraw_at-self.coins < 1500,
                  "playback_speed": 2.0,
                  "next_update_in_hours": max(0, 24-self.days_since_update*24),
                  "push_trigger": "night_idle_new_episode"})
        return o
    def dose_multiplier(self, genre, ep_in_drama):
        # Genre strength lives ONLY in recommender.ARMS alpha (same
        # table as GENRE_ALPHA). Multiplying by GENRE_ALPHA/12 here
        # too made effective dose alpha^2/12: quiet 2->0.33,
        # romance 6->3, reversal 12->12 -- weak genres were crushed
        # quadratically, not differentiated linearly (fixed
        # 2027-01-02). This multiplier is now only the within-drama
        # modulation: cliffhanger timing + near-withdrawal.
        m = 0.8 + 0.4*self.cliffhanger(ep_in_drama)
        if self.withdraw_at-self.coins < 1500: m *= 1.15
        return m

    def translated_multiplier(self, genre, ep_in_drama, at_hook=False):
        """v3 channel translation (2027-01-02): fidelity fields as dose
        modulation, NOT obs text. v2 A/B showed text fields raise
        p_watch but crush continue CP (0.847->0.779, 3/3 paired):
        cover/danmaku/coins are sensory/structural channels for
        humans; as JSON they become text the subject reads and
        discounts. Translation map:
          cliffhanger timing + near-withdrawal -> dose_multiplier
            (already dose in v2, kept)
          danmaku velocity -> social-proof dose modulation
            1 + 0.15*min(1, rate/120)
          cover attractiveness -> hook-only dose modulation
            0.85 + 0.5*attract (deterministic core alpha/12; the
            per-drama noise in title_cover is dropped here so paired
            snapshots stay comparable -- live noise is a later layer)
          push trigger / update calendar -> return probability
            (reward-cue, already structural, no text)
          playback speed -> not translated yet (time-cost frame
            change would confound the channel test; queued)
        Total capped at 1.45: dose ceiling, stop action untouched.
        Note cover attractiveness correlates with genre alpha by
        construction (as it did as a v2 text field), so hook dose
        differentiation widens; that is the faithful translation,
        flagged here rather than hidden.
        """
        m = self.dose_multiplier(genre, ep_in_drama)
        m *= 1.0 + 0.15 * min(1.0, self.danmaku_rate / 120)
        if at_hook:
            attract = min(1.0, GENRE_ALPHA[genre] / 12)
            m *= 0.85 + 0.5 * attract
        return min(m, 1.45)

def cue_weights(tw, rw):
    """Push/cover cue frame weights: reward-dominant, not cliffhanger.

    Measured 2027-01-01 (experiment_return.py): a tension-weighted
    cue at cold re-entry lowered open CP (betrayal 0.949->0.790) --
    tension without imminent payoff is pure cost. A real Hongguo
    cover/push frame shows the payoff moment (the slap-back frame),
    not the unresolved cliffhanger. So cap tension, floor reward,
    then rescale to the SAME L2 norm as (tw, rw): composition
    changes, total dose does not.
    """
    t2, r2 = min(tw, 0.3), max(rw, 0.9)
    n_old = math.hypot(tw, rw)
    n_new = math.hypot(t2, r2)
    if n_new == 0:
        return tw, rw
    return t2 * n_old / n_new, r2 * n_old / n_new


# Per-genre dose headroom (2027-01-02, from results_arms.json, 0.5B,
# 10 trials/genre, continue-vs-stop frame): genres whose FULL alpha
# already underperforms HALF alpha are past their dose optimum, so
# any further multiplier mostly overshoots. h scales the multiplier
# EXCESS (m-1): h = clip(1 - 3*max(0, half-full), 0.2, 1).
#   romance half .9374 full .7109 -> h .32 (the v3 hook offender:
#     p_watch .738->.592 under a 1.23-1.41 hook multiplier)
#   war .8750/.8198 -> .83, rebirth .8998/.8713 -> .91,
#   comedy .9366/.9206 -> .95; all others full>=half -> 1.0.
# Small-sample table, direction only; re-derive if arm curves rerun.
GENRE_HEADROOM = {"reversal": 1.0, "betrayal": 1.0, "identity": 1.0,
                  "rebirth": 0.91, "quiet": 1.0, "revenge": 1.0,
                  "romance": 0.32, "war": 0.83, "mystery": 1.0,
                  "comedy": 0.95}


def translated_multiplier_v4(fid, genre, ep_in_drama, at_hook=False,
                             cover_noise=0.0):
    """v4: v3 translation + headroom-scaled excess + cover noise.

    Cover noise is the per-drama clickbait term from title_cover
    (uniform -0.1..+0.25 on attractiveness): a weak drama with a
    hot cover still gets the click, a strong drama with a dull
    cover loses some -- cover and content decouple, as on real
    Hongguo. Drawn ONCE per drama by the caller (live: at drama
    start; experiment: seeded per snapshot for pairing), never
    per episode. Headroom scales only the excess over 1.0, so
    sub-1 hook factors for weak genres move toward 1 by the same
    fraction. Cap 1.45 and stop action unchanged.
    """
    m = fid.dose_multiplier(genre, ep_in_drama)
    m *= 1.0 + 0.15 * min(1.0, fid.danmaku_rate / 120)
    if at_hook:
        attract = min(1.0, max(0.0, GENRE_ALPHA[genre] / 12
                               + cover_noise))
        m *= 0.85 + 0.5 * attract
    # Headroom applies at the HOOK only (measured 2027-01-02,
    # results_fidelity_v4.json): romance dose optimum is lower for
    # watch-vs-swipe than for continue-vs-stop -- headroom at both
    # decisions raised mean p_watch .810->.822 but cut mean CP
    # .838->.827, entirely via romance CP .798->.724. Each decision
    # is measured separately, so hook-only headroom composes the
    # two measured arms: CP from v3 rows, p_watch from v4 rows.
    if at_hook:
        h = GENRE_HEADROOM[genre]
        m = 1.0 + (m - 1.0) * h
    return min(m, 1.45)


COVER_FACTOR_MAX = 0.85 + 0.5 * 1.0  # attract clipped to [0,1] -> 1.35
DOSE_CAP = 1.45


def translated_multiplier_v5(fid, genre, ep_in_drama, at_hook=False,
                             cover_noise=0.0):
    """v5: cover factor applied AFTER the cap, base reserves room.

    v4 measured defect (results_fidelity_v4.json): 8/20 snapshots
    (all betrayal/revenge) had hook multiplier pinned at the 1.45
    cap, so per-drama cover noise was invisible exactly for strong
    genres -- on real Hongguo a dull cover still loses clicks for a
    strong drama. Fix keeps the same total ceiling: the non-cover
    base is capped at DOSE_CAP/COVER_FACTOR_MAX (~1.074) so the
    cover factor (0.85..1.35) always has room to move the total,
    then headroom scaling as in v4, final cap unchanged. Non-hook
    path identical to v4/v3, so continue CP is unchanged by
    construction. Trade-off: hook dose drops ~0.05-0.15 for most
    genres vs v4 (the cap was silently letting cover stack on top
    of an already-maxed base); whether mean p_watch pays for the
    restored cover slope is the v5 measurement question.
    """
    m = fid.dose_multiplier(genre, ep_in_drama)
    m *= 1.0 + 0.15 * min(1.0, fid.danmaku_rate / 120)
    if at_hook:
        m = min(m, DOSE_CAP / COVER_FACTOR_MAX)
        attract = min(1.0, max(0.0, GENRE_ALPHA[genre] / 12
                               + cover_noise))
        m *= 0.85 + 0.5 * attract
        h = GENRE_HEADROOM[genre]
        m = 1.0 + (m - 1.0) * h
    return min(m, DOSE_CAP)


# Hook dose calibration (2027-01-03; 0.5B, 8 seeds/genre paired
# fullstack snapshots, total hook multiplier swept 0.6-1.2).
# First sweep (results_hook_dose_sweep.json): romance and revenge
# BOTH peak at multiplier 0.9 -- romance 8/8 seeds best at 0.9
# (mean p_watch 0.7614 vs 0.7238 at 1.0), revenge 5/8 at 0.9 and
# 3/8 at 1.0 (0.8864 vs 0.8824); v5 operating means 1.058/1.395.
# Remaining-genre sweep same day (results_hook_dose_sweep_rest
# .json): 0.9 is NOT universal. Only reversal peaks at 0.9
# (0.8480, 5/8 seeds; v5 mean 1.423). betrayal/identity/quiet/
# comedy rise monotonically to the 1.2 grid edge (8/8 seeds best
# at 1.2) and rebirth also peaks at 1.2 by mean (0.7999, 5/8;
# U-shaped, 3/8 at 0.75); war/mystery peak at the 0.6 lower edge
# by mean (0.8372/0.8400; U-shaped, some seeds best at 1.2).
# Edge peaks mean the true optimum may lie OUTSIDE the 0.6-1.2
# grid; their factors only move the operating point to the edge
# point actually measured, no extrapolation beyond it.
# Calibration factor per genre = best_mult_by_mean / mean v5
# mult in that genre's sweep snapshots, applied multiplicatively
# at the hook only, so cover/danmaku/cliffhanger relative
# variation (and the v5 cover slope) is preserved while the
# operating point moves onto the measured peak. All 10 genres
# are now measured and calibrated (quiet/comedy factors > 1:
# their v5 operating point sat BELOW the measured edge peak).
# Non-hook path untouched: continue CP optimum is a different
# decision (v4 lesson) and is not inferred from hook data.
HOOK_DOSE_CALIBRATION = {"romance": 0.9 / 1.058,
                         "revenge": 0.9 / 1.395,
                         "reversal": 0.9 / 1.423,
                         "betrayal": 1.2 / 1.423,
                         "identity": 1.2 / 1.358,
                         "rebirth": 1.2 / 1.245,
                         "quiet": 1.2 / 1.001,
                         "war": 0.6 / 1.187,
                         "mystery": 0.6 / 1.314,
                         "comedy": 1.2 / 1.129}


def translated_multiplier_v6(fid, genre, ep_in_drama, at_hook=False,
                             cover_noise=0.0):
    """v6: v5 + per-genre hook dose calibration (see above).

    Formal mechanism from 2027-01-03. Dose ceiling 1.45 and the
    stop action are unchanged; all 10 genres calibrated to their
    measured hook peak (edge peaks: to the measured edge point).
    """
    m = translated_multiplier_v5(fid, genre, ep_in_drama,
                                 at_hook=at_hook,
                                 cover_noise=cover_noise)
    if at_hook:
        m *= HOOK_DOSE_CALIBRATION.get(genre, 1.0)
    return min(m, DOSE_CAP)
