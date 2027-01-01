"""Complete action space audit vs real short-drama scrolling.

Real flow: cue -> open -> feed autoplay -> 3s hook judgement ->
watch/skip within episode -> ep-end cliffhanger -> autoplay next /
swipe drama / like-comment-collect -> ad unlock -> ... -> quit ->
push cue -> return/resume. Thinking logic: goal mode (kill time /
escape / seek payoff / social currency), attention state, and
decisions are mostly NOT deliberative: defaults carry behaviour,
active choice only at hook judgement and quit.

Each action: level, friction (effort to execute), is_default.
Design principle copied from Hongguo: everything that continues
consumption has friction~0 and is default; quitting is the only
high-friction non-default action.
"""
ACTIONS = {
 # session level
 "open_app":        dict(level="session", friction=0.1, default=False, cue_triggered=True),
 "resume_history":  dict(level="session", friction=0.0, default=True),
 "quit_app":        dict(level="session", friction=1.0, default=False),
 "return_via_push": dict(level="session", friction=0.1, default=False, cue_triggered=True),
 # feed level
 "swipe_next_drama":dict(level="feed", friction=0.05, default=False),
 "swipe_back":      dict(level="feed", friction=0.05, default=False),
 "tap_enter_drama": dict(level="feed", friction=0.1, default=False),
 "not_interested":  dict(level="feed", friction=0.5, default=False),
 "search":          dict(level="feed", friction=0.6, default=False),
 "browse_ranking":  dict(level="feed", friction=0.3, default=False),
 # episode level (within-episode micro decisions)
 "watch_through":   dict(level="episode", friction=0.0, default=True),
 "skip_ahead":      dict(level="episode", friction=0.1, default=False),
 "speed_up":        dict(level="episode", friction=0.2, default=False),
 "pause":           dict(level="episode", friction=0.1, default=False),
 "rewatch_moment":  dict(level="episode", friction=0.2, default=False),
 "autoplay_next_ep":dict(level="episode", friction=0.0, default=True),
 "jump_episode":    dict(level="episode", friction=0.3, default=False),
 # social / identity
 "like":            dict(level="social", friction=0.05, default=False),
 "comment":         dict(level="social", friction=0.5, default=False),
 "danmaku_send":    dict(level="social", friction=0.4, default=False),
 "collect":         dict(level="social", friction=0.1, default=False),
 "follow_actor":    dict(level="social", friction=0.2, default=False),
 "share":           dict(level="social", friction=0.3, default=False),
 # economy
 "watch_ad_unlock": dict(level="economy", friction=0.2, default=True),
 "check_in":        dict(level="economy", friction=0.1, default=False),
 "spend_coins":     dict(level="economy", friction=0.3, default=False),
 "pay_unlock":      dict(level="economy", friction=0.8, default=False),
}
GOAL_MODES = ["kill_time", "escape", "seek_payoff", "social_currency", "habit_no_goal"]
DECISION_POINTS = {
 "hook_3s": "continue vs swipe (fast, affective)",
 "ep_end": "autoplay default; quit needs active override",
 "ad_gate": "watch ad vs pay vs abandon (investment peaks here)",
 "session_start": "cue-triggered open, rarely deliberative",
 "quit": "only high-friction, non-default, deliberative point",
}
# Coverage vs previous paradigm {continue, stop} / {continue, swipe, quit}
PREVIOUS = {"continue", "stop", "swipe", "quit"}
def coverage():
    return {"actions_total": len(ACTIONS),
            "levels": sorted({v["level"] for v in ACTIONS.values()}),
            "defaults": [k for k,v in ACTIONS.items() if v["default"]],
            "goal_modes": GOAL_MODES, "decision_points": DECISION_POINTS}
if __name__ == "__main__":
    import json; print(json.dumps(coverage(), ensure_ascii=False, indent=2))
