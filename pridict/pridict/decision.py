"""Turn model outputs into a BUY / HOLD / SELL decision."""
from __future__ import annotations

from . import config


def decide(prob_up: float, expected_return: float) -> dict:
    """
    BUY  : P(up) >= BUY_THRESHOLD  and expected 5-day return > 0
    SELL : P(up) <= SELL_THRESHOLD and expected 5-day return < 0
    HOLD : everything else (including when the two models disagree)

    `confidence` is the probability assigned to the predicted direction
    (50% = coin flip). `strength` is a coarse label for the size of the edge.
    """
    if prob_up >= config.BUY_THRESHOLD and expected_return > 0:
        action = "BUY"
    elif prob_up <= config.SELL_THRESHOLD and expected_return < 0:
        action = "SELL"
    else:
        action = "HOLD"

    direction_prob = prob_up if prob_up >= 0.5 else 1 - prob_up
    edge = abs(prob_up - 0.5)
    if action == "HOLD":
        strength = "no clear edge"
    elif edge >= 0.10:
        strength = "strong"
    elif edge >= 0.07:
        strength = "moderate"
    else:
        strength = "weak"

    return {
        "action": action,
        "strength": strength,
        "prob_up": round(prob_up, 4),
        "prob_down": round(1 - prob_up, 4),
        "confidence": round(direction_prob, 4),
        "thresholds": {"buy": config.BUY_THRESHOLD, "sell": config.SELL_THRESHOLD},
    }
