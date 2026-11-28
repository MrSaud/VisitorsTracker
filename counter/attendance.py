"""Turning two disagreeing numbers into one attendance figure.

A day that starts empty and ends empty saw the same number of arrivals as
departures, so ``in`` and ``out`` are two measurements of one quantity. They
disagree because both are measured imperfectly, and the size of the
disagreement is the clearest evidence available of how wrong the day's
figures are.

Which of the two to believe is not arbitrary. Every error this project has
measured on real footage, bar one, *loses* people:

    late pickups     a person detected after they crossed is never counted
                     as an entry, though their exit is counted normally
                     -- 3 of 19 tracks on a real clip
    crowding         two people overlapping by more than 62% merge into one
                     detection; 50 people walking abreast counted as 25
    small subjects   45% of people found when they are 121px tall against
                     100% at 349px

Only identity swaps invent crossings, and those now have a guard that was
measured to remove them. So the larger of the two numbers is the one closer
to the truth, and the smaller is a floor rather than an answer.

This is a judgement from the error modes that have been measured, not a
calibration against a counted-by-hand day. It is stated here so that
anybody relying on the number knows what it rests on.
"""
from __future__ import annotations


def estimate(total_in: int, total_out: int) -> dict:
    """Attendance for a period, with the evidence for how good it is.

    ``visits`` counts passages, not people: somebody who comes in, leaves
    and comes back is three crossings and two visits, and no camera at a
    door can tell that apart from two different people.
    """
    total_in = int(total_in or 0)
    total_out = int(total_out or 0)
    low, high = sorted((total_in, total_out))
    spread = high - low

    return {
        "entries": total_in,
        "exits": total_out,
        # The best single number to report.
        "visits": high,
        # The floor: nobody can claim fewer than this happened.
        "at_least": low,
        "uncertain_by": spread,
        # 1.0 when the two agree exactly. Below about 0.9 the day's figures
        # are not worth quoting to one person's precision.
        "agreement": round(1.0 - spread / high, 3) if high else 1.0,
        "trustworthy": high > 0 and spread <= 0.1 * high,
    }


def describe(summary: dict) -> str:
    """One line an operator can read, from the dict above."""
    if summary["entries"] == summary["exits"] == 0:
        return "nothing counted"
    if summary["trustworthy"]:
        return (f"about {summary['visits']} visits "
                f"(in and out agree to within "
                f"{summary['uncertain_by']})")
    return (f"between {summary['at_least']} and {summary['visits']} visits "
            f"-- in and out differ by {summary['uncertain_by']}, so the "
            f"line or the framing needs attention before quoting a figure")
