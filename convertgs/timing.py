"""Time-only search for an optimizer horizon. No images, model scores or CUDA imports.

Each callback starts from an unchanged J6. Only the elapsed time can affect
the number of updates. The caller chooses how to keep a snapshot of the output.
"""
import math

PILOT_STEPS = (96, 640)


def median_index(rows):
    """Return the actual run at the median duration, breaking ties by run order."""
    if not rows or len(rows) % 2 == 0:
        raise ValueError("Use a positive odd repeat count")
    if not all(math.isfinite(row["seconds"]) and row["seconds"] > 0 for row in rows):
        raise ValueError("Durations must be positive and finite")
    order = sorted(range(len(rows)), key=lambda j: rows[j]["seconds"])
    return order[len(rows) // 2]


def initial_guess(target, pilots):
    if not math.isfinite(target) or target <= 0:
        raise ValueError("Expected a positive time in seconds")
    if tuple(row["steps"] for row in pilots) != PILOT_STEPS:
        raise ValueError("Need two pilot runs of 96 and 640 steps")
    first, second = pilots
    low, high = first["seconds"], second["seconds"]
    if not (0 < low < math.inf and 0 < high < math.inf):
        raise ValueError("Invalid pilot measurements")
    # The low bound avoids an implausibly large first horizon on noisy hosts.
    slope = max(0.5 * high / second["steps"], (high - low) / (second["steps"] - first["steps"]))
    fixed = min(0.2 * target, 0.5, max(0., low - first["steps"] * slope))
    return max(1, round((target - fixed) / slope)), fixed


def match(target, run_group, pilots, tolerance=0.01, limit=4):
    """At most four complete attempts. Each restarts the cosine schedule.

    The returned snapshot is from the median-time run of the closest attempt.
    A miss remains a miss in the report; it is never presented as a tie.
    """
    if not (0 < tolerance < 1 and limit >= 1):
        raise ValueError("Invalid matching tolerance or limit")
    steps, fixed = initial_guess(target, pilots)
    history = []
    best_error = math.inf
    for i in range(limit):
        group, snapshot = run_group(steps)
        if group["steps"] != steps or group["index"] != median_index(group["runs"]):
            raise ValueError("Invalid restart or median selection")
        actual = group["runs"][group["index"]]["seconds"]
        if actual != group["seconds"] or any(row["steps"] != steps for row in group["runs"]):
            raise ValueError("Inconsistent timing measurements")
        gap = (actual - target) / target
        history.append(dict(group, relative_error=gap))
        if abs(gap) < best_error:
            best_error, selected, chosen = abs(gap), i, snapshot
        del snapshot
        if best_error <= tolerance:
            break
        overhead = min(0.8 * actual, fixed)
        steps = max(1, round(steps * (target - overhead) / (actual - overhead)))

    best = history[selected]
    all_compute = sum(r["seconds"] for r in pilots)
    all_compute += sum(r["seconds"] for group in history for r in group["runs"])
    return dict(target_s=target, pilots=pilots, attempts=history, selected_index=selected,
                matched=best_error <= tolerance, tolerance=tolerance, steps=best["steps"],
                compute_s=best["seconds"], relative_error=best["relative_error"],
                search_compute_s=all_compute, other_compute_s=all_compute - best["seconds"]), chosen
