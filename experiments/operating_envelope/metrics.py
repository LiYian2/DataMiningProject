"""Independent, label-free report clock plus explicit event evaluation.

No imports from the older experiment metric implementations. Time is a zero-based
1 Hz sample index. Event ends are exclusive; release times are inclusive indices.
"""
import numpy as np


def release_time(indices, cadence):
    if cadence < 1:
        raise ValueError('cadence must be positive')
    return (np.asarray(indices, dtype=np.int64) // cadence + 1) * cadence - 1


def event_result(scores, threshold, start, end, available_start, cadence):
    if not 0 <= start < end <= len(scores):
        raise ValueError('event must be a nonempty interval within the record')
    first_valid = max(start, available_start)
    valid = first_valid < end
    earliest = int(release_time(first_valid, cadence)) if valid else None
    hits = np.flatnonzero(scores[first_valid:end] > threshold) if valid else []
    hit = first_valid + int(hits[0]) if len(hits) else None
    report = int(release_time(hit, cadence)) if hit is not None else None
    return dict(duration=end-start, valid_points=max(0, end-first_valid),
                detected=hit is not None, first_hit=hit, first_report=report,
                event_coverage=len(hits)/(end-start),
                timely=report is not None and report < end,
                clock_possible=earliest is not None and earliest < end,
                earliest_report=earliest,
                report_delay=None if report is None else report-start,
                clock_delay=None if earliest is None else earliest-start,
                lateness=None if report is None else max(0, report-(end-1)))


def normal_burden(scores, threshold, available_start, cadence):
    """Point FPR, positive releases and held state have different denominators."""
    n = len(scores)
    if not 0 <= available_start < n or n % cadence:
        raise ValueError('require nonempty support and complete final release')
    indices = np.arange(available_start, n)
    alarm = scores[available_start:] > threshold
    q = release_time(indices, cadence)
    releases, inverse = np.unique(q, return_inverse=True)
    flags = np.zeros(len(releases), dtype=bool)
    np.logical_or.at(flags, inverse, alarm)
    # No backdating: the last message contributes only the last sample's state.
    state_lengths = np.diff(np.r_[releases, n])
    hours = len(indices)/3600
    episodes = int(np.sum(flags & ~np.r_[False, flags[:-1]]))
    return dict(points=len(indices), normal_hours=hours,
                point_fpr=float(alarm.mean()), positive_points=int(alarm.sum()),
                reports=len(releases), positive_reports=int(flags.sum()),
                positive_reports_per_hour=float(flags.sum()/hours),
                positive_report_fraction=float(flags.mean()),
                report_episodes=episodes, report_episodes_per_hour=episodes/hours,
                held_alarm_points=int(state_lengths[flags].sum()),
                held_alarm_fraction=float(state_lengths[flags].sum()/len(indices)))
