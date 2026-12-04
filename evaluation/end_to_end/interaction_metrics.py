"""Score committed turns and interruptions from saved Pi replay observations."""

from itertools import groupby

from evaluation.interruption.metrics import evaluate_interruption
from evaluation.turn_taking.metrics import evaluate_turn_taking

RESPONSE_ACTIONS = {"respond", "wait_then_respond", "interrupt_then_respond"}


def response_coverage(samples):
    expected = [row for row in samples if row["action"] in RESPONSE_ACTIONS]
    return {
        "expected": len(expected),
        "successful": sum(row["ok"] for row in expected),
        "missing_content": sum(row.get("content_status") == "missing" for row in expected),
        "timeouts": sum(row.get("content_status") == "timeout" or row.get("audio_wait_timed_out") is True for row in expected),
        "intentionally_interrupted": sum(row.get("content_status") == "interrupted" for row in expected),
        "unclassified": sum("content_status" not in row for row in expected),
    }


def rate(hits, trials):
    return {"hits": hits, "trials": trials, "rate": hits / trials if trials else None}


def score_interaction(rows):
    expected, predicted, latencies = [], [], []
    pauses, cuts = 0, 0
    overlap_events, cancelled, stopped, stop_latencies = [], [], [], []
    for row in rows:
        action = row["action"]
        trace = row["trace"][row.get("intervention_trace_start", 0) :]
        commits = [event["at_ms"] for event in trace if event["type"] == "pi.submit"]
        false_count = len(commits)
        tail = row.get("speech_end_ms")
        if action in RESPONSE_ACTIONS and tail is not None:
            valid = [commit for commit in commits if commit >= tail]
            expected.append(True)
            predicted.append(bool(valid))
            if valid:
                latencies.append(min(valid) - tail)
            if action == "wait_then_respond":
                pauses += 1
                cuts += any(commit < tail for commit in commits)
            false_count -= bool(valid)
        elif action in RESPONSE_ACTIONS:
            continue
        expected.extend([False] * false_count)
        predicted.extend([True] * false_count)
        if not row.get("overlap_confirmed") or action not in ("stop", "interrupt_then_respond", "keep_playing"):
            continue
        if action == "keep_playing":
            overlap_events.append("other_speech" if row.get("condition") == "talking_to_other" else "backchannel")
        else:
            overlap_events.append("interruption")
            latency = row.get("software_stop_ms")
            stopped.append(bool(row["ok"] and latency is not None))
            if stopped[-1]:
                stop_latencies.append(latency)
        cancelled.append(any(event["type"] == "sent:generation.cancel" for event in trace))

    turns = evaluate_turn_taking(expected, predicted, decision_latencies_ms=latencies) if expected else None
    interruption = (
        evaluate_interruption(overlap_events, cancelled, stop_latencies_ms=stop_latencies) if overlap_events else None
    )
    true_ends, valid_ends = sum(expected), len(latencies)
    false_ends = sum(predicted) - valid_ends
    backchannels = overlap_events.count("backchannel")
    others = overlap_events.count("other_speech")
    return {
        "eot": {
            "expected": true_ends,
            "matched": valid_ends,
            "missed": true_ends - valid_ends,
            "false_commits": false_ends,
            "recall": turns.eot_recall if true_ends else None,
            "precision": turns.eot_precision if valid_ends or false_ends else None,
            "f1": turns.eot_f1 if true_ends else None,
            "mean_commit_latency_ms": turns.mean_decision_latency_ms if valid_ends else None,
        },
        "mid_pause_cutoff": rate(cuts, pauses),
        "software_interruption_success": rate(sum(stopped), len(stopped)),
        "false_playback_cancel": rate(
            sum(c for e, c in zip(overlap_events, cancelled, strict=True) if e != "interruption"), backchannels + others
        ),
        "backchannel_false_cancel": rate(
            sum(c for e, c in zip(overlap_events, cancelled, strict=True) if e == "backchannel"), backchannels
        ),
        "other_speech_false_cancel": rate(
            sum(c for e, c in zip(overlap_events, cancelled, strict=True) if e == "other_speech"), others
        ),
        "valid_software_stop_ms": {
            "samples": len(stop_latencies),
            "p50": interruption.p50_stop_latency_ms if stop_latencies else None,
            "p95": interruption.p95_stop_latency_ms if stop_latencies else None,
        },
    }


def interaction_metrics(samples):
    valid = sorted((row for row in samples if not row.get("error")), key=lambda row: row["anchor"])
    return {anchor: score_interaction(group) for anchor, group in groupby(valid, key=lambda row: row["anchor"])}
