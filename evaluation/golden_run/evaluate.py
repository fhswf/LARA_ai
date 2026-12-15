"""Automatic evaluation of a completed golden-run session.

The evaluator is deliberately pure: it compares the labelled dataset with a
snapshot exported by the live runner and never mutates either input. The
snapshot contains all persisted messages (including spam and failed rows), the
cluster/summary rows, the visible dashboard ids, votes, batch durations, and
runner errors.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from evaluation.golden_run.latency import summarize_message_latencies
from evaluation.threshold_calibration.scripts.calib_common import (
    cluster_metrics,
    pairwise_metrics,
)

FALLBACK_SUMMARY = "Zusammenfassung nicht verfügbar"
STRICT_MAX_WORDS = 30
TOLERANCE_MAX_WORDS = 33
MIN_ACCEPTABLE_ARI = 0.5
MIN_ACCEPTABLE_PAIRWISE_F1 = 0.9
COVERAGE_METHOD = "content-tokens-v2"

GERMAN_STOPWORDS = frozenset(
    """
    aber alle allem allen aller alles als also am an ander andere anderem anderen
    anderer anderes auch auf aus bei beim bin bis bist da damit dann der den des
    dem die das dass demjenigen denjenigen derjenigen derselbe derselben denselben
    desselben dich dir du dies diese diesem diesen dieser dieses doch dort durch
    ein eine einem einen einer eines einig einige einigem einigen einiger einiges
    einmal er es etwas euer eure eurem euren eurer eures für gegen gewesen hab
    habe haben hat hatte hatten hier hin hinter ich im in indem ins ist jede jedem
    jeden jeder jedes jene jenem jenen jener jenes jetzt kann kannst können könnt
    könnte könnten machen man manche manchem manchen mancher manches mein meine
    meinem meinen meiner meines mit muss musst müssen müsst nach nicht nichts noch
    nun nur ob oder ohne sehr sein seine seinem seinen seiner seines selbst sich
    sie sind so solche solchem solchen solcher solches soll sollen sollte sollten
    sondern sonst über um und uns unsere unserem unseren unserer unseres unter
    viel vom von vor während war waren warst was weg weil weiter welche welchem
    welchen welcher welches wenn werde werden wie wieder will wir wird wirst wo
    wollen wollt wollte wollten würde würden zu zum zur zwar zwischen
    """.split()
)


def _normalize_token(token: str) -> str:
    return token.casefold().replace("ß", "ss")


def _tokens_match(left: str, right: str) -> bool:
    if left == right:
        return True
    shorter, longer = sorted((left, right), key=len)
    if len(shorter) < 5:
        return False
    if longer.startswith(shorter):
        return True
    return len(shorter) >= 6 and shorter in longer


def _legacy_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[0-9a-zäöüß]+", text.casefold())
        if len(token) >= 3
    }


def _legacy_key_point_covered(key_point: str, summary: str) -> bool:
    summary_tokens = _legacy_tokens(summary)
    point_tokens = _legacy_tokens(key_point)
    if not point_tokens:
        return key_point.casefold().strip() in summary.casefold()
    return bool(point_tokens & summary_tokens)


def _safe_div(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _count_words(text: str) -> int:
    return len(text.split())


def _tokens(text: str) -> set[str]:
    return {
        _normalize_token(token)
        for token in re.findall(r"[0-9a-zäöüß]+", text.casefold())
        if len(token) >= 3 and _normalize_token(token) not in GERMAN_STOPWORDS
    }


def _key_point_evidence(key_point: str, summary: str) -> dict:
    summary_tokens = _tokens(summary)
    point_tokens = sorted(_tokens(key_point))
    if not point_tokens:
        covered = key_point.casefold().strip() in summary.casefold()
        return {
            "key_point": key_point,
            "covered": covered,
            "matched_tokens": [],
            "missing_tokens": [],
            "required_matches": 0,
        }

    matched = [
        token
        for token in point_tokens
        if any(_tokens_match(token, candidate) for candidate in summary_tokens)
    ]
    missing = [token for token in point_tokens if token not in matched]
    required = len(point_tokens) if len(point_tokens) <= 2 else (len(point_tokens) + 1) // 2
    return {
        "key_point": key_point,
        "covered": len(matched) >= required,
        "matched_tokens": matched,
        "missing_tokens": missing,
        "required_matches": required,
    }


def _key_point_covered(key_point: str, summary: str) -> bool:
    return bool(_key_point_evidence(key_point, summary)["covered"])


def _weighted_purity(groups: dict[int, list[Any]]) -> float | None:
    total = 0
    correct = 0
    for labels in groups.values():
        if not labels:
            continue
        total += len(labels)
        correct += max(Counter(labels).values())
    return _safe_div(correct, total)


def _classification_metrics(
    dataset_messages: list[dict],
    db_by_dataset_id: dict[str, dict],
    visible_ids: set[int],
) -> dict:
    tp = fp = tn = fn = 0
    false_positives: list[str] = []
    false_negatives: list[str] = []
    legitimate = [message for message in dataset_messages if not message.get("is_spam")]
    spam = [message for message in dataset_messages if message.get("is_spam")]

    for message in dataset_messages:
        dataset_id = message["id"]
        db = db_by_dataset_id.get(dataset_id)
        predicted_spam = bool(db and db.get("is_spam"))
        if message.get("is_spam"):
            if predicted_spam:
                tp += 1
            else:
                fn += 1
                false_negatives.append(dataset_id)
        else:
            if predicted_spam:
                fp += 1
                false_positives.append(dataset_id)
            else:
                tn += 1

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    if precision is None or recall is None or precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    legitimate_correct = 0
    type_mismatches: list[dict] = []
    for message in legitimate:
        db = db_by_dataset_id.get(message["id"])
        if db and db.get("processed") and db.get("type") == message.get("type"):
            legitimate_correct += 1
        elif db and db.get("processed") and not db.get("is_spam"):
            type_mismatches.append(
                {
                    "dataset_id": message["id"],
                    "db_id": db.get("db_id"),
                    "expected": message.get("type"),
                    "predicted": db.get("type"),
                    "visible": db.get("db_id") in visible_ids,
                }
            )

    visible_legitimate = [
        message
        for message in legitimate
        if (db := db_by_dataset_id.get(message["id"])) is not None
        and db.get("db_id") in visible_ids
    ]
    visible_correct = sum(
        1
        for message in visible_legitimate
        if db_by_dataset_id[message["id"]].get("type") == message.get("type")
    )

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "type_accuracy_legit": _safe_div(legitimate_correct, len(legitimate)),
        "type_accuracy_visible": _safe_div(visible_correct, len(visible_legitimate)),
        "type_mismatches": type_mismatches,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "legitimate_count": len(legitimate),
        "spam_count": len(spam),
    }


def _clustering_metrics(
    dataset_messages: list[dict],
    db_by_dataset_id: dict[str, dict],
    visible_ids: set[int],
    cluster_row_ids: set[int],
) -> tuple[dict, list[dict]]:
    evaluated: list[dict] = []
    for message in dataset_messages:
        if message.get("is_spam"):
            continue
        db = db_by_dataset_id.get(message["id"])
        if db is None or db.get("db_id") not in visible_ids:
            continue
        if db.get("is_spam") or db.get("type") == "Unklassifiziert":
            continue
        evaluated.append({"dataset": message, "db": db})

    ids = [entry["dataset"]["id"] for entry in evaluated]
    true_topics = [int(entry["dataset"]["topic_id"]) for entry in evaluated]
    true_types = [entry["dataset"]["type"] for entry in evaluated]
    cluster_of: dict[str, int] = {}
    for index, entry in enumerate(evaluated):
        cluster_id = entry["db"].get("cluster_id")
        cluster_of[entry["dataset"]["id"]] = (
            int(cluster_id) if cluster_id is not None else -(index + 1)
        )
    predicted_labels = [cluster_of[message_id] for message_id in ids]

    if len(ids) >= 2:
        quality = cluster_metrics(true_topics, predicted_labels)
    else:
        quality = {"ari": None, "nmi": None, "ami": None}

    pairwise = pairwise_metrics(ids, true_topics, true_types, cluster_of)

    clustered = [
        entry for entry in evaluated if entry["db"].get("cluster_id") is not None
    ]
    cluster_groups: dict[int, list[int]] = defaultdict(list)
    type_groups: dict[int, list[str]] = defaultdict(list)
    members_by_cluster: dict[int, list[dict]] = defaultdict(list)
    clusters_by_topic: dict[int, set[int]] = defaultdict(set)
    for entry in clustered:
        cluster_id = int(entry["db"]["cluster_id"])
        topic_id = int(entry["dataset"]["topic_id"])
        cluster_groups[cluster_id].append(topic_id)
        type_groups[cluster_id].append(entry["dataset"]["type"])
        members_by_cluster[cluster_id].append(entry)
        clusters_by_topic[topic_id].add(cluster_id)

    cluster_count = len(cluster_groups)
    singleton_cluster_ids = sorted(
        cluster_id
        for cluster_id, members in cluster_groups.items()
        if len(members) == 1
    )
    singleton_clusters = len(singleton_cluster_ids)
    true_topic_count = len(set(true_topics))
    covered_topics = {int(entry["dataset"]["topic_id"]) for entry in clustered}
    unclustered = [
        entry["dataset"]["id"]
        for entry in evaluated
        if entry["db"].get("cluster_id") is None
    ]
    missing_cluster_rows = sorted(
        cluster_id
        for cluster_id in cluster_groups
        if cluster_id not in cluster_row_ids
    )

    split_topics = []
    for topic_id, cluster_ids in sorted(clusters_by_topic.items()):
        if len(cluster_ids) <= 1:
            continue
        split_topics.append(
            {
                "topic_id": topic_id,
                "cluster_ids": sorted(cluster_ids),
                "clusters": [
                    {
                        "cluster_id": cluster_id,
                        "size": sum(
                            1
                            for entry in members_by_cluster[cluster_id]
                            if int(entry["dataset"]["topic_id"]) == topic_id
                        ),
                    }
                    for cluster_id in sorted(cluster_ids)
                ],
            }
        )

    merged_clusters = []
    for cluster_id, members in sorted(members_by_cluster.items()):
        topic_counts = Counter(
            int(entry["dataset"]["topic_id"]) for entry in members
        )
        if len(topic_counts) <= 1:
            continue
        type_counts = Counter(entry["dataset"]["type"] for entry in members)
        merged_clusters.append(
            {
                "cluster_id": cluster_id,
                "size": len(members),
                "topic_ids": sorted(topic_counts),
                "topics": {
                    str(topic_id): count
                    for topic_id, count in sorted(topic_counts.items())
                },
                "types": dict(sorted(type_counts.items())),
                "purity": max(topic_counts.values()) / len(members),
                "member_ids": [entry["dataset"]["id"] for entry in members],
            }
        )

    return (
        {
            "evaluated_messages": len(evaluated),
            "clustered_messages": len(clustered),
            "cluster_count": cluster_count,
            "true_topic_count": true_topic_count,
            "cluster_count_delta": cluster_count - true_topic_count,
            "ari": quality["ari"],
            "nmi": quality["nmi"],
            "ami": quality["ami"],
            "purity": _weighted_purity(cluster_groups),
            "type_purity": _weighted_purity(type_groups),
            "topic_coverage": _safe_div(len(covered_topics), true_topic_count),
            "singleton_clusters": singleton_clusters,
            "singleton_cluster_ids": singleton_cluster_ids,
            "singleton_rate": _safe_div(singleton_clusters, cluster_count),
            "mean_cluster_size": _safe_div(len(clustered), cluster_count),
            "cluster_sizes": {
                str(cluster_id): len(members)
                for cluster_id, members in sorted(cluster_groups.items())
            },
            "split_topics": split_topics,
            "merged_clusters": merged_clusters,
            "unclustered": unclustered,
            "missing_cluster_rows": missing_cluster_rows,
            "pairwise": pairwise,
        },
        evaluated,
    )


def _summary_metrics(
    cluster_rows: list[dict],
    evaluated: list[dict],
    topic_by_id: dict[int, dict],
) -> dict:
    reports: list[dict] = []
    for row in cluster_rows:
        cluster_id = int(row["id"])
        members = [
            entry
            for entry in evaluated
            if entry["db"].get("cluster_id") == cluster_id
        ]
        topic_ids: list[int] = []
        for entry in members:
            topic_id = int(entry["dataset"]["topic_id"])
            if topic_id not in topic_ids:
                topic_ids.append(topic_id)
        key_points: list[str] = []
        for topic_id in topic_ids:
            for point in topic_by_id.get(topic_id, {}).get("key_points", []):
                if point not in key_points:
                    key_points.append(point)

        summary = row.get("summary") or ""
        summary = summary if isinstance(summary, str) else str(summary)
        present = bool(summary.strip())
        fallback = summary.strip() == FALLBACK_SUMMARY
        words = _count_words(summary) if present else 0
        evidence = [_key_point_evidence(point, summary) for point in key_points]
        covered = [item["key_point"] for item in evidence if item["covered"]]
        missing = [item["key_point"] for item in evidence if not item["covered"]]
        legacy_covered = [
            point for point in key_points if _legacy_key_point_covered(point, summary)
        ]
        singleton = len(members) <= 1
        strict_ok = present and not fallback and words <= STRICT_MAX_WORDS
        meaningful = strict_ok and not singleton

        reports.append(
            {
                "cluster_id": cluster_id,
                "type": row.get("type"),
                "size": len(members),
                "singleton": singleton,
                "summary": summary,
                "words": words,
                "present": present,
                "fallback": fallback,
                "strict_ok": strict_ok,
                "meaningful": meaningful,
                "tolerance_ok": present
                and not fallback
                and words <= TOLERANCE_MAX_WORDS,
                "key_points": key_points,
                "covered_key_points": covered,
                "missing_key_points": missing,
                "legacy_covered_key_points": legacy_covered,
                "key_point_evidence": evidence,
            }
        )

    cluster_count = len(reports)
    present_count = sum(1 for report in reports if report["present"])
    fallback_count = sum(1 for report in reports if report["fallback"])
    strict_ok_count = sum(1 for report in reports if report["strict_ok"])
    tolerance_ok_count = sum(1 for report in reports if report["tolerance_ok"])
    singleton_count = sum(1 for report in reports if report["singleton"])
    meaningful_count = sum(1 for report in reports if report["meaningful"])
    key_point_total = sum(len(report["key_points"]) for report in reports)
    key_point_covered = sum(
        len(report["covered_key_points"]) for report in reports
    )
    legacy_key_point_covered = sum(
        len(report["legacy_covered_key_points"]) for report in reports
    )
    words = [report["words"] for report in reports]

    return {
        "cluster_count": cluster_count,
        "present": present_count,
        "missing": cluster_count - present_count,
        "fallback": fallback_count,
        "strict_ok_count": strict_ok_count,
        "strict_ok_rate": _safe_div(strict_ok_count, cluster_count),
        "tolerance_ok_count": tolerance_ok_count,
        "tolerance_ok_rate": _safe_div(tolerance_ok_count, cluster_count),
        "singleton_count": singleton_count,
        "meaningful_count": meaningful_count,
        "meaningful_rate": _safe_div(meaningful_count, cluster_count),
        "key_point_total": key_point_total,
        "key_point_covered": key_point_covered,
        "key_point_coverage_rate": _safe_div(key_point_covered, key_point_total),
        "key_point_coverage_method": COVERAGE_METHOD,
        "coverage_method": COVERAGE_METHOD,
        "legacy_key_point_coverage_rate": _safe_div(
            legacy_key_point_covered, key_point_total
        ),
        "word_counts": {
            str(report["cluster_id"]): report["words"] for report in reports
        },
        "max_words": max(words) if words else None,
        "mean_words": _safe_div(sum(words), len(words)) if words else None,
        "clusters": reports,
    }


def _integrity_metrics(
    dataset_messages: list[dict],
    db_by_dataset_id: dict[str, dict],
    all_messages: list[dict],
    visible_ids: set[int],
    dashboard_message_ids: list[int] | None,
    unclassified: list[str],
) -> dict:
    dataset_ids = {message["id"] for message in dataset_messages}
    db_dataset_ids = set(db_by_dataset_id)
    missing = [
        message["id"]
        for message in dataset_messages
        if message["id"] not in db_dataset_ids
    ]
    extra = sorted(
        message.get("dataset_id") or f"db:{message.get('db_id')}"
        for message in all_messages
        if message.get("dataset_id") not in dataset_ids
    )
    visible_legitimate = [
        message
        for message in dataset_messages
        if not message.get("is_spam")
        and (db := db_by_dataset_id.get(message["id"])) is not None
        and db.get("db_id") in visible_ids
    ]
    visible_spam = [
        message
        for message in dataset_messages
        if message.get("is_spam")
        and (db := db_by_dataset_id.get(message["id"])) is not None
        and db.get("db_id") in visible_ids
    ]
    legit_hidden = [
        message["id"]
        for message in dataset_messages
        if not message.get("is_spam")
        and (
            (db := db_by_dataset_id.get(message["id"])) is None
            or db.get("db_id") not in visible_ids
        )
    ]
    spam_visible = [
        message["id"]
        for message in dataset_messages
        if message.get("is_spam")
        and (db := db_by_dataset_id.get(message["id"])) is not None
        and db.get("db_id") in visible_ids
    ]
    unprocessed = [
        message for message in all_messages if not message.get("processed")
    ]
    all_processed = not unprocessed and not missing
    dashboard_match: bool | None
    if dashboard_message_ids is None:
        dashboard_match = None
    else:
        dashboard_match = {int(value) for value in dashboard_message_ids} == visible_ids

    return {
        "all_processed": all_processed,
        "processed_count": len(all_messages) - len(unprocessed),
        "unprocessed_count": len(unprocessed),
        "missing_dataset_ids": missing,
        "extra_db_ids": extra,
        "unclassified": unclassified,
        "legit_hidden": legit_hidden,
        "spam_visible": spam_visible,
        "visible_total": len(visible_ids),
        "visible_legit_count": len(visible_legitimate),
        "visible_spam_count": len(visible_spam),
        "dashboard_message_ids_match": dashboard_match,
    }


def _vote_metrics(votes: list[dict], visible_ids: set[int]) -> dict:
    by_message: Counter[str] = Counter()
    visible_votes = 0
    for vote in votes:
        message_id = int(vote["message_id"])
        by_message[str(message_id)] += 1
        if message_id in visible_ids:
            visible_votes += 1
    return {
        "total": len(votes),
        "messages_with_votes": len(by_message),
        "by_message": dict(by_message),
        "on_visible_messages": visible_votes,
        "on_hidden_messages": len(votes) - visible_votes,
    }


def _timing_metrics(durations: list[float]) -> dict:
    total = float(sum(durations))
    count = len(durations)
    return {
        "batches": count,
        "total_seconds": round(total, 3),
        "mean_seconds": round(total / count, 3) if count else None,
        "max_seconds": round(max(durations), 3) if durations else None,
        "min_seconds": round(min(durations), 3) if durations else None,
    }


def _status(
    classification: dict,
    clustering: dict,
    summaries: dict,
    integrity: dict,
    votes: dict,
    errors: list[str],
) -> tuple[str, list[str]]:
    failures: list[str] = []
    warnings: list[str] = []

    if errors:
        failures.append(f"runner reported {len(errors)} error(s)")
    if integrity["missing_dataset_ids"]:
        failures.append(
            f"{len(integrity['missing_dataset_ids'])} dataset message(s) missing from DB"
        )
    if integrity["extra_db_ids"]:
        failures.append(
            f"{len(integrity['extra_db_ids'])} unexpected message(s) in DB"
        )
    if not integrity["all_processed"]:
        failures.append(
            f"{integrity['unprocessed_count']} message(s) not processed"
        )
    if integrity["unclassified"]:
        failures.append(
            f"{len(integrity['unclassified'])} message(s) marked Unklassifiziert"
        )
    if integrity["spam_visible"]:
        failures.append(
            f"{len(integrity['spam_visible'])} ground-truth spam message(s) visible"
        )
    if clustering["unclustered"]:
        failures.append(
            f"{len(clustering['unclustered'])} visible message(s) without cluster"
        )
    if clustering["missing_cluster_rows"]:
        failures.append(
            f"{len(clustering['missing_cluster_rows'])} cluster id(s) without cluster row"
        )
    if summaries["missing"]:
        failures.append(f"{summaries['missing']} cluster(s) without summary")

    if classification["false_positives"]:
        warnings.append(
            f"{len(classification['false_positives'])} legitimate message(s) classified as spam"
        )
    if classification["false_negatives"]:
        warnings.append(
            f"{len(classification['false_negatives'])} spam message(s) not classified as spam"
        )
    if integrity["legit_hidden"]:
        warnings.append(
            f"{len(integrity['legit_hidden'])} legitimate message(s) not visible"
        )
    if summaries["fallback"]:
        warnings.append(
            f"{summaries['fallback']} summary/summaries used the fallback text"
        )
    if (
        summaries["strict_ok_rate"] is not None
        and summaries["strict_ok_rate"] < 1.0
    ):
        warnings.append(
            f"only {summaries['strict_ok_rate']:.0%} of summaries within the 30-word target"
        )
    if (
        summaries["key_point_coverage_rate"] is not None
        and summaries["key_point_coverage_rate"] < 1.0
    ):
        warnings.append(
            "key point coverage is "
            f"{summaries['key_point_coverage_rate']:.0%}"
        )
    if (
        classification["type_accuracy_legit"] is not None
        and classification["type_accuracy_legit"] < 1.0
    ):
        warnings.append(
            "type accuracy on legitimate messages is "
            f"{classification['type_accuracy_legit']:.0%}"
        )
    if classification["type_mismatches"]:
        warnings.append(
            f"{len(classification['type_mismatches'])} type mismatch(es): "
            + ", ".join(
                f"{item['dataset_id']} {item['expected']}->{item['predicted']}"
                for item in classification["type_mismatches"]
            )
        )
    if (
        classification["precision"] is not None
        and classification["precision"] < 1.0
    ):
        warnings.append(
            f"spam precision is {classification['precision']:.0%}"
        )
    if classification["recall"] is not None and classification["recall"] < 1.0:
        warnings.append(f"spam recall is {classification['recall']:.0%}")
    if clustering["ari"] is not None and clustering["ari"] < MIN_ACCEPTABLE_ARI:
        warnings.append(f"clustering ARI is {clustering['ari']:.2f}")
    if clustering["cluster_count_delta"]:
        warnings.append(
            f"cluster count {clustering['cluster_count']} differs from true topic "
            f"count {clustering['true_topic_count']}"
        )
    if clustering["split_topics"]:
        warnings.append(
            f"{len(clustering['split_topics'])} topic(s) split across multiple clusters"
        )
    if clustering["merged_clusters"]:
        warnings.append(
            f"{len(clustering['merged_clusters'])} cluster(s) mix multiple topics"
        )
    if clustering["singleton_clusters"]:
        warnings.append(
            f"{clustering['singleton_clusters']} singleton cluster(s)"
        )
    if (
        clustering["pairwise"]["f1"] is not None
        and clustering["pairwise"]["f1"] < MIN_ACCEPTABLE_PAIRWISE_F1
    ):
        warnings.append(
            f"clustering pairwise F1 is {clustering['pairwise']['f1']:.2f}"
        )
    if summaries["singleton_count"]:
        warnings.append(
            f"{summaries['singleton_count']} singleton summary/summaries are not "
            "counted as meaningful"
        )
    if votes["on_hidden_messages"]:
        warnings.append(
            f"{votes['on_hidden_messages']} vote(s) recorded on hidden messages"
        )

    if failures:
        return "fail", failures + warnings
    if warnings:
        return "warn", warnings
    return "pass", []


def evaluate_run(dataset: dict, snapshot: dict) -> dict:
    """Compare the persisted run state against the labelled dataset."""
    dataset_messages = list(dataset.get("messages", []))
    topic_by_id = {
        int(topic["id"]): topic for topic in dataset.get("topics", [])
    }
    all_messages = list(snapshot.get("all_messages", []))
    db_by_dataset_id = {
        message["dataset_id"]: message
        for message in all_messages
        if message.get("dataset_id")
    }

    visible_ids = {
        int(message["db_id"])
        for message in all_messages
        if message.get("processed")
        and not message.get("is_spam")
        and message.get("type") != "Unklassifiziert"
    }
    unclassified = [
        message.get("dataset_id") or f"db:{message.get('db_id')}"
        for message in all_messages
        if message.get("type") == "Unklassifiziert"
    ]
    cluster_rows = list(snapshot.get("clusters", []))
    cluster_row_ids = {int(row["id"]) for row in cluster_rows}

    classification = _classification_metrics(
        dataset_messages, db_by_dataset_id, visible_ids
    )
    clustering, evaluated = _clustering_metrics(
        dataset_messages, db_by_dataset_id, visible_ids, cluster_row_ids
    )
    summaries = _summary_metrics(cluster_rows, evaluated, topic_by_id)
    integrity = _integrity_metrics(
        dataset_messages,
        db_by_dataset_id,
        all_messages,
        visible_ids,
        snapshot.get("dashboard_message_ids"),
        unclassified,
    )
    votes = _vote_metrics(list(snapshot.get("votes", [])), visible_ids)
    timing = _timing_metrics(
        [float(value) for value in snapshot.get("batch_durations_seconds", [])]
    )
    latency = summarize_message_latencies(
        list(snapshot.get("latency_samples", []))
    )
    errors = list(snapshot.get("errors", []))
    status, issues = _status(
        classification, clustering, summaries, integrity, votes, errors
    )

    return {
        "session_id": dataset.get("session_id") or snapshot.get("session_id"),
        "counts": {
            "dataset_total": len(dataset_messages),
            "dataset_legit": classification["legitimate_count"],
            "dataset_spam": classification["spam_count"],
            "db_total": len(all_messages),
            "processed": integrity["processed_count"],
            "visible": integrity["visible_total"],
            "visible_legit": integrity["visible_legit_count"],
            "visible_spam": integrity["visible_spam_count"],
        },
        "classification": classification,
        "clustering": clustering,
        "summaries": summaries,
        "integrity": integrity,
        "votes": votes,
        "timing": timing,
        "latency": latency,
        "dashboard_events": snapshot.get("dashboard_events", 0),
        "errors": errors,
        "status": status,
        "issues": issues,
    }
