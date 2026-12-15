"""Contract tests for golden-run evaluation metrics."""

from __future__ import annotations

import copy

import pytest

from evaluation.golden_run.evaluate import FALLBACK_SUMMARY, evaluate_run


def _dataset() -> dict:
    return {
        "session_id": "mini_dev",
        "domain": "Biologie",
        "topics": [
            {
                "id": 1,
                "label": "Zellatmung",
                "type": "Frage",
                "key_points": ["ATP", "Mitochondrium"],
            },
            {
                "id": 2,
                "label": "Labor",
                "type": "Kommentar",
                "key_points": ["Sicherheit", "Vorbereitung"],
            },
        ],
        "messages": [
            {
                "id": "L1",
                "text": "Wo entsteht ATP?",
                "topic_id": 1,
                "type": "Frage",
                "is_spam": False,
                "spam_type": None,
            },
            {
                "id": "L2",
                "text": "Was macht das Mitochondrium?",
                "topic_id": 1,
                "type": "Frage",
                "is_spam": False,
                "spam_type": None,
            },
            {
                "id": "L3",
                "text": "Die Sicherheit im Labor ist wichtig.",
                "topic_id": 2,
                "type": "Kommentar",
                "is_spam": False,
                "spam_type": None,
            },
            {
                "id": "L4",
                "text": "Bitte die Vorbereitung früher schicken.",
                "topic_id": 2,
                "type": "Kommentar",
                "is_spam": False,
                "spam_type": None,
            },
            {
                "id": "S1",
                "text": "Kauft jetzt billige Laborhandschuhe!",
                "topic_id": None,
                "type": "Kommentar",
                "is_spam": True,
                "spam_type": "Werbung",
            },
        ],
    }


def _db_message(
    db_id: int,
    dataset_id: str,
    type_: str,
    *,
    is_spam: bool = False,
    processed: bool = True,
    cluster_id: int | None = None,
) -> dict:
    return {
        "db_id": db_id,
        "dataset_id": dataset_id,
        "text": f"text-{dataset_id}",
        "type": type_,
        "is_spam": is_spam,
        "processed": processed,
        "cluster_id": cluster_id,
    }


def _snapshot() -> dict:
    return {
        "session_id": "mini_dev",
        "all_messages": [
            _db_message(101, "L1", "Frage", cluster_id=1),
            _db_message(102, "L2", "Frage", cluster_id=1),
            _db_message(103, "L3", "Kommentar", cluster_id=2),
            _db_message(104, "L4", "Kommentar", cluster_id=2),
            _db_message(105, "S1", "Kommentar", is_spam=True),
        ],
        "clusters": [
            {
                "id": 1,
                "type": "Frage",
                "message_count": 2,
                "summary": "ATP und Mitochondrium sind zentral.",
            },
            {
                "id": 2,
                "type": "Kommentar",
                "message_count": 2,
                "summary": "Sicherheit und Vorbereitung im Labor.",
            },
        ],
        "dashboard_message_ids": [101, 102, 103, 104],
        "votes": [
            {"message_id": 101, "client_token": "a"},
            {"message_id": 101, "client_token": "b"},
            {"message_id": 103, "client_token": "a"},
        ],
        "dashboard_events": 4,
        "batch_durations_seconds": [10.0, 12.0, 8.0],
        "errors": [],
    }


def test_perfect_snapshot_has_expected_metrics() -> None:
    report = evaluate_run(_dataset(), _snapshot())

    assert report["classification"]["tp"] == 1
    assert report["classification"]["fp"] == 0
    assert report["classification"]["tn"] == 4
    assert report["classification"]["fn"] == 0
    assert report["classification"]["precision"] == 1.0
    assert report["classification"]["recall"] == 1.0
    assert report["classification"]["f1"] == 1.0
    assert report["classification"]["type_accuracy_legit"] == 1.0
    assert report["classification"]["type_accuracy_visible"] == 1.0

    assert report["clustering"]["evaluated_messages"] == 4
    assert report["clustering"]["cluster_count"] == 2
    assert report["clustering"]["true_topic_count"] == 2
    assert report["clustering"]["ari"] == pytest.approx(1.0)
    assert report["clustering"]["purity"] == pytest.approx(1.0)
    assert report["clustering"]["type_purity"] == pytest.approx(1.0)
    assert report["clustering"]["singleton_rate"] == 0.0
    assert report["clustering"]["topic_coverage"] == 1.0
    assert report["clustering"]["unclustered"] == []
    assert report["clustering"]["pairwise"]["f1"] == pytest.approx(1.0)

    assert report["summaries"]["cluster_count"] == 2
    assert report["summaries"]["present"] == 2
    assert report["summaries"]["missing"] == 0
    assert report["summaries"]["fallback"] == 0
    assert report["summaries"]["strict_ok_rate"] == 1.0
    assert report["summaries"]["tolerance_ok_rate"] == 1.0
    assert report["summaries"]["max_words"] == 5
    assert report["summaries"]["key_point_coverage_rate"] == 1.0

    assert report["integrity"]["all_processed"] is True
    assert report["integrity"]["missing_dataset_ids"] == []
    assert report["integrity"]["extra_db_ids"] == []
    assert report["integrity"]["unclassified"] == []
    assert report["integrity"]["legit_hidden"] == []
    assert report["integrity"]["spam_visible"] == []
    assert report["integrity"]["dashboard_message_ids_match"] is True

    assert report["votes"]["total"] == 3
    assert report["votes"]["messages_with_votes"] == 2
    assert report["votes"]["by_message"] == {"101": 2, "103": 1}
    assert report["votes"]["on_visible_messages"] == 3
    assert report["votes"]["on_hidden_messages"] == 0

    assert report["timing"]["batches"] == 3
    assert report["timing"]["total_seconds"] == 30.0
    assert report["timing"]["mean_seconds"] == 10.0
    assert report["timing"]["max_seconds"] == 12.0
    assert report["timing"]["min_seconds"] == 8.0

    assert report["status"] == "pass"


def test_missing_and_extra_messages_are_reported() -> None:
    snapshot = _snapshot()
    snapshot["all_messages"] = [
        m for m in snapshot["all_messages"] if m["dataset_id"] != "L4"
    ]
    snapshot["all_messages"].append(
        _db_message(999, "EXTRA", "Frage", processed=False)
    )
    snapshot["dashboard_message_ids"] = [101, 102, 103]

    report = evaluate_run(_dataset(), snapshot)

    assert report["integrity"]["missing_dataset_ids"] == ["L4"]
    assert report["integrity"]["extra_db_ids"] == ["EXTRA"]
    assert report["integrity"]["all_processed"] is False
    assert report["classification"]["type_accuracy_legit"] == 0.75
    assert report["classification"]["tn"] == 4
    assert report["status"] == "fail"


def test_spam_false_negative_is_visible_and_hurts_recall() -> None:
    snapshot = _snapshot()
    spam = next(m for m in snapshot["all_messages"] if m["dataset_id"] == "S1")
    spam["is_spam"] = False
    spam["cluster_id"] = 2
    snapshot["dashboard_message_ids"] = [101, 102, 103, 104, 105]

    report = evaluate_run(_dataset(), snapshot)

    assert report["classification"]["tp"] == 0
    assert report["classification"]["fn"] == 1
    assert report["classification"]["recall"] == 0.0
    assert report["classification"]["false_negatives"] == ["S1"]
    assert report["integrity"]["spam_visible"] == ["S1"]
    assert report["integrity"]["visible_spam_count"] == 1
    assert report["status"] == "fail"


def test_false_positive_hides_legitimate_message() -> None:
    snapshot = _snapshot()
    legit = next(m for m in snapshot["all_messages"] if m["dataset_id"] == "L1")
    legit["is_spam"] = True
    legit["cluster_id"] = None
    snapshot["dashboard_message_ids"] = [102, 103, 104]

    report = evaluate_run(_dataset(), snapshot)

    assert report["classification"]["tp"] == 1
    assert report["classification"]["fp"] == 1
    assert report["classification"]["precision"] == pytest.approx(0.5)
    assert report["classification"]["recall"] == 1.0
    assert report["classification"]["false_positives"] == ["L1"]
    assert report["integrity"]["legit_hidden"] == ["L1"]
    assert report["integrity"]["visible_legit_count"] == 3
    assert report["status"] == "warn"


def test_merged_clusters_are_penalized() -> None:
    snapshot = _snapshot()
    for message in snapshot["all_messages"]:
        if not message["is_spam"]:
            message["cluster_id"] = 1
    snapshot["clusters"] = [
        {
            "id": 1,
            "type": "Frage",
            "message_count": 4,
            "summary": "Alles.",
        }
    ]

    report = evaluate_run(_dataset(), snapshot)

    assert report["clustering"]["cluster_count"] == 1
    assert report["clustering"]["ari"] == pytest.approx(0.0)
    assert report["clustering"]["purity"] == pytest.approx(0.5)
    assert report["clustering"]["type_purity"] == pytest.approx(0.5)
    assert report["clustering"]["topic_coverage"] == 1.0
    assert report["status"] == "warn"


def test_summary_fallback_and_tolerance_band() -> None:
    snapshot = _snapshot()
    snapshot["clusters"][0]["summary"] = FALLBACK_SUMMARY
    snapshot["clusters"][1]["summary"] = "wort " * 31

    report = evaluate_run(_dataset(), snapshot)

    assert report["summaries"]["present"] == 2
    assert report["summaries"]["missing"] == 0
    assert report["summaries"]["fallback"] == 1
    assert report["summaries"]["strict_ok_rate"] == 0.0
    assert report["summaries"]["tolerance_ok_rate"] == 0.5
    assert report["summaries"]["max_words"] == 31
    assert report["summaries"]["word_counts"] == {"1": 3, "2": 31}
    assert report["status"] == "warn"


def test_summary_outside_tolerance_band_fails_strict_and_tolerance() -> None:
    snapshot = _snapshot()
    snapshot["clusters"][1]["summary"] = "wort " * 34

    report = evaluate_run(_dataset(), snapshot)

    assert report["summaries"]["strict_ok_rate"] == 0.5
    assert report["summaries"]["tolerance_ok_rate"] == 0.5


def test_missing_summary_is_reported() -> None:
    snapshot = _snapshot()
    del snapshot["clusters"][0]["summary"]

    report = evaluate_run(_dataset(), snapshot)

    assert report["summaries"]["present"] == 1
    assert report["summaries"]["missing"] == 1
    assert report["status"] == "fail"


def test_key_point_coverage_is_reported_per_cluster() -> None:
    snapshot = _snapshot()
    snapshot["clusters"][0]["summary"] = "ATP wird gebildet."
    snapshot["clusters"][1]["summary"] = "Sicherheit im Labor."

    report = evaluate_run(_dataset(), snapshot)

    cluster_one = report["summaries"]["clusters"][0]
    assert cluster_one["key_points"] == ["ATP", "Mitochondrium"]
    assert cluster_one["covered_key_points"] == ["ATP"]
    assert cluster_one["missing_key_points"] == ["Mitochondrium"]
    assert report["summaries"]["key_point_coverage_rate"] == 0.5
    assert report["status"] == "warn"


def test_unclustered_message_is_reported() -> None:
    snapshot = _snapshot()
    message = next(m for m in snapshot["all_messages"] if m["dataset_id"] == "L4")
    message["cluster_id"] = None

    report = evaluate_run(_dataset(), snapshot)

    assert report["clustering"]["unclustered"] == ["L4"]
    assert report["status"] == "fail"


def test_votes_on_hidden_messages_are_reported() -> None:
    snapshot = _snapshot()
    snapshot["votes"].append({"message_id": 105, "client_token": "c"})

    report = evaluate_run(_dataset(), snapshot)

    assert report["votes"]["total"] == 4
    assert report["votes"]["on_visible_messages"] == 3
    assert report["votes"]["on_hidden_messages"] == 1


def test_evaluate_run_does_not_mutate_inputs() -> None:
    dataset = _dataset()
    snapshot = _snapshot()
    dataset_before = copy.deepcopy(dataset)
    snapshot_before = copy.deepcopy(snapshot)

    evaluate_run(dataset, snapshot)

    assert dataset == dataset_before
    assert snapshot == snapshot_before


def test_empty_timing_is_serializable() -> None:
    snapshot = _snapshot()
    snapshot["batch_durations_seconds"] = []

    report = evaluate_run(_dataset(), snapshot)

    assert report["timing"]["batches"] == 0
    assert report["timing"]["total_seconds"] == 0.0
    assert report["timing"]["mean_seconds"] is None
    assert report["timing"]["max_seconds"] is None
    assert report["timing"]["min_seconds"] is None


def test_type_mismatch_records_expected_and_predicted_type() -> None:
    snapshot = _snapshot()
    message = next(m for m in snapshot["all_messages"] if m["dataset_id"] == "L1")
    message["type"] = "Kommentar"

    report = evaluate_run(_dataset(), snapshot)

    assert report["classification"]["type_mismatches"] == [
        {
            "dataset_id": "L1",
            "db_id": 101,
            "expected": "Frage",
            "predicted": "Kommentar",
            "visible": True,
        }
    ]
    assert any("type mismatch" in issue for issue in report["issues"])


def test_split_and_merge_diagnostics_identify_problem_clusters() -> None:
    snapshot = _snapshot()
    snapshot["all_messages"][0]["cluster_id"] = 1
    snapshot["all_messages"][1]["cluster_id"] = 2
    snapshot["all_messages"][2]["cluster_id"] = 1
    snapshot["all_messages"][3]["cluster_id"] = 3
    snapshot["clusters"] = [
        {"id": 1, "type": "Frage", "message_count": 2, "summary": "Gemischt."},
        {"id": 2, "type": "Frage", "message_count": 1, "summary": "ATP."},
        {"id": 3, "type": "Kommentar", "message_count": 1, "summary": "Vorbereitung."},
    ]

    report = evaluate_run(_dataset(), snapshot)

    assert report["clustering"]["cluster_count_delta"] == 1
    assert report["clustering"]["split_topics"] == [
        {
            "topic_id": 1,
            "cluster_ids": [1, 2],
            "clusters": [
                {"cluster_id": 1, "size": 1},
                {"cluster_id": 2, "size": 1},
            ],
        },
        {
            "topic_id": 2,
            "cluster_ids": [1, 3],
            "clusters": [
                {"cluster_id": 1, "size": 1},
                {"cluster_id": 3, "size": 1},
            ],
        },
    ]
    assert report["clustering"]["merged_clusters"] == [
        {
            "cluster_id": 1,
            "size": 2,
            "topic_ids": [1, 2],
            "topics": {"1": 1, "2": 1},
            "types": {"Frage": 1, "Kommentar": 1},
            "purity": 0.5,
            "member_ids": ["L1", "L3"],
        }
    ]
    assert report["clustering"]["singleton_cluster_ids"] == [2, 3]
    assert any("split" in issue for issue in report["issues"])
    assert any("mix" in issue for issue in report["issues"])
    assert any("singleton" in issue for issue in report["issues"])


def test_key_point_coverage_ignores_stopwords_and_partial_compounds() -> None:
    dataset = _dataset()
    dataset["topics"][0]["key_points"] = ["ATP und Mitochondrium"]
    dataset["topics"][1]["key_points"] = ["Sicherheit und Vorbereitung"]
    snapshot = _snapshot()
    snapshot["clusters"][0]["summary"] = "ATP ist wichtig."
    snapshot["clusters"][1]["summary"] = "Sicherheit im Labor."

    report = evaluate_run(dataset, snapshot)

    first = report["summaries"]["clusters"][0]
    second = report["summaries"]["clusters"][1]
    assert first["covered_key_points"] == []
    assert first["key_point_evidence"] == [
        {
            "key_point": "ATP und Mitochondrium",
            "covered": False,
            "matched_tokens": ["atp"],
            "missing_tokens": ["mitochondrium"],
            "required_matches": 2,
        }
    ]
    assert second["covered_key_points"] == []
    assert report["summaries"]["key_point_coverage_rate"] == 0.0
    assert report["summaries"]["coverage_method"] == "content-tokens-v2"
    assert report["summaries"]["legacy_key_point_coverage_rate"] == 1.0


def test_singleton_summary_is_not_counted_as_meaningful() -> None:
    snapshot = _snapshot()
    snapshot["all_messages"][3]["cluster_id"] = 3
    snapshot["clusters"][1]["message_count"] = 1
    snapshot["clusters"].append(
        {"id": 3, "type": "Kommentar", "message_count": 1, "summary": "Vorbereitung."}
    )

    report = evaluate_run(_dataset(), snapshot)

    assert report["summaries"]["singleton_count"] == 2
    assert report["summaries"]["meaningful_count"] == 1
    assert report["summaries"]["meaningful_rate"] == pytest.approx(1 / 3)
    assert report["summaries"]["clusters"][1]["singleton"] is True
    assert report["summaries"]["clusters"][1]["meaningful"] is False
    assert any("singleton" in issue for issue in report["issues"])


def test_fragmented_clustering_warns_even_when_ari_is_acceptable() -> None:
    snapshot = _snapshot()
    snapshot["all_messages"][1]["cluster_id"] = 2
    snapshot["all_messages"][3]["cluster_id"] = 3
    snapshot["clusters"] = [
        {"id": 1, "type": "Frage", "message_count": 1, "summary": "ATP."},
        {"id": 2, "type": "Frage", "message_count": 1, "summary": "Mitochondrium."},
        {"id": 3, "type": "Kommentar", "message_count": 1, "summary": "Vorbereitung."},
        {"id": 4, "type": "Kommentar", "message_count": 1, "summary": "Sicherheit."},
    ]
    snapshot["all_messages"][2]["cluster_id"] = 4

    report = evaluate_run(_dataset(), snapshot)

    assert report["clustering"]["ari"] is not None
    assert report["clustering"]["ari"] < 1.0
    assert any("cluster count" in issue for issue in report["issues"])
    assert any("singleton" in issue for issue in report["issues"])
