import numpy as np

from embedding_drift_watch.drift import cosine_distance


def test_cosine_distance_identical_vectors_is_zero():
    v = np.array([1.0, 2.0, 3.0])
    assert np.isclose(cosine_distance(v, v), 0.0)


def test_cosine_distance_orthogonal_vectors_is_one():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert np.isclose(cosine_distance(a, b), 1.0)


def test_cosine_distance_opposite_vectors_is_two():
    a = np.array([1.0, 0.0])
    b = np.array([-1.0, 0.0])
    assert np.isclose(cosine_distance(a, b), 2.0)


def test_cosine_distance_zero_vector_returns_one():
    a = np.zeros(3)
    b = np.array([1.0, 2.0, 3.0])
    assert cosine_distance(a, b) == 1.0


from embedding_drift_watch.drift import cosine_distance_matrix


def test_cosine_distance_matrix_matches_pairwise():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    matrix = cosine_distance_matrix(vectors)
    for i in range(3):
        for j in range(3):
            assert np.isclose(matrix[i, j], cosine_distance(vectors[i], vectors[j]), atol=1e-8)


from embedding_drift_watch.drift import jaccard_similarity, top_k_neighbors


def test_top_k_neighbors_finds_closest():
    vectors = np.array([[1.0, 0.0], [0.99, 0.01], [-1.0, 0.0]])
    neighbors = top_k_neighbors(vectors, k=1)
    assert neighbors[0] == {1}


def test_jaccard_similarity_identical_sets():
    assert jaccard_similarity({1, 2}, {1, 2}) == 1.0


def test_jaccard_similarity_disjoint_sets():
    assert jaccard_similarity({1}, {2}) == 0.0


from embedding_drift_watch.drift import nn_stability


def test_nn_stability_identical_vectors_is_one():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, -1.0]])
    assert nn_stability(vectors, vectors, k=1) == 1.0


def test_jaccard_similarity_both_empty_is_one():
    assert jaccard_similarity(set(), set()) == 1.0


import pytest

from embedding_drift_watch.exceptions import DriftComparisonError


def test_nn_stability_shape_mismatch_raises():
    a = np.zeros((2, 3))
    b = np.zeros((3, 3))
    with pytest.raises(DriftComparisonError):
        nn_stability(a, b)


from embedding_drift_watch.drift import DriftReport


def test_drift_report_classifies_ok():
    report = DriftReport(doc_ids=["a"], per_doc_distance=[0.01], nn_stability_score=1.0)
    assert report.status == "ok"


def test_drift_report_classifies_critical_on_high_distance():
    report = DriftReport(doc_ids=["a"], per_doc_distance=[0.5], nn_stability_score=1.0)
    assert report.status == "critical"


def test_drift_report_classifies_critical_on_low_stability():
    report = DriftReport(doc_ids=["a"], per_doc_distance=[0.0], nn_stability_score=0.2)
    assert report.status == "critical"


from embedding_drift_watch.drift import compare_to_baseline


def test_compare_to_baseline_end_to_end_no_drift():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]])
    report = compare_to_baseline(["a", "b"], vectors, vectors)
    assert report.status == "ok"


def test_compare_to_baseline_shape_mismatch_raises():
    with pytest.raises(DriftComparisonError):
        compare_to_baseline(["a"], np.zeros((1, 2)), np.zeros((1, 3)))


def test_drift_score_is_zero_for_no_drift():
    report = DriftReport(doc_ids=["a"], per_doc_distance=[0.0], nn_stability_score=1.0)
    assert report.drift_score == 0.0


def test_drift_score_is_bounded_0_to_100():
    report = DriftReport(doc_ids=["a"], per_doc_distance=[5.0], nn_stability_score=0.0)
    assert 0.0 <= report.drift_score <= 100.0


import json


def test_drift_report_to_dict_is_json_serializable():
    report = DriftReport(doc_ids=["a"], per_doc_distance=[0.02], nn_stability_score=0.9)
    payload = json.dumps(report.to_dict())
    assert "drift_score" in payload


def test_compare_to_baseline_detects_drift_when_vectors_diverge():
    baseline = np.array([[1.0, 0.0], [0.0, 1.0]])
    drifted = np.array([[0.0, 1.0], [1.0, 0.0]])
    report = compare_to_baseline(["a", "b"], baseline, drifted, k=1)
    assert report.status in ("warn", "critical")


def test_worst_offenders_returns_highest_distance_first():
    report = DriftReport(doc_ids=["a", "b", "c"], per_doc_distance=[0.1, 0.9, 0.5], nn_stability_score=1.0)
    top = report.worst_offenders(n=2)
    assert top == [("b", 0.9), ("c", 0.5)]


def test_worst_offenders_with_single_doc():
    report = DriftReport(doc_ids=["only"], per_doc_distance=[0.2], nn_stability_score=1.0)
    assert report.worst_offenders() == [("only", 0.2)]
    assert report.mean_distance == report.median_distance == 0.2


from embedding_drift_watch.drift import euclidean_distance


def test_euclidean_distance_identical_vectors_is_zero():
    v = np.array([1.0, 2.0, 3.0])
    assert euclidean_distance(v, v) == 0.0


def test_euclidean_distance_is_symmetric():
    a = np.array([0.0, 0.0])
    b = np.array([3.0, 4.0])
    assert euclidean_distance(a, b) == euclidean_distance(b, a) == 5.0


def test_compare_to_baseline_euclidean_metric():
    baseline = np.array([[0.0, 0.0]])
    new = np.array([[3.0, 4.0]])
    report = compare_to_baseline(["a"], baseline, new, k=1, metric="euclidean")
    assert report.per_doc_distance == [5.0]


def test_compare_to_baseline_rejects_unknown_metric():
    with pytest.raises(DriftComparisonError):
        compare_to_baseline(["a"], np.zeros((1, 2)), np.zeros((1, 2)), metric="manhattan")


def test_cosine_distance_never_returns_negative_zero_for_identical_vectors():
    v = np.array([1e-3, 2e-3, -5e-4, 7e-4])
    distance = cosine_distance(v, v)
    assert distance == 0.0
    assert not (distance == 0.0 and str(distance) == "-0.0")
