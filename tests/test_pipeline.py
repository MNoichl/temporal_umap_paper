import numpy as np

from pipeline import evaluate, tables
from pipeline.fit import composite, temporal_windows


def test_sample_plan_is_fixed_and_excludes_self_pairs():
    queries, left, right = evaluate.sample_plan(5000)
    again = evaluate.sample_plan(5000)
    assert len(queries) == evaluate.QUERIES == len(np.unique(queries)) and len(left) == evaluate.PAIRS
    assert all(np.array_equal(a, b) for a, b in zip((queries, left, right), again))
    assert np.all(left != right)


def test_folds_keep_entities_together():
    entities = np.repeat(np.arange(50), 4)
    folds = evaluate.entity_folds(entities)
    assert len(np.unique(folds)) == evaluate.FOLDS
    assert all(len(np.unique(folds[entities == entity])) == 1 for entity in range(50))


def test_a_copy_of_the_features_scores_perfectly_and_noise_does_not():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 2))
    time = rng.uniform(size=400)
    reference = evaluate.reference_neighbors(X, time, np.arange(400))
    same = evaluate.neighborhood_scores(X, reference)
    noise = evaluate.neighborhood_scores(rng.normal(size=(400, 2)), reference)
    assert same["recall_15"] == 1 and same["trustworthiness_15"] == 1
    assert noise["recall_15"] < .2 and noise["trustworthiness_15"] < same["trustworthiness_15"]
    assert same["temporal_recall_15"] < 1  # the temporal neighbours are a subset of the points, so not all of them are overall neighbours


def test_time_readout_finds_time_on_an_axis():
    rng = np.random.default_rng(1)
    time = rng.uniform(0, 10, 600)
    labels = np.where(time > 5, "late", "early")
    folds = evaluate.entity_folds(np.arange(600))
    labelled = np.ones(600, bool)
    on_axis = evaluate.readouts(np.column_stack([time, rng.normal(size=600)]), time, labels, folds, labelled)
    absent = evaluate.readouts(rng.normal(size=(600, 2)), time, labels, folds, labelled)
    assert on_axis["target_r2"] > .95 and on_axis["knn_accuracy"] > .95
    assert absent["target_r2"] < .1 and absent["knn_accuracy"] < .65


def test_composite_puts_time_rank_on_x():
    time = np.array([3., 1., 2., 2., 10.])
    z = composite(time, np.arange(5.))
    assert np.all(np.diff(z[np.argsort(time, kind="stable"), 0]) >= 0) and z[2, 0] == z[3, 0]
    assert np.allclose(z.std(0), 5)
    drawn = composite(time, np.arange(5.), spread=True)  # for drawing: tied times apart, within their own share of the axis
    assert drawn[2, 0] != drawn[3, 0] and z[1, 0] < min(drawn[2, 0], drawn[3, 0]) and max(drawn[2, 0], drawn[3, 0]) < z[0, 0]


def test_windows_and_relations_for_aligned_umap():
    rng = np.random.default_rng(2)
    time = rng.uniform(size=3500)
    windows, relations, rule = temporal_windows(time, np.arange(3500))
    assert len(windows) == 10 and sorted(np.unique(np.concatenate(windows))) == list(range(3500))
    assert all(time[left].mean() < time[right].mean() for left, right in zip(windows[:-1], windows[1:]))
    assert len(relations) == 9 and "share" in rule
    for left, right, relation in zip(windows[:-1], windows[1:], relations):  # shared observations, joined to themselves
        assert abs(len(relation) / len(left) - .625) < .01
        assert all(left[i] == right[j] for i, j in relation.items())
    slices, relations, rule = temporal_windows(np.repeat([0., 1.], 10), np.tile(np.arange(10), 2))
    assert [len(part) for part in slices] == [10, 10] and relations == [{i: i for i in range(10)}] and "same" in rule


def test_table_marks_the_best_of_each_block():
    scores = {(dataset, method): {key: .5 for key, _ in tables.COLUMNS} for dataset in tables.SCORED for block in tables.BLOCKS for method in block}
    for dataset in tables.SCORED:
        scores[dataset, "Ours"]["recall_15"] = .9
        scores[dataset, "UMAP"]["recall_15"] = .6
    values = tables.mean_scores(scores)
    assert np.isclose(values["Ours"]["recall_15"], 1.5) and values["Ours"]["target_r2"] == .5  # share of UMAP's score; time R² as it is
    rows = tables.block_rows(values, 2)
    assert r"\textbf{1.50}" in next(row for row in rows if row.startswith("Ours"))
    assert r"\textbf{1.00}" in next(row for row in rows if row.startswith("UMAP &"))
