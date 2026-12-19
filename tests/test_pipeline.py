import pytest

from driftguard.data import FEATURES, SCENARIOS, generate_stream
from driftguard.mitigation import STRATEGIES, run_strategy
from driftguard.monitor import DriftMonitor


@pytest.fixture(scope="module")
def concept_stream():
    return generate_stream("concept", months=10, batch_size=800, seed=3)


def test_stream_shape():
    reference, batches = generate_stream("stable", months=4, batch_size=200)
    assert len(batches) == 4
    assert set(FEATURES) <= set(reference.columns)
    assert all(len(b) == 200 for b in batches)


def test_segment_scenario_triggers_data_alarm():
    reference, batches = generate_stream("segment", months=8, batch_size=800)
    monitor = DriftMonitor(reference=reference)
    before = monitor.check(batches[2], 2)
    after = monitor.check(batches[7], 7)
    assert not before.data_alarm
    assert after.data_alarm and "employment_type" in after.drifted


def test_concept_drift_hurts_static_model(concept_stream):
    reference, batches = concept_stream
    static = run_strategy("static", reference, batches)
    assert static.aucs[-1] < static.aucs[0] - 0.1


def test_retraining_beats_static_under_concept_drift(concept_stream):
    reference, batches = concept_stream
    static = run_strategy("static", reference, batches)
    triggered = run_strategy("drift_triggered", reference, batches)
    assert triggered.retrains >= 1
    assert triggered.mean_auc > static.mean_auc


def test_unknown_strategy_is_rejected(concept_stream):
    with pytest.raises(ValueError):
        run_strategy("magic", *concept_stream)


def test_all_scenarios_and_strategies_are_registered():
    assert {"stable", "covariate", "segment", "concept"} == set(SCENARIOS)
    assert STRATEGIES == ["static", "periodic", "drift_triggered", "weighted"]
