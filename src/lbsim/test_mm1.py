import pytest
from mm1 import (
    ExperimentConfig, 
    LoadPoint, 
    ModelSpecification, 
    ResultRecord, 
    tasks_service_time_generator, 
    collect_results, 
    task_entry_time_generator, 
    check_theory, 
    theory_mm1,
    tasks_service_time_static,
    theory_md1,
    run_VM
)


def test_one_seed():
    with pytest.raises(ValueError):
        ExperimentConfig(n_seeds=1, service_rate=1.0)


def test_service_rate():
    with pytest.raises(ValueError):
        ExperimentConfig(n_seeds=5, service_rate=0)


def test_warmup_fraction():
    with pytest.raises(ValueError):
        ExperimentConfig(n_seeds=1, service_rate=1.0,warmup_fraction=1.0)


def test_arrival_rate():
    with pytest.raises(ValueError):
        LoadPoint(arrival_rate=0, n_tasks=10)


def test_n_tasks():
    with pytest.raises(ValueError):
        LoadPoint(arrival_rate=0.4, n_tasks=0)


def test_stability():
    config = ExperimentConfig(n_seeds=3,service_rate=1.0)
    points = [LoadPoint(n_tasks=1000,arrival_rate=1.0)]
    models = [ModelSpecification("MM1",tasks_service_time_generator,theory_mm1)] 
    with pytest.raises(ValueError):
        collect_results(entry_time_generator=task_entry_time_generator,load_points=points,models=models,experiment_config=config)

def test_check_theory():
    test = [ResultRecord(model="Test",arrival_rate=0.4,theory=2.0,mean=3.1,std_dev=1.0,n_tasks=100,n_seeds=4),ResultRecord(model="Test",arrival_rate=0.4,theory=2.0,mean=2.9,std_dev=1.0,n_tasks=100,n_seeds=4)]
    with pytest.raises(AssertionError):
        check_theory(test)

def test_collect_results():
    config = ExperimentConfig(n_seeds=3,service_rate=1.0)
    points = [LoadPoint(n_tasks=1000,arrival_rate=0.7),
              LoadPoint(n_tasks=1000,arrival_rate=0.9)]
    models = [ModelSpecification("MM1",tasks_service_time_generator,theory_mm1),
              ModelSpecification("MD1",tasks_service_time_static,theory_md1)] 
    results = collect_results(entry_time_generator=task_entry_time_generator,load_points=points,models=models,experiment_config=config)
    assert len(results) == 4
    assert [r.model for r in results] == ["MM1","MD1","MM1","MD1"]
    assert [r.arrival_rate for r in results] == [0.7,0.7,0.9,0.9]


def test_run_VM():
    assert run_VM([1,2,10], [3,3,1]) == ([3, 5, 1], [0, 2, 0])
    assert run_VM([1,4,5,7], [1,3,2,4]) == ([1, 3, 4, 6], [0, 0, 2, 2])

