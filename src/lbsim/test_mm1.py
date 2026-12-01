import pytest
import random
from dataclasses import FrozenInstanceError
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
    run_VM,
    Task,
    TaskResult,
    build_tasks,
    Station,
    run_station
)


def test_experiment_config_one_seed():
    with pytest.raises(ValueError):
        ExperimentConfig(n_seeds=1, service_rate=1.0)


def test_experiment_config_service_rate():
    with pytest.raises(ValueError):
        ExperimentConfig(n_seeds=5, service_rate=0)


def test_experiment_config_warmup_fraction():
    with pytest.raises(ValueError):
        ExperimentConfig(n_seeds=1, service_rate=1.0,warmup_fraction=1.0)


def test_load_pointarrival_rate():
    with pytest.raises(ValueError):
        LoadPoint(arrival_rate=0, n_tasks=10)


def test_load_point_n_tasks():
    with pytest.raises(ValueError):
        LoadPoint(arrival_rate=0.4, n_tasks=0)


def test_task_arrival_time():
    with pytest.raises(ValueError):
        Task(id= 1, arrival_time= -1.0, service_time=0.2)

def test_task_arrival_time_lim():
    task = Task(id= 1, arrival_time= 0.0, service_time=0.2)
    assert task.arrival_time == 0.0


def test_task_service_time():
    with pytest.raises(ValueError):
        Task(id= 1, arrival_time= 1.0, service_time=-0.2)

def test_task_service_time_lim():
    with pytest.raises(ValueError):
        Task(id= 1, arrival_time= 1.0, service_time=0.0)


def test_task_result_start_service():
    test_task = Task(id= 1, arrival_time= 1.0, service_time=0.2)
    with pytest.raises(ValueError):
        TaskResult(task=test_task, start_service = 0.7, end_service = 1.2)


def test_task_result_end_service():
    test_task = Task(id= 1, arrival_time= 1.0, service_time=0.2)
    with pytest.raises(ValueError):
        TaskResult(task=test_task, start_service = 1.7, end_service = 0.2)


def test_taks_immutable():
    test_task = Task(id= 1, arrival_time= 1.0, service_time=0.2)
    with pytest.raises(FrozenInstanceError):
        test_task.arrival_time = 5.0


def test_build_task_validation():
    seed = 42
    n_tasks = 5
    arrival_rate = 0.5
    service_rate = 1.0
    rng = random.Random(42)
    entries = task_entry_time_generator(n_tasks,arrival_rate,rng)
    services = tasks_service_time_generator(n_tasks,service_rate,rng)
    tasks = build_tasks(task_entry_time_generator,tasks_service_time_generator, seed, n_tasks, arrival_rate, service_rate)
    assert [t.arrival_time for t in tasks] == entries
    assert [t.service_time for t in tasks] == services


def test_task_result_properties():
    test_task = Task(id=1, arrival_time=1.0, service_time=0.5)
    test_task_result = TaskResult(task=test_task, start_service=1.2, end_service=1.7)
    assert test_task_result.in_system_time == pytest.approx(0.7)
    assert test_task_result.waiting_time == pytest.approx(0.2)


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

def test_station_serve():
    test_tasks = [Task(id=1,arrival_time=1,service_time=3),
                  Task(id=2,arrival_time=2,service_time=3),
                  Task(id=3,arrival_time=10,service_time=1)]
    test_tasks_sec = [Task(id=5,arrival_time=1,service_time=1),
                      Task(id=6,arrival_time=4,service_time=3),
                      Task(id=7,arrival_time=5,service_time=2),
                      Task(id=8,arrival_time=7,service_time=4)]
    test_station = Station()
    test_station_sec = Station()
    results = run_station(test_tasks,test_station)
    results_sec = run_station(test_tasks_sec,test_station_sec)
    assert [r.in_system_time for r in results] == [pytest.approx(3),pytest.approx(5),pytest.approx(1)]
    assert [r.waiting_time for r in results] == [pytest.approx(0),pytest.approx(2),pytest.approx(0)]
    assert [r.in_system_time for r in results_sec] == [pytest.approx(1),pytest.approx(3),pytest.approx(4),pytest.approx(6)]
    assert [r.waiting_time for r in results_sec] == [pytest.approx(0),pytest.approx(0),pytest.approx(2),pytest.approx(2)]

def test_station_independence():
    test_tasks = [Task(id=1,arrival_time=1,service_time=3),
                  Task(id=2,arrival_time=2,service_time=3),
                  Task(id=3,arrival_time=10,service_time=1)]
    test_station = Station()
    test_station_second = Station()
    results_a = run_station(test_tasks,test_station)
    results_b = run_station(test_tasks,test_station_second)
    assert results_a == results_b
    assert test_station.server_free_time == 11.0
