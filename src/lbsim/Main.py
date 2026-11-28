import random
import statistics
import math
import sys
from dataclasses import dataclass
from collections.abc import Callable

@dataclass(frozen=True)
class ResultRecord:
    model: str
    arrival_rate: float
    theory: float
    mean: float
    std_dev: float
    n_tasks: int
    seeds_number: int
    matches_theory: bool

@dataclass(frozen=True)
class ModelSpecification:
    name: str
    service_time_generator: Callable[[int,float,random.Random],list[float]]
    theory_function: Callable[[float,float],float]

@dataclass(frozen=True)
class ExperimentConfig:
    n_seeds: int
    service_rate: float
    warmup_fraction: float = 0.1

@dataclass(frozen=True)
class LoadPoint:
    arrival_rate: float
    n_tasks: int


def run_VM(entrance_moment, service_time):
    server_realise_time = 0
    in_system_time = []
    waiting_time = []
    for entrance, service_last in zip(entrance_moment,service_time):
        start_service = max(server_realise_time, entrance)
        end_service = start_service+service_last
        server_realise_time = end_service
        in_system_time.append(end_service-entrance)
        waiting_time.append(start_service-entrance)
    return in_system_time,waiting_time

def task_entry_time_generator(n_tasks,arrival_rate,rng):
    times = []
    time_of_entry = 0.0
    for _ in range(n_tasks):
        time_of_entry += rng.expovariate(arrival_rate)
        times.append(time_of_entry)
    return times

def tasks_service_time_generator(n_tasks,service_rate,rng):
    times = []
    for _ in range(n_tasks):
        times.append(rng.expovariate(service_rate))
    return times

def tasks_service_time_static(n_tasks,service_rate,rng): #rng is unused, but signature of functiom must be the same as in other generator
    times = []
    for _ in range(n_tasks):
        times.append(1/service_rate)
    return times

def test_run_VM():
    assert run_VM([1,2,10], [3,3,1]) == ([3, 5, 1], [0, 2, 0])
    assert run_VM([1,4,5,7], [1,3,2,4]) == ([1, 3, 4, 6], [0, 0, 2, 2])

def experiment(arrival_rate, service_rate, n_tasks, seed, entry_time_generator, service_time_generator,warmup_fraction):
    local_rng = random.Random(seed)
    times_in_system, _ = run_VM(
        entry_time_generator(n_tasks,arrival_rate,local_rng),
        service_time_generator(n_tasks,service_rate,local_rng))
    return statistics.mean(times_in_system[int(warmup_fraction*n_tasks):])

def theory_mm1(arrival_rate, service_rate):
    return 1/(service_rate-arrival_rate)

def theory_md1(arrival_rate, service_rate):
    return (1/(service_rate) + arrival_rate/(2*service_rate*service_rate*(1-(arrival_rate/service_rate))))

def if_results_match_theory(mean,std_dev,theory,n_seeds):
    return abs(theory-mean) <= 2*std_dev/math.sqrt(n_seeds)


def collect_results(entry_time_generator, load_points, models, experiment_config):
    results = []
    for point in load_points:
        for model in models:
            raw_results = [experiment(point.arrival_rate, 
                                    experiment_config.service_rate,
                                    point.n_tasks,
                                    seed, 
                                    entry_time_generator, 
                                    model.service_time_generator, 
                                    experiment_config.warmup_fraction) for seed in range(experiment_config.n_seeds)]
            mean = statistics.mean(raw_results)
            std_dev = statistics.stdev(raw_results)
            theory = model.theory_function(point.arrival_rate,experiment_config.service_rate)
            results.append(ResultRecord(model=model.name,
                                        arrival_rate=point.arrival_rate,
                                        theory=theory,
                                        mean=mean,
                                        std_dev=std_dev,
                                        n_tasks=point.n_tasks,
                                        seeds_number=experiment_config.n_seeds,
                                        matches_theory=if_results_match_theory(mean,std_dev,theory,experiment_config.n_seeds)))
    return results


def test_collect_results():
    config = ExperimentConfig(n_seeds=10,service_rate=1.0)
    points = [LoadPoint(n_tasks=100000,arrival_rate=0.7)]
    models = [ModelSpecification("MM1",tasks_service_time_generator,theory_mm1),
              ModelSpecification("MD1",tasks_service_time_static,theory_md1)] 
    results = collect_results(entry_time_generator=task_entry_time_generator,load_points=points,models=models,experiment_config=config)
    assert len(results) == 2
    assert results[0].model == "MM1"
    assert results[1].model == "MD1"
    assert results[0].mean == 3.32780839094988

def main():
    test_run_VM()
    test_collect_results()
    print("Testy zakonczone powodzeniem")


if __name__ == "__main__":
    sys.exit(main())

