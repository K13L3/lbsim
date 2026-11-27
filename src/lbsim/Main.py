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
    standard_deviation: float
    task_number: int
    seeds_number: int
    matches_theory: bool

@dataclass(frozen=True)
class ModelSpecification:
    model_name: str
    service_time_generator: Callable[[int,float,random.Random],list[float]]
    theory_function: Callable[[float,float],float]

@dataclass(frozen=True)
class ExperimentConfig:
    seed_number: int
    service_rate: float
    warmup_fraction: float = 0.1

@dataclass(frozen=True)
class LoadPoint:
    arrival_rate: float
    task_number: int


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

def task_entry_time_generator(task_number,arrival_rate,rng):
    times = []
    time_of_entry = 0.0
    for _ in range(task_number):
        time_of_entry += rng.expovariate(arrival_rate)
        times.append(time_of_entry)
    return times

def tasks_service_time_generator(task_number,service_rate,rng):
    times = []
    for _ in range(task_number):
        times.append(rng.expovariate(service_rate))
    return times

def tasks_service_time_static(task_number,service_rate,rng): #rng is unused, but signature of functiom must be the same as in other generator
    times = []
    for _ in range(task_number):
        times.append(1/service_rate)
    return times

def test_run_VM():
    assert run_VM([1,2,10], [3,3,1]) == ([3, 5, 1], [0, 2, 0])
    assert run_VM([1,4,5,7], [1,3,2,4]) == ([1, 3, 4, 6], [0, 0, 2, 2])

def experiment(arrival_rate, service_rate, task_number, seed, entry_time_generation, service_time_generation,warmup_fraction):
    local_rng = random.Random(seed)
    times_in_system, _ = run_VM(
        entry_time_generation(task_number,arrival_rate,local_rng),
        service_time_generation(task_number,service_rate,local_rng))
    return statistics.mean(times_in_system[int(warmup_fraction*task_number):])

def theory_mm1(arrival_rate, service_rate):
    return 1/(service_rate-arrival_rate)

def theory_md1(arrival_rate, service_rate):
    return (1/(service_rate) + arrival_rate/(2*service_rate*service_rate*(1-(arrival_rate/service_rate))))

def if_results_match_theory(mean,stdeviation,theory,n_seeds):
    return abs(theory-mean) <= 2*stdeviation/math.sqrt(n_seeds)


def collect_results(entry_time_generator, load_points, models, experiment_config):
    results = []
    for point in load_points:
        for model in models:
            raw_results = [experiment(point.arrival_rate, 
                                    experiment_config.service_rate,
                                    point.task_number,
                                    seed, 
                                    entry_time_generator, 
                                    model.service_time_generator, 
                                    experiment_config.warmup_fraction) for seed in range(experiment_config.seed_number)]
            mean = statistics.mean(raw_results)
            stdeviation = statistics.stdev(raw_results)
            theory = model.theory_function(point.arrival_rate,experiment_config.service_rate)
            results.append(ResultRecord(model=model.model_name,
                                        arrival_rate=point.arrival_rate,
                                        theory=theory,
                                        mean=mean,
                                        standard_deviation=stdeviation,
                                        task_number=point.task_number,
                                        seeds_number=experiment_config.seed_number,
                                        matches_theory=if_results_match_theory(mean,stdeviation,theory,experiment_config.seed_number)))
    return results


def test_collect_results():
    config = ExperimentConfig(seed_number=10,service_rate=1.0)
    points = [LoadPoint(task_number=100000,arrival_rate=0.7)]
    models = [ModelSpecification("MM1",tasks_service_time_generator,theory_mm1),
              ModelSpecification("MD1",tasks_service_time_static,theory_md1)] 
    results = collect_results(entry_time_generator=task_entry_time_generator,load_points=points,models=models,experiment_config=config)
    print(results)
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

