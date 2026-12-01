import random
import statistics
import math
import matplotlib.pyplot as plt
from dataclasses import dataclass
from collections.abc import Callable


CI_MULTIPLIER  = 2.0


@dataclass(frozen=True)
class ResultRecord:
    model: str
    arrival_rate: float
    theory: float
    mean: float
    std_dev: float
    n_tasks: int
    n_seeds: int

    @property
    def matches_theory(self) -> bool:
        return abs(self.theory-self.mean) <= CI_MULTIPLIER*self.std_dev/math.sqrt(self.n_seeds)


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

    def __post_init__(self):
        if self.n_seeds < 2:
            raise ValueError('Seed number must be greather or equal 2')
        if self.service_rate <=0:
            raise ValueError('Service rate needs to be greather than 0')
        if 0 > self.warmup_fraction or 1 <= self.warmup_fraction:
            raise ValueError('Warmup fraction need to be fraction')


@dataclass(frozen=True)
class LoadPoint:
    arrival_rate: float
    n_tasks: int

    def __post_init__(self):
        if self.arrival_rate <= 0:
            raise ValueError('Arrival rate needs to be greather than 0')
        if self.n_tasks <= 0:
            raise ValueError('Number of tasks needs to be greather than 0')

@dataclass(frozen=True)
class Task:
    id: int
    arrival_time: float
    service_time: float

    def __post_init__(self):
        if self.arrival_time <0:
            raise ValueError("Arrival time < 0")
        if self.service_time <= 0:
            raise ValueError("Service time <= 0")

@dataclass(frozen=True)
class TaskResult:
    task: Task
    start_service: float
    end_service: float

    def __post_init__(self):
        if self.end_service <= self.start_service:
            raise ValueError("Service can't end before it starts")
        if self.start_service < self.task.arrival_time:
            raise ValueError("Service can't start before it arrives")

    @property
    def in_system_time(self) -> float:
        return self.end_service - self.task.arrival_time

    @property
    def waiting_time(self) -> float:
        return self.start_service - self.task.arrival_time


class Station():
    server_free_time: float

    def __init__(self):
        self.server_free_time = 0.0

    def serve(self, task):
        start_service= max(self.server_free_time, task.arrival_time)
        end_service = start_service + task.service_time
        self.server_free_time = end_service
        result = TaskResult(task=task, 
                            start_service= start_service,
                            end_service= end_service)
        return result

    
def run_station (tasks,station):
    results = []
    for task in tasks:
        results.append(station.serve(task))
    return results

def build_tasks(task_entry_time_generator,task_service_time_generator, seed, n_tasks, arrival_rate, service_rate):
    rng = random.Random(seed)
    entries = task_entry_time_generator(n_tasks, arrival_rate, rng)
    services = task_service_time_generator(n_tasks, service_rate, rng)
    id_count = 0
    tasks = []
    for entry, service in zip(entries,services):
        tasks.append(Task(id=id_count,arrival_time=entry,service_time=service))
        id_count += 1
    return tasks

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


def build_record(point, model, experiment_config, entry_time_generator):
    if point.arrival_rate >= experiment_config.service_rate:
        raise ValueError('Arrival rate cant be greather than service rate')
    raw_results = [experiment(arrival_rate=point.arrival_rate,
                              service_rate=experiment_config.service_rate,
                              n_tasks=point.n_tasks,
                              seed=seed,
                              entry_time_generator=entry_time_generator,
                              service_time_generator=model.service_time_generator,
                              warmup_fraction=experiment_config.warmup_fraction) for seed in range(experiment_config.n_seeds)]
    mean = statistics.mean(raw_results)
    std_dev = statistics.stdev(raw_results)
    theory = model.theory_function(point.arrival_rate,experiment_config.service_rate)
    return ResultRecord(model=model.name,
                        arrival_rate=point.arrival_rate,
                        theory=theory,
                        mean=mean,
                        std_dev=std_dev,
                        n_tasks=point.n_tasks,
                        n_seeds=experiment_config.n_seeds)


def collect_results(entry_time_generator, load_points, models, experiment_config):
    results = []
    for point in load_points:
        for model in models:
            results.append(build_record(point=point,
                                        model=model,
                                        experiment_config=experiment_config,
                                        entry_time_generator=entry_time_generator))
    return results


def measure_utilization(arrival_rate, service_rate, n_tasks, seed, entry_time_generator, service_time_generator):
    local_rng = random.Random(seed)
    entry_times = entry_time_generator(n_tasks,arrival_rate,local_rng)
    service_times = service_time_generator(n_tasks,service_rate,local_rng)
    times_in_system, _ = run_VM(
        entrance_moment=entry_times,
        service_time=service_times
        )
    end_service_time = times_in_system[-1] + entry_times[-1]
    experimental_ut = sum(service_times)/end_service_time
    return experimental_ut


def check_utilization(arrival_rate, service_rate, n_tasks, seeds, entry_time_generator, service_time_generator, tolerance):
    theoretical_ut = arrival_rate/service_rate
    for seed in seeds:
        experimental_ut = measure_utilization(arrival_rate, service_rate, n_tasks, seed, entry_time_generator, service_time_generator)
        if abs(theoretical_ut - experimental_ut)>= tolerance:
            raise AssertionError(f"Inappropriate utilization, seed:{seed}, experimental utilization:{experimental_ut}, rho:{theoretical_ut}")
    return True


def plot_data(results,model,theory):
    lambdas = [0.05 +i*0.018 for i in range(50)]
    theory_values = [theory(lambdas[i],1.0) for i in range(len(lambdas))]
    x, y = extract_model_data(results,model)
    err = calculate_error(results,model)
    plt.errorbar(x,y,yerr=err,fmt="o",label=f"Experimental {model}")
    plt.plot(lambdas,theory_values, label=f"{model}")
    plt.legend()


def extract_model_data(results, model):
    return [r.arrival_rate for r in results if r.model == model],[r.mean for r in results if r.model == model]


def calculate_error(results, model):
    return [r.std_dev/math.sqrt(r.n_seeds) for r in results if r.model == model]


def format_data(results):
    table = []
    for r in results:
        table.append(f'{r.model}, {r.arrival_rate}, {r.theory:.5f}, {r.mean:.5f}, {r.std_dev:.5f}, {r.n_tasks}, {r.n_seeds}, {r.matches_theory}')
    return table   


def check_theory(results):
    for r in results:
        if not r.matches_theory:
            raise AssertionError(f"Results does not match theory! model:{r.model}, {r.arrival_rate}, {r.theory:.5f}, {r.mean:.5f}, {r.std_dev:.5f}, {r.n_tasks}, {r.n_seeds}")