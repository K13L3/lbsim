import random
import statistics
import math
import sys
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

def data_temporary():
    config = ExperimentConfig(n_seeds=10,service_rate=1.0)
    points = [LoadPoint(n_tasks=100000,arrival_rate=0.3),
              LoadPoint(n_tasks=100000,arrival_rate=0.5),
              LoadPoint(n_tasks=100000,arrival_rate=0.7),
              LoadPoint(n_tasks=1000000,arrival_rate=0.9)]
    models = [ModelSpecification("MM1",tasks_service_time_generator,theory_mm1),
              ModelSpecification("MD1",tasks_service_time_static,theory_md1)] 
    results = collect_results(entry_time_generator=task_entry_time_generator,load_points=points,models=models,experiment_config=config)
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

def assert_riser(exception_type, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except exception_type:
        pass
    else: raise AssertionError(f"{exception_type} should be raised")

def test_one_seed():
    assert_riser(exception_type=ValueError, function=ExperimentConfig, n_seeds=1, service_rate=1.0)

def test_service_rate():
    assert_riser(exception_type=ValueError,function=ExperimentConfig, n_seeds=5, service_rate=0)

def test_warmup_fraction():
    assert_riser(exception_type=ValueError,function=ExperimentConfig, n_seeds=5,service_rate=1.0,warmup_fraction=1.0)

def test_arrival_rate():
    assert_riser(exception_type=ValueError,function=LoadPoint, arrival_rate=0, n_tasks=10)

def test_n_tasks():
    assert_riser(exception_type=ValueError,function=LoadPoint, arrival_rate=0.4, n_tasks=0)

def test_stability():
    config = ExperimentConfig(n_seeds=3,service_rate=1.0)
    points = [LoadPoint(n_tasks=1000,arrival_rate=1.0)]
    models = [ModelSpecification("MM1",tasks_service_time_generator,theory_mm1)] 
    try:
        results = collect_results(entry_time_generator=task_entry_time_generator,load_points=points,models=models,experiment_config=config)
    except ValueError:
        pass
    else: raise AssertionError("Arrival rate >= service rate, ValueException should be raised")

def test_check_theory():
    test = [ResultRecord(model="Test",arrival_rate=0.4,theory=2.0,mean=3.1,std_dev=1.0,n_tasks=100,n_seeds=4),ResultRecord(model="Test",arrival_rate=0.4,theory=2.0,mean=2.9,std_dev=1.0,n_tasks=100,n_seeds=4)]
    try:
        check_theory(test)
    except AssertionError:
        pass
    else: raise AssertionError("AssertionError should be raised, invalid ResultRecord")

def main():
    test_one_seed()
    test_service_rate()
    test_warmup_fraction()
    test_arrival_rate()
    test_n_tasks()
    test_stability()
    test_check_theory()
    # results = data_temporary()
    # check_utilization(0.7,1.0,100000,seeds=[1,2,3,4,5,6,7],entry_time_generator=task_entry_time_generator,service_time_generator=tasks_service_time_generator,tolerance=0.01)
    # test_collect_results()
    # test_run_VM()
    # plot_data(results=results, model="MM1",theory=theory_mm1)
    # plot_data(results=results, model="MD1",theory=theory_md1)
    # table = format_data(results)
    # [print(f"{t}") for t in table ]
    # check_theory(results)
    # print("Testy zakonczone powodzeniem")
    # plt.show()


if __name__ == "__main__":
    sys.exit(main())

