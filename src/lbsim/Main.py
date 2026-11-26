import random
import statistics
import math
import sys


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

def if_results_match_theory(mean,stdeviation,theory,n_seed):
    return abs(theory-mean) <= 2*stdeviation/math.sqrt(n_seed)
  
def main():
    test_run_VM()
    n_seeds = 10
    experiment_parameters = zip((tasks_service_time_generator,tasks_service_time_static),(theory_mm1,theory_md1))
    for service_generator, theory_function in experiment_parameters:
        print("λ        | teoria        | średnia     | odch.       | OK")
        for arrival_rate, task_number in [(0.3,100000),(0.5,100000),(0.7,100000),(0.9,1000000),]:
            results = []
            for seed in range(n_seeds):
                results.append(experiment(arrival_rate,1.0,task_number,seed,task_entry_time_generator,service_generator,0.1))
            mean = statistics.mean(results)
            stdeviation = statistics.stdev(results)
            theory = theory_function(arrival_rate,1.0)
            print(f"{arrival_rate:.3f}      {theory:.5f}        {mean:.5f}      {stdeviation:.5f}        {if_results_match_theory(mean,stdeviation,theory,n_seeds)}")
            assert if_results_match_theory(mean,stdeviation,theory,n_seeds) == True
    print("Testy zakonczone powodzeniem")
if __name__ == "__main__":
    sys.exit(main())

