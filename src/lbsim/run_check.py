import matplotlib.pyplot as plt
import sys

from mm1 import (
    ExperimentConfig, 
    LoadPoint, 
    ModelSpecification, 
    tasks_service_time_generator, 
    collect_results, 
    task_entry_time_generator, 
    check_theory, 
    theory_mm1,
    tasks_service_time_static,
    theory_md1,
    check_utilization,
    plot_data,
    format_data
)
from test_mm1 import (
    test_one_seed,
    test_service_rate,
    test_warmup_fraction,
    test_arrival_rate,
    test_n_tasks,
    test_stability,
    test_check_theory,
    test_collect_results,
    test_run_VM,
)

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

def main():
    test_one_seed()
    test_service_rate()
    test_warmup_fraction()
    test_arrival_rate()
    test_n_tasks()
    test_stability()
    test_check_theory()
    results = data_temporary()
    check_utilization(0.7,1.0,100000,seeds=[1,2,3,4,5,6,7],entry_time_generator=task_entry_time_generator,service_time_generator=tasks_service_time_generator,tolerance=0.01)
    test_collect_results()
    test_run_VM()
    plot_data(results=results, model="MM1",theory=theory_mm1)
    plot_data(results=results, model="MD1",theory=theory_md1)
    table = format_data(results)
    [print(f"{t}") for t in table ]
    check_theory(results)
    print("Testy zakonczone powodzeniem")
    plt.show()


if __name__ == "__main__":
    sys.exit(main())

