import os
import argparse

from brain_signature.model import BaseTask

from abcd_tools.utils.config_loader import load_yaml

def fit_model(task_name: str, timepoints: list, contrasts: list, 
                filepaths: dict, n_cores: int=-1, complete_cases: bool=False) -> None:
    
    if n_cores < 0:
        try:
            n_jobs = os.environ("SLURM_CPUS_PER_TASK")
        except:
            n_jobs = os.cpu_count()
    else:
        n_jobs = n_cores
    

    task = BaseTask(
        task_name,
        timepoints=timepoints,
        contrasts=contrasts,
        filepaths=filepaths,
        complete_cases=complete_cases
    )

    task.fit_all_models(filepaths, n_jobs)
    task.compute_neural_signature()
    task.compute_iccs()
    task.write_neural_signature()

    if complete_cases:
        append = "_complete_cases"
    else:
        append = ""

    task.save(filepaths, append=append)



def main():

    filepaths = load_yaml("../conf/filepaths.yaml")
    parameters = load_yaml("../conf/parameters.yaml")

    parser = argparse.ArgumentParser(description="Define Neural Signature model.")

    parser.add_argument("task_name", type=str, help="Options: mid, sst, nback")
    parser.add_argument("--timepoints", type=list, default=parameters['timepoints'])
    parser.add_argument("--contrasts", type=list, default=None)
    parser.add_argument("--filepaths", type=dict, default=filepaths)
    parser.add_argument("--n_cores", type=int, default=-1, help="Default: all")
    parser.add_argument("--complete_cases", type=bool, default=False)

    args = parser.parse_args()

    if args.contrasts is None:
        contrasts = parameters[f'{args.task_name}_contrasts']
    else:
        contrasts = args.contrasts

    fit_model(
        args.task_name,
        timepoints=args.timepoints,
        contrasts=contrasts,
        filepaths=args.filepaths,
        n_cores=args.n_cores,
        complete_cases=args.complete_cases
    )


if __name__ == "__main__":
    main()
