# brain-signature

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Neural "signature" classification project.

## Setup

Use `make requirements` to configure Conda environment.


## Procedure
Todo: convert to make

```
conda activate brain_signature

cd brain_signature
python data.py
```

For task in {mid, sst, nback}:

```
cd ../slurm/

python fit_neuralsig.py {task}
python fit_behavioral.py {task}
```

```
produce_plots.py
```

For reports:

```
cd ..
quarto render
```