# Machine Learning for Ultrasonic Flow Meters

*David A. Sheen*

*Material Data Division, National Institute of Standards and Technology*

## How to use this repo

1. Install the PyChemAuth environment using `install-env.sh`. This assumes you are using UV. The requirements file is located in `pychemauth-reqs.txt`.

2. 
   1. Explore the notebook `vmpf runner - combined process - dataset 1+3.ipynb` to understand how the code generates and fits the models for the process data set.
   2. Explore the `vmpf_runner.py` script to understand how the code fits the diagnostic data set (note: this code does a sweep over a variable selection hyperparameter).

3. Explore the notebooks `analysis combined process dataset 1+3.ipynb` and `analysis combined diagnostic dataset 2+4 - variable selection.ipynb` to see the analysis of the models.

