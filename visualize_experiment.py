from experiment import Experiment
from CSCG_helpers import Reasoning, Plotting
from matplotlib import pyplot as plt

# for experiment_name in Experiment.list_experiments():
#     print(f"- {experiment_name}")

# Experiment.comparison(["loop", "dloop"])

from rooms import MAZE, MAZE_MINI

if __name__ == "__main__":
    exp = Experiment.get("maze_mini")
    exp.starts = [53]
    exp.targets = [38]
    exp.visualize(
        plan_method = Reasoning.STP5_1
    )
    
    plt.show()
