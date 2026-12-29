from experiment import Experiment
from CSCG_helpers import Reasoning, Plotting
from matplotlib import pyplot as plt

# for experiment_name in Experiment.list_experiments():
#     print(f"- {experiment_name}")

# Experiment.comparison(["loop", "dloop"])

from rooms import MAZE, MAZE_MINI

if __name__ == "__main__":
    exp = Experiment.get("maze_mini")

    # fig, ax, _ = Plotting.plot_room(exp.room)
    # ax.set_axis_off()
    # fig.savefig("figures/maze_mini-room.svg", bbox_inches="tight", transparent=True)

    # Training walk, steps 19-28, as a GIF for the slides (exp.walk(19, 29) steps through it with keys instead)
    # exp.walk(19, 29, mode="animate", output_file="figures/maze_mini-walk.gif", step_duration=1.0, dpi=250)

    Plotting.plot_transition_matrix(exp.model, output_file="figures/maze_mini-transition_matrix.svg")

    # exp.starts = [53]
    # exp.targets = [38]
    # exp.visualize(
    #     plan_method = Reasoning.STP5_1
    # )
    
    # plt.show()
