import os

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from CSCG_helpers import Plotting, Reasoning
from experiment import Experiment
from rooms import DONUT, GRANULAR_ROOM, SIMPLE_GRANULAR_ROOM, MAZE, MAZE_MINI


if __name__ == "__main__":
    exp = Experiment(
        name="maze_mini",
        room=MAZE_MINI,
        plan_method=Reasoning.STP5_1,
        n_clones=30,
        retrain_model=False,
        seq_length=15000,
        wavefront_steps=50,
        planning_steps=50,
    )

    exp.run()

    output_file = os.path.join("figures", f"{exp.name}-graph.png")
    Plotting.plot_graph(
        exp.model,
        exp.observations,
        exp.actions,
        output_file=output_file,
        states=exp.decoded_states,
        flip = True,
        rotation=.9
    )
    image = mpimg.imread(output_file)
    fig, ax = plt.subplots()
    ax.axis("off")
    ax.imshow(image)
    plt.show()