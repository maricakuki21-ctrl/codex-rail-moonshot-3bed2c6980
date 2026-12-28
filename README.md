# Moonshot railway solver

This AI-assisted entry builds a railway from the population cells and peaks supplied by the Taskmarket Moonshot challenge. It uses a minimum spanning tree, adds links to remove peak-separating bridges and reduce detours, then adds short connections toward population clusters.

Run with Python 3.12 and NumPy, SciPy, and NetworkX.

```sh
python entry.py city.json network.json
```

The solver reads only the supplied city file and writes the network to the requested output path. It uses the same procedure for every city.

The challenge kit and its data are maintained by the challenge author. This repository contains only the solver and these instructions.
