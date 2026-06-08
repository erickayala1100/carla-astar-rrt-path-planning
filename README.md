\# CARLA A\* vs RRT Path Planning Project



\## Project Description



This project compares A\* and Rapidly-exploring Random Tree (RRT) path planning algorithms in the CARLA autonomous driving simulator. The goal is to evaluate both algorithms using path length, computation time, success rate, and path smoothness across multiple static obstacle layouts.



\## Team Members



\- Erick Ayala

\- Jonathan Chavez



\## Simulation Environment



\- CARLA 0.9.16

\- Python

\- Town03 map

\- 2D occupancy grid planning environment

\- CARLA debug visualization



\## Algorithms



\### A\*

A\* is a deterministic grid-based path planning algorithm. It uses a cost function and heuristic to search for a low-cost path from the start point to the goal point.



\### RRT

RRT is a stochastic sampling-based path planning algorithm. It randomly samples points in free space and grows a tree from the start point toward the goal.



\## Evaluation Method



Five static obstacle layouts were tested. A\* was run once per layout, while RRT was run ten times per layout because it depends on random sampling.



The algorithms were evaluated using:



\- Path length

\- Computation time

\- Success rate

\- Path smoothness



\## Project Files



\- `scripts/test\_astar\_rrt.py`  

&#x20; Initial test script for A\* and RRT path planning.



\- `scripts/run\_final\_experiment.py`  

&#x20; Final experiment script that runs all five obstacle layouts, saves CSV results, generates plots, and visualizes one layout in CARLA.



\- `results/final\_results.csv`  

&#x20; Raw results from all planner runs.



\- `results/summary\_results.csv`  

&#x20; Summary statistics for A\* and RRT.



\- `results/figures/`  

&#x20; Generated path planning and summary plots.



\## How to Run



1\. Start CARLA:



```powershell

cd C:\\CARLA\_0.9.16

.\\CarlaUE4.exe -quality-level=Low -windowed -ResX=1280 -ResY=720

