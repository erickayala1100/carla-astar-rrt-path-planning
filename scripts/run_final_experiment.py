import carla
import time
import math
import random
import heapq
import csv
import os
import statistics
import matplotlib.pyplot as plt


# ============================================================
# Final Project: A* vs RRT Path Planning in CARLA
# Team: Erick Ayala and Jonathan Chavez
# ============================================================

GRID_WIDTH = 100
GRID_HEIGHT = 100

START = (10, 10)
GOAL = (90, 85)

RRT_TRIALS = 10

RESULTS_DIR = "results"
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ============================================================
# Five obstacle layouts
# Each obstacle is a rectangle: (x_min, y_min, x_max, y_max)
# ============================================================

LAYOUTS = {
    "layout_1": [
        (25, 20, 35, 70),
        (50, 10, 60, 45),
        (65, 55, 80, 65),
    ],
    "layout_2": [
        (20, 20, 35, 80),
        (50, 10, 62, 55),
        (70, 65, 85, 75),
    ],
    "layout_3": [
        (25, 25, 75, 35),
        (25, 60, 75, 70),
        (45, 35, 55, 60),
    ],
    "layout_4": [
        (30, 0, 42, 45),
        (30, 60, 42, 100),
        (60, 25, 75, 75),
    ],
    "layout_5": [
        (20, 20, 30, 40),
        (40, 35, 55, 55),
        (65, 55, 85, 75),
        (45, 75, 60, 90),
    ],
}


# ============================================================
# Grid helper functions
# ============================================================

def create_grid(obstacles):
    """
    Creates a 2D occupancy grid.
    0 = free space
    1 = obstacle
    """
    grid = [[0 for _ in range(GRID_WIDTH)] for _ in range(GRID_HEIGHT)]

    for x_min, y_min, x_max, y_max in obstacles:
        for y in range(y_min, y_max):
            for x in range(x_min, x_max):
                if 0 <= x < GRID_WIDTH and 0 <= y < GRID_HEIGHT:
                    grid[y][x] = 1

    return grid


def is_free(grid, point):
    x, y = point

    if x < 0 or x >= GRID_WIDTH or y < 0 or y >= GRID_HEIGHT:
        return False

    return grid[y][x] == 0


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def path_length(path):
    if path is None or len(path) < 2:
        return 0.0

    total = 0.0

    for i in range(len(path) - 1):
        total += distance(path[i], path[i + 1])

    return total


def path_smoothness(path):
    """
    Smoothness metric based on total heading angle change.
    Smaller value means smoother path.
    """
    if path is None or len(path) < 3:
        return 0.0

    total_angle_change = 0.0

    for i in range(1, len(path) - 1):
        p0 = path[i - 1]
        p1 = path[i]
        p2 = path[i + 1]

        angle1 = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        angle2 = math.atan2(p2[1] - p1[1], p2[0] - p1[0])

        angle_diff = abs(angle2 - angle1)

        if angle_diff > math.pi:
            angle_diff = 2 * math.pi - angle_diff

        total_angle_change += angle_diff

    return total_angle_change


# ============================================================
# A* planner
# ============================================================

def astar(grid, start, goal):
    moves = [
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1)
    ]

    open_set = []
    heapq.heappush(open_set, (0, start))

    came_from = {}
    g_score = {start: 0}

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            return reconstruct_path(came_from, current)

        for dx, dy in moves:
            neighbor = (current[0] + dx, current[1] + dy)

            if not is_free(grid, neighbor):
                continue

            step_cost = math.hypot(dx, dy)
            tentative_g = g_score[current] + step_cost

            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g

                f_score = tentative_g + distance(neighbor, goal)
                heapq.heappush(open_set, (f_score, neighbor))

    return None


def reconstruct_path(came_from, current):
    path = [current]

    while current in came_from:
        current = came_from[current]
        path.append(current)

    path.reverse()
    return path


# ============================================================
# RRT planner
# ============================================================

class RRTNode:
    def __init__(self, point, parent=None):
        self.point = point
        self.parent = parent


def collision_free_line(grid, p1, p2):
    x1, y1 = p1
    x2, y2 = p2

    steps = int(max(abs(x2 - x1), abs(y2 - y1)))

    if steps == 0:
        return is_free(grid, p1)

    for i in range(steps + 1):
        t = i / steps

        x = round(x1 + t * (x2 - x1))
        y = round(y1 + t * (y2 - y1))

        if not is_free(grid, (x, y)):
            return False

    return True


def nearest_node(nodes, sample):
    return min(nodes, key=lambda node: distance(node.point, sample))


def steer(from_point, to_point, step_size):
    d = distance(from_point, to_point)

    if d <= step_size:
        return to_point

    theta = math.atan2(to_point[1] - from_point[1], to_point[0] - from_point[0])

    new_x = round(from_point[0] + step_size * math.cos(theta))
    new_y = round(from_point[1] + step_size * math.sin(theta))

    return (new_x, new_y)


def rrt(
    grid,
    start,
    goal,
    max_iter=2500,
    step_size=4,
    goal_sample_rate=0.10,
    goal_threshold=5
):
    nodes = [RRTNode(start)]

    for _ in range(max_iter):
        if random.random() < goal_sample_rate:
            sample = goal
        else:
            sample = (
                random.randint(0, GRID_WIDTH - 1),
                random.randint(0, GRID_HEIGHT - 1)
            )

        if not is_free(grid, sample):
            continue

        nearest = nearest_node(nodes, sample)
        new_point = steer(nearest.point, sample, step_size)

        if not is_free(grid, new_point):
            continue

        if collision_free_line(grid, nearest.point, new_point):
            new_node = RRTNode(new_point, nearest)
            nodes.append(new_node)

            if distance(new_point, goal) <= goal_threshold:
                if collision_free_line(grid, new_point, goal):
                    goal_node = RRTNode(goal, new_node)
                    return extract_rrt_path(goal_node)

    return None


def extract_rrt_path(node):
    path = []

    while node is not None:
        path.append(node.point)
        node = node.parent

    path.reverse()
    return path


# ============================================================
# Plotting functions
# ============================================================

def plot_layout_paths(layout_name, grid, astar_path, rrt_paths):
    plt.figure(figsize=(8, 8))

    obstacle_x = []
    obstacle_y = []

    for y in range(GRID_HEIGHT):
        for x in range(GRID_WIDTH):
            if grid[y][x] == 1:
                obstacle_x.append(x)
                obstacle_y.append(y)

    plt.scatter(obstacle_x, obstacle_y, s=8, label="Obstacles")

    if astar_path:
        ax = [p[0] for p in astar_path]
        ay = [p[1] for p in astar_path]
        plt.plot(ax, ay, linewidth=3, label="A* Path")

    shown = 0
    for path in rrt_paths:
        if path and shown < 3:
            rx = [p[0] for p in path]
            ry = [p[1] for p in path]
            plt.plot(rx, ry, linestyle="--", label=f"RRT Trial {shown + 1}")
            shown += 1

    plt.scatter([START[0]], [START[1]], s=100, marker="o", label="Start")
    plt.scatter([GOAL[0]], [GOAL[1]], s=100, marker="x", label="Goal")

    plt.title(f"A* vs RRT Path Planning - {layout_name}")
    plt.xlabel("Grid X")
    plt.ylabel("Grid Y")
    plt.xlim(0, GRID_WIDTH)
    plt.ylim(0, GRID_HEIGHT)
    plt.grid(True)
    plt.legend()

    save_path = os.path.join(FIGURES_DIR, f"{layout_name}_paths.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved path plot: {save_path}")


def plot_summary(summary_rows):
    layouts = sorted(set(row["layout"] for row in summary_rows))

    astar_lengths = []
    rrt_mean_lengths = []
    astar_times = []
    rrt_mean_times = []

    for layout in layouts:
        astar_row = next(row for row in summary_rows if row["layout"] == layout and row["algorithm"] == "A*")
        rrt_row = next(row for row in summary_rows if row["layout"] == layout and row["algorithm"] == "RRT")

        astar_lengths.append(float(astar_row["mean_path_length"]))
        rrt_mean_lengths.append(float(rrt_row["mean_path_length"]))
        astar_times.append(float(astar_row["mean_computation_time"]))
        rrt_mean_times.append(float(rrt_row["mean_computation_time"]))

    x = range(len(layouts))

    # Path length summary plot
    plt.figure(figsize=(9, 5))
    plt.bar([i - 0.2 for i in x], astar_lengths, width=0.4, label="A*")
    plt.bar([i + 0.2 for i in x], rrt_mean_lengths, width=0.4, label="RRT Mean")
    plt.xticks(list(x), layouts)
    plt.ylabel("Mean Path Length")
    plt.title("Path Length Comparison")
    plt.grid(axis="y")
    plt.legend()

    save_path = os.path.join(FIGURES_DIR, "path_length_summary.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved summary plot: {save_path}")

    # Computation time summary plot
    plt.figure(figsize=(9, 5))
    plt.bar([i - 0.2 for i in x], astar_times, width=0.4, label="A*")
    plt.bar([i + 0.2 for i in x], rrt_mean_times, width=0.4, label="RRT Mean")
    plt.xticks(list(x), layouts)
    plt.ylabel("Mean Computation Time [s]")
    plt.title("Computation Time Comparison")
    plt.grid(axis="y")
    plt.legend()

    save_path = os.path.join(FIGURES_DIR, "computation_time_summary.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved summary plot: {save_path}")


# ============================================================
# CARLA visualization functions
# ============================================================

def connect_to_carla():
    print("Connecting to CARLA...")

    client = carla.Client("localhost", 2000)
    client.set_timeout(30.0)

    print("Loading Town03...")
    world = client.load_world("Town03")

    time.sleep(2)

    print("Connected to CARLA.")
    print("Current map:", world.get_map().name)

    return client, world


def spawn_vehicle(world):
    blueprints = world.get_blueprint_library()
    vehicle_bp = blueprints.filter("vehicle.tesla.model3")[0]
    spawn_points = world.get_map().get_spawn_points()

    spawn_point = spawn_points[0]
    vehicle = world.spawn_actor(vehicle_bp, spawn_point)

    print("Spawned ego vehicle.")
    print("Vehicle location:", vehicle.get_location())

    return vehicle


def grid_to_carla_location(grid_point, origin_location, scale=1.0):
    x, y = grid_point

    return carla.Location(
        x=origin_location.x + x * scale,
        y=origin_location.y + y * scale,
        z=1.0
    )


def draw_grid_path_in_carla(world, path, origin_location, life_time=180.0, thickness=0.2):
    if path is None:
        return

    for i in range(len(path) - 1):
        p1 = grid_to_carla_location(path[i], origin_location)
        p2 = grid_to_carla_location(path[i + 1], origin_location)

        world.debug.draw_line(
            p1,
            p2,
            thickness=thickness,
            life_time=life_time
        )

    start_location = grid_to_carla_location(path[0], origin_location)
    goal_location = grid_to_carla_location(path[-1], origin_location)

    world.debug.draw_point(
        start_location,
        size=0.8,
        life_time=life_time
    )

    world.debug.draw_point(
        goal_location,
        size=1.2,
        life_time=life_time
    )


def draw_obstacles_in_carla(world, origin_location, obstacles, life_time=180.0):
    for obs in obstacles:
        x_min, y_min, x_max, y_max = obs

        center_x = origin_location.x + (x_min + x_max) / 2.0
        center_y = origin_location.y + (y_min + y_max) / 2.0

        extent_x = (x_max - x_min) / 2.0
        extent_y = (y_max - y_min) / 2.0

        box = carla.BoundingBox(
            carla.Location(
                x=center_x,
                y=center_y,
                z=1.0
            ),
            carla.Vector3D(
                x=extent_x,
                y=extent_y,
                z=1.0
            )
        )

        world.debug.draw_box(
            box,
            carla.Rotation(),
            thickness=0.2,
            life_time=life_time
        )


def visualize_one_layout_in_carla(world, vehicle, layout_name, obstacles, astar_path, rrt_paths):
    print(f"\nVisualizing {layout_name} in CARLA...")

    vehicle_location = vehicle.get_location()

    draw_obstacles_in_carla(world, vehicle_location, obstacles, life_time=180.0)

    print("Drawing A* path in CARLA...")
    draw_grid_path_in_carla(
        world,
        astar_path,
        vehicle_location,
        life_time=180.0,
        thickness=0.25
    )

    print("Drawing first RRT path in CARLA...")
    first_rrt_path = None

    for path in rrt_paths:
        if path is not None:
            first_rrt_path = path
            break

    if first_rrt_path is not None:
        draw_grid_path_in_carla(
            world,
            first_rrt_path,
            vehicle_location,
            life_time=180.0,
            thickness=0.15
        )

    spectator = world.get_spectator()
    spectator.set_transform(
        carla.Transform(
            carla.Location(
                x=vehicle_location.x + 50,
                y=vehicle_location.y + 50,
                z=120
            ),
            carla.Rotation(
                pitch=-90,
                yaw=0,
                roll=0
            )
        )
    )


# ============================================================
# Experiment functions
# ============================================================

def run_single_layout(layout_name, obstacles):
    print("\n======================================================")
    print(f"Running experiment for {layout_name}")
    print("======================================================")

    grid = create_grid(obstacles)

    raw_rows = []
    rrt_paths = []

    # ----------------------------
    # A*
    # ----------------------------
    start_time = time.perf_counter()
    astar_path = astar(grid, START, GOAL)
    astar_time = time.perf_counter() - start_time

    astar_success = astar_path is not None
    astar_len = path_length(astar_path)
    astar_smooth = path_smoothness(astar_path)

    print("A* success:", astar_success)
    print("A* length:", round(astar_len, 2))
    print("A* time:", round(astar_time, 6))
    print("A* smoothness:", round(astar_smooth, 4))

    raw_rows.append({
        "layout": layout_name,
        "algorithm": "A*",
        "trial": 1,
        "success": astar_success,
        "path_length": astar_len,
        "computation_time": astar_time,
        "smoothness": astar_smooth
    })

    # ----------------------------
    # RRT
    # ----------------------------
    for trial in range(1, RRT_TRIALS + 1):
        random.seed(1000 * (list(LAYOUTS.keys()).index(layout_name) + 1) + trial)

        start_time = time.perf_counter()
        rrt_path = rrt(grid, START, GOAL)
        rrt_time = time.perf_counter() - start_time

        rrt_success = rrt_path is not None
        rrt_len = path_length(rrt_path)
        rrt_smooth = path_smoothness(rrt_path)

        rrt_paths.append(rrt_path)

        print(
            f"RRT trial {trial}: "
            f"success={rrt_success}, "
            f"length={rrt_len:.2f}, "
            f"time={rrt_time:.6f}, "
            f"smoothness={rrt_smooth:.4f}"
        )

        raw_rows.append({
            "layout": layout_name,
            "algorithm": "RRT",
            "trial": trial,
            "success": rrt_success,
            "path_length": rrt_len,
            "computation_time": rrt_time,
            "smoothness": rrt_smooth
        })

    plot_layout_paths(layout_name, grid, astar_path, rrt_paths)

    return raw_rows, astar_path, rrt_paths


def summarize_results(raw_rows):
    summary_rows = []

    layouts = sorted(set(row["layout"] for row in raw_rows))

    for layout in layouts:
        for algorithm in ["A*", "RRT"]:
            rows = [
                row for row in raw_rows
                if row["layout"] == layout and row["algorithm"] == algorithm
            ]

            successes = [row for row in rows if row["success"]]
            success_rate = len(successes) / len(rows) if rows else 0.0

            lengths = [row["path_length"] for row in successes]
            times = [row["computation_time"] for row in rows]
            smoothness_values = [row["smoothness"] for row in successes]

            mean_length = statistics.mean(lengths) if lengths else 0.0
            var_length = statistics.variance(lengths) if len(lengths) > 1 else 0.0

            mean_time = statistics.mean(times) if times else 0.0
            var_time = statistics.variance(times) if len(times) > 1 else 0.0

            mean_smoothness = statistics.mean(smoothness_values) if smoothness_values else 0.0
            var_smoothness = statistics.variance(smoothness_values) if len(smoothness_values) > 1 else 0.0

            summary_rows.append({
                "layout": layout,
                "algorithm": algorithm,
                "number_of_trials": len(rows),
                "success_rate": success_rate,
                "mean_path_length": mean_length,
                "variance_path_length": var_length,
                "mean_computation_time": mean_time,
                "variance_computation_time": var_time,
                "mean_smoothness": mean_smoothness,
                "variance_smoothness": var_smoothness
            })

    return summary_rows


def save_raw_results(raw_rows):
    csv_path = os.path.join(RESULTS_DIR, "final_results.csv")

    with open(csv_path, "w", newline="") as csvfile:
        fieldnames = [
            "layout",
            "algorithm",
            "trial",
            "success",
            "path_length",
            "computation_time",
            "smoothness"
        ]

        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for row in raw_rows:
            writer.writerow(row)

    print(f"\nSaved raw results to: {csv_path}")


def save_summary_results(summary_rows):
    csv_path = os.path.join(RESULTS_DIR, "summary_results.csv")

    with open(csv_path, "w", newline="") as csvfile:
        fieldnames = [
            "layout",
            "algorithm",
            "number_of_trials",
            "success_rate",
            "mean_path_length",
            "variance_path_length",
            "mean_computation_time",
            "variance_computation_time",
            "mean_smoothness",
            "variance_smoothness"
        ]

        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for row in summary_rows:
            writer.writerow(row)

    print(f"Saved summary results to: {csv_path}")


# ============================================================
# Main
# ============================================================

def main():
    vehicle = None

    all_raw_rows = []
    saved_paths = {}

    try:
        client, world = connect_to_carla()
        vehicle = spawn_vehicle(world)

        for layout_name, obstacles in LAYOUTS.items():
            raw_rows, astar_path, rrt_paths = run_single_layout(layout_name, obstacles)

            all_raw_rows.extend(raw_rows)

            saved_paths[layout_name] = {
                "obstacles": obstacles,
                "astar_path": astar_path,
                "rrt_paths": rrt_paths
            }

        summary_rows = summarize_results(all_raw_rows)

        save_raw_results(all_raw_rows)
        save_summary_results(summary_rows)
        plot_summary(summary_rows)

        # Visualize only layout_1 in CARLA for the video/demo
        visualize_one_layout_in_carla(
            world,
            vehicle,
            "layout_1",
            saved_paths["layout_1"]["obstacles"],
            saved_paths["layout_1"]["astar_path"],
            saved_paths["layout_1"]["rrt_paths"]
        )

        print("\n======================================================")
        print("FINAL EXPERIMENT COMPLETE")
        print("======================================================")
        print("Generated files:")
        print("1. results/final_results.csv")
        print("2. results/summary_results.csv")
        print("3. results/figures/layout_1_paths.png")
        print("4. results/figures/layout_2_paths.png")
        print("5. results/figures/layout_3_paths.png")
        print("6. results/figures/layout_4_paths.png")
        print("7. results/figures/layout_5_paths.png")
        print("8. results/figures/path_length_summary.png")
        print("9. results/figures/computation_time_summary.png")
        print("\nCARLA is showing layout_1 for video recording.")
        print("Keeping CARLA visualization alive for 45 seconds...")

        time.sleep(45)

    finally:
        if vehicle is not None:
            vehicle.destroy()
            print("Destroyed ego vehicle.")


if __name__ == "__main__":
    main()