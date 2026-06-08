import carla
import time
import math
import random
import heapq
import csv
import os
import matplotlib.pyplot as plt


# ============================================================
# Basic project settings
# ============================================================

GRID_WIDTH = 100
GRID_HEIGHT = 100

START = (10, 10)
GOAL = (90, 85)

RESULTS_DIR = "results"
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)


# ============================================================
# Obstacle layout
# Each obstacle is a rectangle: (x_min, y_min, x_max, y_max)
# ============================================================

OBSTACLES = [
    (25, 20, 35, 70),
    (50, 10, 60, 45),
    (65, 55, 80, 65),
]


# ============================================================
# Grid helper functions
# ============================================================

def create_grid():
    """
    Creates a 2D occupancy grid.
    0 = free space
    1 = obstacle
    """
    grid = [[0 for _ in range(GRID_WIDTH)] for _ in range(GRID_HEIGHT)]

    for x_min, y_min, x_max, y_max in OBSTACLES:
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
    """
    Checks whether the straight line between p1 and p2 is collision-free.
    """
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
    max_iter=2000,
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
# Plotting
# ============================================================

def plot_paths(grid, astar_path, rrt_paths):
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

    for i, path in enumerate(rrt_paths[:3]):
        if path:
            rx = [p[0] for p in path]
            ry = [p[1] for p in path]
            plt.plot(rx, ry, linestyle="--", label=f"RRT Trial {i + 1}")

    plt.scatter([START[0]], [START[1]], s=100, marker="o", label="Start")
    plt.scatter([GOAL[0]], [GOAL[1]], s=100, marker="x", label="Goal")

    plt.title("A* vs RRT Path Planning Test")
    plt.xlabel("Grid X")
    plt.ylabel("Grid Y")
    plt.xlim(0, GRID_WIDTH)
    plt.ylim(0, GRID_HEIGHT)
    plt.grid(True)
    plt.legend()

    save_path = os.path.join(FIGURES_DIR, "astar_rrt_test_paths.png")
    plt.savefig(save_path, dpi=300)
    plt.show()

    print(f"Saved plot to: {save_path}")


# ============================================================
# CARLA connection and visualization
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

    # Put the camera above the vehicle so you can actually see the scene
    spectator = world.get_spectator()
    vehicle_location = vehicle.get_location()

    spectator.set_transform(
        carla.Transform(
            carla.Location(
                x=vehicle_location.x,
                y=vehicle_location.y,
                z=80
            ),
            carla.Rotation(
                pitch=-90,
                yaw=0,
                roll=0
            )
        )
    )

    return vehicle


def grid_to_carla_location(grid_point, origin_location, scale=1.0):
    """
    Converts grid coordinates to CARLA world coordinates.
    This lets us draw the path near the spawned vehicle.
    """
    x, y = grid_point

    return carla.Location(
        x=origin_location.x + x * scale,
        y=origin_location.y + y * scale,
        z=1.0
    )


def draw_grid_path_in_carla(world, path, origin_location, life_time=120.0, thickness=0.2):
    """
    Draws a path in CARLA using debug lines.
    """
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


def draw_obstacles_in_carla(world, origin_location, life_time=120.0):
    """
    Draws the rectangular obstacle regions in CARLA.
    These are visual-only boxes to help you see the planning setup.
    """
    for obs in OBSTACLES:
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


# ============================================================
# Main experiment
# ============================================================

def main():
    vehicle = None

    try:
        client, world = connect_to_carla()
        vehicle = spawn_vehicle(world)

        grid = create_grid()

        results = []

        # ----------------------------
        # Run A*
        # ----------------------------
        print("\nRunning A*...")

        start_time = time.perf_counter()
        astar_path = astar(grid, START, GOAL)
        astar_time = time.perf_counter() - start_time

        astar_success = astar_path is not None
        astar_len = path_length(astar_path)

        print("A* success:", astar_success)
        print("A* path length:", round(astar_len, 2))
        print("A* computation time:", round(astar_time, 6), "seconds")

        results.append({
            "algorithm": "A*",
            "trial": 1,
            "success": astar_success,
            "path_length": astar_len,
            "computation_time": astar_time
        })

        # ----------------------------
        # Run RRT 10 times
        # ----------------------------
        print("\nRunning RRT 10 times...")

        rrt_paths = []

        for trial in range(1, 11):
            random.seed(trial)

            start_time = time.perf_counter()
            rrt_path = rrt(grid, START, GOAL)
            rrt_time = time.perf_counter() - start_time

            rrt_success = rrt_path is not None
            rrt_len = path_length(rrt_path)

            rrt_paths.append(rrt_path)

            print(
                f"RRT trial {trial}: "
                f"success={rrt_success}, "
                f"length={rrt_len:.2f}, "
                f"time={rrt_time:.6f}s"
            )

            results.append({
                "algorithm": "RRT",
                "trial": trial,
                "success": rrt_success,
                "path_length": rrt_len,
                "computation_time": rrt_time
            })

        # ----------------------------
        # Save results CSV
        # ----------------------------
        csv_path = os.path.join(RESULTS_DIR, "test_results.csv")

        with open(csv_path, "w", newline="") as csvfile:
            fieldnames = [
                "algorithm",
                "trial",
                "success",
                "path_length",
                "computation_time"
            ]

            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()

            for row in results:
                writer.writerow(row)

        print(f"\nSaved results to: {csv_path}")

        # ----------------------------
        # Draw visualization in CARLA
        # ----------------------------
        vehicle_location = vehicle.get_location()

        print("\nDrawing obstacles in CARLA...")
        draw_obstacles_in_carla(world, vehicle_location, life_time=120.0)

        print("Drawing A* path in CARLA...")
        draw_grid_path_in_carla(
            world,
            astar_path,
            vehicle_location,
            life_time=120.0,
            thickness=0.25
        )

        print("Drawing first RRT path in CARLA...")
        if len(rrt_paths) > 0:
            draw_grid_path_in_carla(
                world,
                rrt_paths[0],
                vehicle_location,
                life_time=120.0,
                thickness=0.15
            )

        # Move camera above the drawn path area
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

        # ----------------------------
        # Plot results
        # ----------------------------
        plot_paths(grid, astar_path, rrt_paths)

        print("\nTest complete.")
        print("The paths and obstacles should be visible in CARLA for about 120 seconds.")
        print("A plot was also saved to results/figures/astar_rrt_test_paths.png")

        # Keep CARLA visualization alive for a bit after matplotlib closes
        print("Keeping CARLA view alive for 20 seconds...")
        time.sleep(20)

    finally:
        if vehicle is not None:
            vehicle.destroy()
            print("Destroyed ego vehicle.")


if __name__ == "__main__":
    main()