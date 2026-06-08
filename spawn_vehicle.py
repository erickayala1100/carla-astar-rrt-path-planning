import carla
import time

client = carla.Client("localhost", 2000)
client.set_timeout(30.0)

world = client.get_world()
blueprints = world.get_blueprint_library()

vehicle_bp = blueprints.filter("vehicle.tesla.model3")[0]
spawn_points = world.get_map().get_spawn_points()

vehicle = world.spawn_actor(vehicle_bp, spawn_points[0])

print("Vehicle spawned for 10 seconds.")
print("Location:", vehicle.get_location())

time.sleep(10)

vehicle.destroy()
print("Vehicle destroyed.")