import carla
import time

client = carla.Client("localhost", 2000)
client.set_timeout(30.0)

print("Loading Town03...")
world = client.load_world("Town03")

time.sleep(2)

print("Loaded map:", world.get_map().name)