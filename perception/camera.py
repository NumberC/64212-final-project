"""The gripper camera: point it at a plate and take pictures.

The camera is declared in cameras.yaml, so HardwareStation adds it as an
RgbdSensor on the gripper. Each depth image is turned into a point cloud in
the world frame by DepthImageToPointCloud (through manipulation.station.AddPointClouds).
"""

import time
from pathlib import Path

import numpy as np
from manipulation.station import AddPointClouds, LoadScenario, MakeHardwareStation
from pydrake.all import DiagramBuilder, PointCloud, RigidTransform, RotationMatrix

from physical.lego import specifications as lego
from simulation import arm_motion, scene

CAMERAS = LoadScenario(filename=str(Path(__file__).with_name("cameras.yaml"))).cameras
X_GC = CAMERAS["wrist"].X_PB.GetDeterministicValue()  # the camera's pose in the gripper frame


def look_at(eye, target):
    """X_WC of a camera at `eye` looking at `target`.

    Drake cameras look along their +z, with +x to the image's right and +y down it.
    """
    z = target - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    if np.linalg.norm(x) < 1e-6:  # looking straight down
        x = np.array([0.0, 1.0, 0.0])
    x = x / np.linalg.norm(x)
    return RigidTransform(RotationMatrix(np.column_stack([x, np.cross(z, x), z])), eye)


def camera_poses(plate):
    """The poses (X_WC) the arm moves the one gripper camera to, one picture each.

    Every plate gets a picture from straight above. For the baseplate ("board")
    the arm then also moves the camera to 4 spots around the plate, angled
    down at it, because stacked bricks hide the ones under them from above.
    """
    origin, studs = ((lego.BOARD_ORIGIN, lego.BOARD_STUDS) if plate == "board"
                     else (lego.SUPPLY_ORIGIN, lego.SUPPLY_STUDS))
    center = np.array(origin) + [studs[0] * lego.PITCH / 2, studs[1] * lego.PITCH / 2, 0.02]
    eyes = [center + [0, 0, 0.40]]
    if plate == "board":
        for angle in np.radians([90, 120, 240, 270]):  # directions around the plate the arm can reach
            eyes.append(center + [0.33 * np.cos(angle), 0.33 * np.sin(angle), 0.38])
    return [look_at(eye, center) for eye in eyes]


def take_pictures(final_configuration, plate, noise_mm=0.0, meshcat=None):
    """Build the scene, move the camera to each look pose, and take a picture.

    Args:
        final_configuration: list of bricks (W, L, x, y, rotation, level, color).
            They are put at their targets for plate="board", on the supply plate for "supply".
        plate: "board" or "supply".
        noise_mm: sensor noise, mm. Every point's x, y and z each get random
            Gaussian noise with this standard deviation, so the clouds look like
            a real (imperfect) depth camera's. 0 gives perfect points.
        meshcat: if given, show the robot at each look pose and the point cloud it took.

    Returns:
        pictures: one (xyz, rgb, label) per look pose. xyz and rgb are (3, N),
            one column per pixel; label (N,) says which body each pixel shows.
        brick_labels: the label of each brick, in the order of final_configuration.
    """
    scenario = scene.make_scenario(final_configuration, "goal" if plate == "board" else "start")
    scenario.cameras = CAMERAS
    builder = DiagramBuilder()
    station = builder.AddSystem(MakeHardwareStation(scenario, meshcat))
    to_point_cloud = AddPointClouds(scenario=scenario, station=station, builder=builder)["wrist"]
    diagram = builder.Build()
    context = diagram.CreateDefaultContext()
    plant = station.GetSubsystemByName("plant")
    plant_context = plant.GetMyMutableContextFromRoot(context)
    rng = np.random.default_rng(0)

    pictures = []
    for k, X_WC in enumerate(camera_poses(plate)):
        # Inverse kinematics: the arm pose that puts the camera at X_WC.
        q = arm_motion.inverse_kinematics(X_WC @ X_GC.inverse(), arm_motion.home_joints())
        plant.SetPositions(plant_context, plant.GetModelInstanceByName("iiwa"), q)

        cloud = to_point_cloud.point_cloud_output_port().Eval(to_point_cloud.GetMyContextFromRoot(context))
        cloud = PointCloud(cloud)  # a copy, to add noise to
        cloud.mutable_xyzs()[:] += rng.normal(0, noise_mm / 1000, cloud.xyzs().shape)
        label = station.GetOutputPort("wrist.label_image").Eval(station.GetMyContextFromRoot(context))
        pictures.append((cloud.xyzs().copy(), cloud.rgbs().copy(), label.data.flatten()))

        if meshcat:
            diagram.ForcedPublish(context)  # draw the arm at this look pose
            meshcat.SetObject(f"perception/picture_{k}", cloud, point_size=0.003)
            time.sleep(1.5)

    # HardwareStation labels each pixel with the index of the body it shows.
    brick_labels = [int(plant.GetBodyByName("brick", plant.GetModelInstanceByName(f"lego_{i}")).index())
                    for i in range(len(final_configuration))]
    return pictures, brick_labels
