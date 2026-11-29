"""Perception: the robot finds bricks with an RGB-D camera on its gripper.

  cameras.yaml   the camera, mounted on the gripper
  camera.py      point the camera at a plate (IK) and take point clouds
  perceive.py    point clouds -> CSV rows (segment, footprint, ICP, snap), and the
                 hook that makes every planner look at the supply plate first
"""
