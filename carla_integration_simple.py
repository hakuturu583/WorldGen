#!/usr/bin/env python3
"""
CARLA Integration Script for WorldGen (Simple Video Output)
Captures 360-degree camera views from a NPC vehicle and generates video output
"""

import os
import sys
import time
import glob
import argparse
import subprocess
import numpy as np
import torch
import imageio
from PIL import Image
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm
from worldgen.utils.equirectangular import (
    CubemapFaces,
    cubemap_to_equirectangular as worldgen_c2e,
)

# Add CARLA Python API to path
CARLA_EGG_PATH = os.environ.get("CARLA_PYTHON_API_PATH", None)
if CARLA_EGG_PATH and os.path.exists(CARLA_EGG_PATH):
    sys.path.append(CARLA_EGG_PATH)
else:
    # Try to find CARLA egg file in common locations
    carla_root = os.path.dirname(
        os.environ.get(
            "CARLA_EXECUTABLE",
            "/home/masaya/Downloads/carla/Carla-0.10.0-Linux-Shipping/CarlaUnreal.sh",
        )
    )
    possible_paths = [
        os.path.join(carla_root, "PythonAPI/carla/dist"),
        "/opt/carla-simulator/PythonAPI/carla/dist",
    ]
    for path in possible_paths:
        if os.path.exists(path):
            egg_files = glob.glob(os.path.join(path, "carla-*.egg"))
            if egg_files:
                sys.path.append(egg_files[0])
                break

try:
    import carla
except ImportError:
    print("Error: Could not import CARLA Python API")
    print(
        "Please set CARLA_PYTHON_API_PATH environment variable or install CARLA wheel"
    )
    print(
        "Example: export CARLA_PYTHON_API_PATH=/path/to/carla/PythonAPI/carla/dist/carla-0.9.15-py3.11-linux-x86_64.egg"
    )
    sys.exit(1)

from worldgen import WorldGen
from worldgen.utils.splat_utils import SplatFile
from scipy.spatial.transform import Rotation as R_scipy
from gsplat import rasterization
import cv2


def cubemap_to_equirectangular(faces_dict, width=2048, height=1024):
    """
    Convert cube map faces to equirectangular projection using WorldGen's implementation.

    Args:
        faces_dict: Dictionary with keys 'front', 'back', 'left', 'right', 'up', 'down'
                   Each value is a numpy array (H, W, 3)
        width: Output width
        height: Output height

    Returns:
        Equirectangular image as numpy array (height, width, 3)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Convert numpy arrays to torch tensors (C, H, W) format
    def to_tensor(img, flip_horizontal=False):
        # img is (H, W, 3), convert to (3, H, W)
        if flip_horizontal:
            img = np.flip(img, axis=1).copy()  # Flip horizontally
        return torch.from_numpy(img).permute(2, 0, 1).float().to(device)

    # Create CubemapFaces object
    faces = CubemapFaces(
        front=to_tensor(faces_dict["front"]),
        back=to_tensor(faces_dict["back"]),
        left=to_tensor(faces_dict["left"]),
        right=to_tensor(faces_dict["right"]),
        up=to_tensor(faces_dict["up"]),
        down=to_tensor(faces_dict["down"]),
    )

    # Convert to equirectangular using WorldGen's implementation
    equirect_tensor = worldgen_c2e(faces, output_width=width, output_height=height)

    # Convert back to numpy array (H, W, 3) format
    equirect = equirect_tensor.permute(1, 2, 0).cpu().numpy()

    return equirect.astype(np.uint8)


def carla_to_worldgen_transform(method="default"):
    """
    Create transformation matrix from CARLA coordinate system to WorldGen/Viser coordinate system.

    CARLA (left-handed):
        X: forward
        Y: right
        Z: up

    WorldGen/Viser (right-handed, -Y up):
        X: right
        Y: down (up direction is -Y)
        Z: forward
    """
    if method == "default":
        # Original transformation
        transform = np.array(
            [
                [0, 1, 0, 0],  # WorldGen X = CARLA Y (right)
                [0, 0, -1, 0],  # WorldGen Y = -CARLA Z (down)
                [1, 0, 0, 0],  # WorldGen Z = CARLA X (forward)
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
    elif method == "identity":
        # No transformation (for testing)
        transform = np.eye(4, dtype=np.float32)
    elif method == "simple":
        # Simpler transformation (just swap axes)
        transform = np.array(
            [
                [1, 0, 0, 0],  # X = X
                [0, 0, 1, 0],  # Y = Z
                [0, -1, 0, 0],  # Z = -Y
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
    else:
        transform = np.eye(4, dtype=np.float32)

    return transform


class CARLAWorldGenSimple:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.carla_process = None
        self.client = None
        self.world = None
        self.camera_sensors = []
        self.camera_images = {}
        self.vehicle = None
        self.tm = None

        # Cubemap cameras (6 directions)
        self.cubemap_cameras = (
            {}
        )  # Dictionary: 'front', 'back', 'left', 'right', 'up', 'down'
        self.cubemap_images = {}  # Dictionary: same keys as above

    def start_carla(self):
        """Start CARLA simulator"""
        carla_executable = os.environ.get(
            "CARLA_EXECUTABLE",
            "/home/masaya/Downloads/carla/Carla-0.10.0-Linux-Shipping/CarlaUnreal.sh",
        )

        if not os.path.exists(carla_executable):
            raise FileNotFoundError(f"CARLA executable not found at {carla_executable}")

        print(f"Starting CARLA from {carla_executable}...")

        # Build command line arguments
        cmd_args = [carla_executable]
        if not self.args.with_ui:
            cmd_args.append("-RenderOffScreen")
            print("Starting CARLA in off-screen rendering mode (no UI)")
        else:
            print("Starting CARLA with UI enabled")

        self.carla_process = subprocess.Popen(
            cmd_args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

        time.sleep(10)
        print("CARLA started successfully")

    def connect_to_carla(self):
        """Connect to CARLA server"""
        print("Connecting to CARLA server...")
        self.client = carla.Client("localhost", 2000)
        self.client.set_timeout(30.0)
        self.world = self.client.get_world()

        # CRITICAL: Set synchronous mode - time only advances with world.tick()
        settings = self.world.get_settings()
        settings.synchronous_mode = True  # Time only advances with tick()
        settings.fixed_delta_seconds = 0.05  # Each tick = 50ms (20 FPS)
        settings.no_rendering_mode = False  # Rendering enabled for cameras
        self.world.apply_settings(settings)

        print("✓ Synchronous mode enabled - time only advances with world.tick()")
        print(f"✓ Fixed delta time: {settings.fixed_delta_seconds}s per tick")

        # Get traffic manager and set to synchronous mode
        self.tm = self.client.get_trafficmanager(8000)
        self.tm.set_synchronous_mode(True)  # TM also in sync mode
        self.tm.set_random_device_seed(0)  # Deterministic behavior
        self.tm.set_global_distance_to_leading_vehicle(2.5)

        print("✓ Traffic Manager in synchronous mode")
        print("Connected to CARLA server")

    def spawn_npc_vehicle(self):
        """Spawn a single NPC vehicle with traffic manager"""
        blueprint_library = self.world.get_blueprint_library()
        vehicle_bp = blueprint_library.filter("vehicle.*")[0]
        spawn_points = self.world.get_map().get_spawn_points()

        if not spawn_points:
            raise RuntimeError("No spawn points available")

        spawn_point = spawn_points[0]
        self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)
        self.vehicle.set_autopilot(True, self.tm.get_port())

        # Configure Traffic Manager behavior for this specific vehicle
        self.tm.auto_lane_change(self.vehicle, True)  # Enable lane changes
        self.tm.distance_to_leading_vehicle(self.vehicle, 2.5)  # Safe distance
        self.tm.vehicle_percentage_speed_difference(
            self.vehicle, -20
        )  # Drive slightly slower
        self.tm.ignore_lights_percentage(self.vehicle, 0)  # Obey all traffic lights

        print(f"Spawned NPC vehicle: {vehicle_bp.id}")
        print(f"Vehicle actor ID: {self.vehicle.id}")

        # Setup spectator camera if UI is enabled
        if self.args.with_ui:
            self.setup_spectator_camera()

        return self.vehicle

    def setup_spectator_camera(self):
        """Set up spectator camera to follow the vehicle from behind and above"""
        if self.vehicle is None:
            print("Warning: No vehicle to attach spectator camera to")
            return

        spectator = self.world.get_spectator()

        # Camera position: behind (-X) and above (+Z) the vehicle
        camera_offset_x = -8.0  # 8 meters behind
        camera_offset_z = 4.0  # 4 meters above
        camera_pitch = -15.0  # Look slightly downward

        vehicle_transform = self.vehicle.get_transform()

        # Calculate camera position in world coordinates
        # Get vehicle's forward vector
        forward_vector = vehicle_transform.get_forward_vector()
        right_vector = vehicle_transform.get_right_vector()
        up_vector = vehicle_transform.get_up_vector()

        # Camera position relative to vehicle
        camera_location = carla.Location(
            x=vehicle_transform.location.x
            - forward_vector.x * camera_offset_x
            + up_vector.x * camera_offset_z,
            y=vehicle_transform.location.y
            - forward_vector.y * camera_offset_x
            + up_vector.y * camera_offset_z,
            z=vehicle_transform.location.z
            - forward_vector.z * camera_offset_x
            + up_vector.z * camera_offset_z,
        )

        # Camera rotation: look at the vehicle
        camera_rotation = carla.Rotation(
            pitch=vehicle_transform.rotation.pitch + camera_pitch,
            yaw=vehicle_transform.rotation.yaw,
            roll=vehicle_transform.rotation.roll,
        )

        spectator_transform = carla.Transform(camera_location, camera_rotation)
        spectator.set_transform(spectator_transform)

        print(
            f"Spectator camera positioned {camera_offset_x}m behind and {camera_offset_z}m above vehicle"
        )

    def update_spectator_camera(self):
        """Update spectator camera to follow vehicle (call this in render loop)"""
        if not self.args.with_ui or self.vehicle is None:
            return

        spectator = self.world.get_spectator()

        # Camera position settings
        camera_offset_x = -8.0  # 8 meters behind
        camera_offset_z = 4.0  # 4 meters above
        camera_pitch = -15.0  # Look slightly downward

        vehicle_transform = self.vehicle.get_transform()

        # Calculate camera position
        forward_vector = vehicle_transform.get_forward_vector()
        up_vector = vehicle_transform.get_up_vector()

        camera_location = carla.Location(
            x=vehicle_transform.location.x
            - forward_vector.x * camera_offset_x
            + up_vector.x * camera_offset_z,
            y=vehicle_transform.location.y
            - forward_vector.y * camera_offset_x
            + up_vector.y * camera_offset_z,
            z=vehicle_transform.location.z
            - forward_vector.z * camera_offset_x
            + up_vector.z * camera_offset_z,
        )

        camera_rotation = carla.Rotation(
            pitch=vehicle_transform.rotation.pitch + camera_pitch,
            yaw=vehicle_transform.rotation.yaw,
            roll=vehicle_transform.rotation.roll,
        )

        spectator_transform = carla.Transform(camera_location, camera_rotation)
        spectator.set_transform(spectator_transform)

    def place_cameras_at_location(self, spawn_transform):
        """Place 6 cubemap cameras at a specific world location (no vehicle attachment)

        Args:
            spawn_transform: carla.Transform specifying the location and rotation
        """
        blueprint_library = self.world.get_blueprint_library()

        # Set camera parameters for cubemap
        cube_size = 1024
        camera_height = 3.0

        # Camera location (spawn point + height)
        camera_location = carla.Location(
            x=spawn_transform.location.x,
            y=spawn_transform.location.y,
            z=spawn_transform.location.z + camera_height,
        )

        # Define 6 camera directions for cubemap
        camera_configs = {
            "front": carla.Rotation(pitch=0.0, yaw=0.0, roll=0.0),
            "back": carla.Rotation(pitch=0.0, yaw=180.0, roll=0.0),
            "left": carla.Rotation(pitch=0.0, yaw=-90.0, roll=0.0),  # CARLA Y- (left)
            "right": carla.Rotation(pitch=0.0, yaw=90.0, roll=0.0),  # CARLA Y+ (right)
            "up": carla.Rotation(pitch=90.0, yaw=0.0, roll=0.0),
            "down": carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0),
        }

        print(
            f"Placing 6 cubemap cameras at spawn point ({cube_size}x{cube_size}, FOV=90°)..."
        )

        for direction, rotation in camera_configs.items():
            camera_transform = carla.Transform(camera_location, rotation)

            # Create blueprint
            camera_bp = blueprint_library.find("sensor.camera.rgb")
            camera_bp.set_attribute("image_size_x", str(cube_size))
            camera_bp.set_attribute("image_size_y", str(cube_size))
            camera_bp.set_attribute("fov", "90")

            # Spawn camera at world location (not attached to any actor)
            camera = self.world.spawn_actor(camera_bp, camera_transform)
            camera.listen(
                lambda image, d=direction: self._cubemap_camera_callback(image, d)
            )

            self.cubemap_cameras[direction] = camera
            self.cubemap_images[direction] = None
            self.camera_sensors.append(camera)

            print(f"  Placed {direction} camera at world location")

        time.sleep(0.5)

    def attach_cameras(self, attach_to_vehicle=True):
        """Attach 6 cubemap cameras (front, back, left, right, up, down)

        Args:
            attach_to_vehicle: If True, attach to vehicle. If False, spawn at vehicle location.
        """
        blueprint_library = self.world.get_blueprint_library()

        # Set camera parameters for cubemap (90 degree FOV, square resolution)
        cube_size = 1024  # Resolution for each cube face

        # Set camera height high enough to avoid seeing the vehicle
        camera_height = 3.0

        # Get vehicle position
        vehicle_location = self.vehicle.get_transform().location

        # Define 6 camera directions for cubemap
        # CARLA to WorldGen coordinate mapping:
        # CARLA X+ (yaw=0) -> WorldGen Z+ (front)
        # CARLA Y+ (yaw=90) -> WorldGen X+ (right)
        # CARLA Y- (yaw=-90) -> WorldGen X- (left)
        # CARLA X- (yaw=180) -> WorldGen Z- (back)
        camera_configs = {
            "front": carla.Rotation(
                pitch=0.0, yaw=0.0, roll=0.0
            ),  # CARLA X+ -> WorldGen Z+ (front)
            "back": carla.Rotation(
                pitch=0.0, yaw=180.0, roll=0.0
            ),  # CARLA X- -> WorldGen Z- (back)
            "left": carla.Rotation(
                pitch=0.0, yaw=-90.0, roll=0.0
            ),  # CARLA Y- -> WorldGen X- (left)
            "right": carla.Rotation(
                pitch=0.0, yaw=90.0, roll=0.0
            ),  # CARLA Y+ -> WorldGen X+ (right)
            "up": carla.Rotation(
                pitch=90.0, yaw=0.0, roll=0.0
            ),  # Up (Z+, looking down)
            "down": carla.Rotation(
                pitch=-90.0, yaw=0.0, roll=0.0
            ),  # Down (Z-, looking up)
        }

        print(f"Spawning 6 cubemap cameras ({cube_size}x{cube_size}, FOV=90°)...")

        for direction, rotation in camera_configs.items():
            if attach_to_vehicle:
                # Attach to vehicle (relative position)
                camera_transform = carla.Transform(
                    carla.Location(x=0.0, y=0.0, z=camera_height), rotation
                )
                attach_to = self.vehicle
            else:
                # Spawn at absolute world position
                camera_transform = carla.Transform(
                    carla.Location(
                        x=vehicle_location.x,
                        y=vehicle_location.y,
                        z=vehicle_location.z + camera_height,
                    ),
                    rotation,
                )
                attach_to = None

            # Create a fresh blueprint for each camera
            camera_bp_instance = blueprint_library.find("sensor.camera.rgb")
            camera_bp_instance.set_attribute("image_size_x", str(cube_size))
            camera_bp_instance.set_attribute("image_size_y", str(cube_size))
            camera_bp_instance.set_attribute("fov", "90")

            if attach_to:
                camera = self.world.spawn_actor(
                    camera_bp_instance, camera_transform, attach_to=attach_to
                )
            else:
                camera = self.world.spawn_actor(camera_bp_instance, camera_transform)

            camera.listen(
                lambda image, d=direction: self._cubemap_camera_callback(image, d)
            )

            self.cubemap_cameras[direction] = camera
            self.cubemap_images[direction] = None
            self.camera_sensors.append(camera)

            print(f"  Spawned {direction} camera")

        # Wait a bit for cameras to initialize
        time.sleep(0.5)

        print("All cubemap cameras attached")

    def _cubemap_camera_callback(self, image, direction):
        """Callback for cubemap camera sensor data"""
        # Convert CARLA image to numpy array
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))
        # CARLA uses BGRA format, convert to RGB
        array = array[:, :, :3]
        array = array[:, :, [2, 1, 0]]  # BGR to RGB
        self.cubemap_images[direction] = array

    def capture_cubemap(self) -> bool:
        """Wait for all cubemap cameras to capture images"""
        self.world.tick()
        # Check if all 6 cameras have captured images
        return all(img is not None for img in self.cubemap_images.values())

    def create_panorama_from_cubemap(self) -> Image.Image:
        """Create equirectangular panorama from cubemap images"""
        # Check if all cubemap images are available
        for direction in ["front", "back", "left", "right", "up", "down"]:
            if self.cubemap_images[direction] is None:
                raise RuntimeError(f"Cubemap image '{direction}' has not been captured")

        print("Converting cubemap to equirectangular panorama...")

        # Convert cubemap to equirectangular
        equirect = cubemap_to_equirectangular(
            self.cubemap_images, width=2048, height=1024
        )

        return Image.fromarray(equirect)

    def generate_gaussian_splatting(self, panorama: Image.Image) -> SplatFile:
        """Generate Gaussian Splatting from panorama image"""
        print("Generating Gaussian Splatting...")

        panorama = panorama.resize((2048, 1024))

        worldgen = WorldGen(
            mode="t2s",
            use_sharp=self.args.use_sharp,
            inpaint_bg=False,
            resolution=self.args.resolution,
            device=self.device,
            low_vram=self.args.low_vram,
        )

        splat = worldgen._generate_world(panorama, return_mesh=False)
        print("Gaussian Splatting generated successfully")
        return splat

    def render_to_video(self, splat: SplatFile, spawn_point: carla.Transform):
        """Render Gaussian Splatting synchronized with CARLA simulation

        Args:
            splat: Gaussian Splatting data
            spawn_point: Initial spawn point (maps to GS origin)
        """
        print("Rendering video synchronized with CARLA...")

        os.makedirs(self.args.output_dir, exist_ok=True)
        video_path = os.path.join(self.args.output_dir, "output.mp4")

        # Prepare Gaussian Splatting data for gsplat
        means = torch.tensor(splat.centers, device=self.device, dtype=torch.float32)
        quats = torch.tensor(splat.rotations, device=self.device, dtype=torch.float32)
        scales = torch.tensor(splat.scales, device=self.device, dtype=torch.float32)
        colors = torch.tensor(splat.rgbs, device=self.device, dtype=torch.float32)
        opacities = torch.tensor(
            splat.opacities, device=self.device, dtype=torch.float32
        ).squeeze(
            -1
        )  # (N, 1) -> (N,)

        # Rendering parameters
        render_width = self.args.render_width
        render_height = self.args.render_height
        camera_fov = 72.0  # Field of view for rendering (horizontal)
        fov_rad = np.deg2rad(camera_fov)

        # 6 camera angles (60 degree intervals, horizontal only)
        camera_angles = [i * 60 for i in range(6)]  # [0, 60, 120, 180, 240, 300]

        print(
            f"\nRendering with 6 horizontal cameras (FOV={camera_fov}°, 60° intervals)"
        )

        # Camera intrinsics
        fx = render_width / (2 * np.tan(fov_rad / 2))
        fy = render_height / (2 * np.tan(fov_rad / 2))
        cx = render_width / 2
        cy = render_height / 2

        K = torch.tensor(
            [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
            device=self.device,
            dtype=torch.float32,
        )

        # Video writer
        writer = imageio.get_writer(video_path, fps=20, codec="libx264")

        num_frames = int(self.args.simulation_time * 20)  # 20 FPS

        # Use spawn point as initial position (this is mapped to GS origin)
        initial_npc_location = spawn_point.location
        print(
            f"\nInitial NPC position (spawn point, GS origin): X={initial_npc_location.x:.2f}, Y={initial_npc_location.y:.2f}, Z={initial_npc_location.z:.2f}"
        )

        print(f"Rendering {num_frames} frames synchronized with CARLA...")

        # Debug: print first frame info
        debug_first_frame = True

        for frame_idx in tqdm(range(num_frames)):
            try:
                # IMPORTANT: In synchronous mode, world.tick() advances time by fixed_delta_seconds
                # This is the ONLY way time advances in CARLA synchronous mode
                self.world.tick()  # Advances simulation by 0.05s (50ms)

                # Update spectator camera to follow vehicle
                self.update_spectator_camera()

                # Get current vehicle transform
                vehicle_transform = self.vehicle.get_transform()
                vehicle_location = vehicle_transform.location
                vehicle_rotation = vehicle_transform.rotation

                if debug_first_frame:
                    print(f"\n=== Debug Frame 0 ===")
                    print(
                        f"Vehicle position (CARLA): X={vehicle_location.x:.2f}, Y={vehicle_location.y:.2f}, Z={vehicle_location.z:.2f}"
                    )
                    print(
                        f"Vehicle rotation (CARLA): Yaw={vehicle_rotation.yaw:.2f}°, Pitch={vehicle_rotation.pitch:.2f}°, Roll={vehicle_rotation.roll:.2f}°"
                    )

                rendered_frames = []

                # Render from 6 camera angles (horizontal only) at NPC position
                for i, angle in enumerate(camera_angles):
                    # Get NPC's world position and rotation
                    npc_yaw_deg = vehicle_rotation.yaw

                    # Build NPC transform matrices in CARLA coordinates
                    # Initial transform (spawn point - GS origin)
                    initial_transform_carla = np.eye(4, dtype=np.float32)
                    initial_transform_carla[:3, 3] = [
                        initial_npc_location.x,
                        initial_npc_location.y,
                        initial_npc_location.z,
                    ]

                    # Current transform
                    current_transform_carla = np.eye(4, dtype=np.float32)
                    current_transform_carla[:3, 3] = [
                        vehicle_location.x,
                        vehicle_location.y,
                        vehicle_location.z,
                    ]

                    # Transform to WorldGen coordinate system
                    carla_to_worldgen = carla_to_worldgen_transform()
                    initial_transform_gs = carla_to_worldgen @ initial_transform_carla
                    current_transform_gs = carla_to_worldgen @ current_transform_carla

                    # Camera position in GS space (relative to GS origin)
                    camera_pos_gs = (
                        current_transform_gs[:3, 3] - initial_transform_gs[:3, 3]
                    )

                    # Transform NPC yaw from CARLA to WorldGen coordinate system
                    # CARLA: X=forward, Y=right, Z=up (left-handed)
                    # WorldGen: X=right, -Y=up, Z=forward (right-handed)

                    # Calculate NPC forward vector in CARLA coordinate system
                    npc_yaw_rad_carla = np.deg2rad(npc_yaw_deg)
                    forward_carla = np.array(
                        [
                            np.cos(npc_yaw_rad_carla),  # X component
                            np.sin(npc_yaw_rad_carla),  # Y component
                            0,  # Z component (horizontal)
                        ],
                        dtype=np.float32,
                    )

                    # Transform forward vector to WorldGen coordinate system
                    carla_to_worldgen_rot = carla_to_worldgen[:3, :3]
                    forward_worldgen = carla_to_worldgen_rot @ forward_carla

                    # Calculate NPC yaw in WorldGen coordinate system
                    # WorldGen camera looks in +Z direction initially (not typical -Z)
                    # Yaw 0° = +Z (forward), 90° = -X (left), 180° = -Z (back), -90° = +X (right)
                    npc_yaw_worldgen_rad = np.arctan2(
                        forward_worldgen[0], forward_worldgen[2]
                    )
                    npc_yaw_worldgen_deg = np.rad2deg(npc_yaw_worldgen_rad)

                    # Camera angle relative to NPC (in WorldGen coordinate system)
                    camera_yaw_deg = npc_yaw_worldgen_deg - angle
                    camera_yaw_rad = np.deg2rad(camera_yaw_deg)

                    # Build rotation matrix for camera orientation
                    # -Y-axis rotation (horizontal) in WorldGen coordinate system where -Y is up
                    cos_yaw = np.cos(camera_yaw_rad)
                    sin_yaw = np.sin(camera_yaw_rad)

                    # Rotation matrix around -Y-axis (right-handed, -Y-up)
                    # This is the opposite of standard Y-axis rotation
                    rotation_matrix = np.array(
                        [[cos_yaw, 0, -sin_yaw], [0, 1, 0], [sin_yaw, 0, cos_yaw]],
                        dtype=np.float32,
                    )

                    # Build camera-to-world matrix in GS coordinate system
                    c2w = np.eye(4, dtype=np.float32)
                    c2w[:3, :3] = rotation_matrix
                    c2w[:3, 3] = camera_pos_gs

                    if debug_first_frame and i == 0:
                        print(f"\nFrame {frame_idx}, Camera {i}:")
                        print(
                            f"  Initial NPC (CARLA): ({initial_npc_location.x:.2f}, {initial_npc_location.y:.2f}, {initial_npc_location.z:.2f})"
                        )
                        print(
                            f"  Current NPC (CARLA): ({vehicle_location.x:.2f}, {vehicle_location.y:.2f}, {vehicle_location.z:.2f})"
                        )
                        print(
                            f"  Initial transform (GS): {initial_transform_gs[:3, 3]}"
                        )
                        print(
                            f"  Current transform (GS): {current_transform_gs[:3, 3]}"
                        )
                        print(f"  Camera position (GS): {camera_pos_gs}")
                        print(f"  NPC yaw (CARLA): {npc_yaw_deg:.2f}°")
                        print(f"  NPC yaw (WorldGen): {npc_yaw_worldgen_deg:.2f}°")
                        print(f"  Forward vector (CARLA): {forward_carla}")
                        print(f"  Forward vector (WorldGen): {forward_worldgen}")
                        print(f"  Camera angle offset: {angle}°")
                        print(f"  Camera absolute yaw: {camera_yaw_deg:.2f}°")

                    # Convert to world-to-camera (view matrix)
                    w2c = np.linalg.inv(c2w)
                    viewmat = torch.tensor(w2c, device=self.device, dtype=torch.float32)

                    try:
                        # Render using gsplat
                        render_colors, render_alphas, meta = rasterization(
                            means=means,
                            quats=quats
                            / quats.norm(dim=-1, keepdim=True),  # Normalize quaternions
                            scales=scales,
                            opacities=opacities,
                            colors=colors,
                            viewmats=viewmat.unsqueeze(0),
                            Ks=K.unsqueeze(0),
                            width=render_width,
                            height=render_height,
                        )

                        # Extract RGB image
                        rgb = render_colors[0].cpu().numpy()
                        rgb = np.clip(rgb * 255, 0, 255).astype(np.uint8)
                        rendered_frames.append(rgb)

                        # Clean up rendering tensors
                        del render_colors, render_alphas, meta, viewmat

                        # Clear GPU cache periodically
                        if (
                            i == 5 and frame_idx % 20 == 0
                        ):  # After last camera, every 20 frames
                            torch.cuda.empty_cache()

                    except Exception as e:
                        print(
                            f"Warning: Rendering error at frame {frame_idx}, camera {i}: {e}"
                        )
                        # Use black frame as fallback
                        rendered_frames.append(
                            np.zeros((render_height, render_width, 3), dtype=np.uint8)
                        )

                # Combine 6 camera views into 2x3 grid
                # Camera angles: [0°, 60°, 120°, 180°, 240°, 300°]
                # Layout:
                #   左前(300°)  前(0°)   右前(60°)
                #   左後(240°)  後(180°) 右後(120°)
                top_row = np.hstack(
                    [rendered_frames[5], rendered_frames[0], rendered_frames[1]]
                )
                bottom_row = np.hstack(
                    [rendered_frames[4], rendered_frames[3], rendered_frames[2]]
                )
                combined_frame = np.vstack([top_row, bottom_row])

                writer.append_data(combined_frame)

                # Disable debug after first frame
                if debug_first_frame:
                    debug_first_frame = False

            except Exception as e:
                print(f"Error at frame {frame_idx}: {e}")
                # Create black frame and continue
                black_frame = np.zeros(
                    (render_height * 2, render_width * 3, 3), dtype=np.uint8
                )
                writer.append_data(black_frame)
                continue

        writer.close()
        print(f"Video saved to {video_path}")

    def cleanup(self):
        """Cleanup resources"""
        print("Cleaning up...")

        for camera in self.camera_sensors:
            if camera is not None:
                camera.destroy()

        if self.vehicle is not None:
            self.vehicle.destroy()

        # Restore asynchronous mode
        if self.world is not None:
            try:
                settings = self.world.get_settings()
                settings.synchronous_mode = False
                self.world.apply_settings(settings)
                print("✓ Restored asynchronous mode")
            except Exception as e:
                print(f"Warning: Could not restore async mode: {e}")

        if self.carla_process is not None:
            self.carla_process.terminate()
            self.carla_process.wait()
            print("CARLA process terminated")

    def run(self):
        """Main execution"""
        try:
            # Start CARLA
            if self.args.start_carla:
                self.start_carla()

            # Connect to CARLA
            self.connect_to_carla()

            # Select a spawn point
            spawn_points = self.world.get_map().get_spawn_points()
            if not spawn_points:
                raise RuntimeError("No spawn points available")

            selected_spawn_point = spawn_points[0]
            print(f"Selected spawn point: {selected_spawn_point.location}")

            # Step 1: Place cameras at spawn point and capture cubemap (no NPC)
            print("\n=== Step 1: Capturing cubemap at spawn point (no NPC) ===")
            self.place_cameras_at_location(selected_spawn_point)

            # Wait for cubemap capture
            print("Waiting for cubemap cameras to capture images...")
            print(
                "Note: In synchronous mode, each capture_cubemap() calls world.tick() once"
            )

            max_attempts = 10
            for attempt in range(max_attempts):
                if self.capture_cubemap():
                    print(
                        f"✓ Cubemap captured successfully (attempt {attempt + 1}/{max_attempts})"
                    )
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError(
                    f"Failed to capture cubemap after {max_attempts} attempts"
                )

            # Save individual cubemap faces for debugging with labels
            cubemap_dir = os.path.join(self.args.output_dir, "cubemap")
            os.makedirs(cubemap_dir, exist_ok=True)
            for direction, img in self.cubemap_images.items():
                if img is not None:
                    # Add text label to image for easy identification
                    labeled_img = img.copy()
                    labeled_img_pil = Image.fromarray(labeled_img)

                    # Use PIL to draw text
                    from PIL import ImageDraw, ImageFont

                    draw = ImageDraw.Draw(labeled_img_pil)

                    # Add large text label in top-left corner
                    text = direction.upper()
                    try:
                        font = ImageFont.truetype(
                            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 60
                        )
                    except:
                        font = ImageFont.load_default()

                    # Draw text with white background for visibility
                    bbox = draw.textbbox((10, 10), text, font=font)
                    draw.rectangle(bbox, fill="black")
                    draw.text((10, 10), text, fill="white", font=font)

                    img_path = os.path.join(cubemap_dir, f"{direction}.png")
                    labeled_img_pil.save(img_path)
            print(f"Saved cubemap faces to {cubemap_dir}/")

            # Create panorama from cubemap
            print("Creating equirectangular panorama from cubemap...")
            panorama = self.create_panorama_from_cubemap()

            # Save panorama
            pano_path = os.path.join(self.args.output_dir, "panorama.png")
            os.makedirs(self.args.output_dir, exist_ok=True)
            panorama.save(pano_path)
            print(f"Saved panorama to {pano_path}")

            # Step 2: Generate Gaussian Splatting
            print("\n=== Step 2: Generating Gaussian Splatting ===")
            splat = self.generate_gaussian_splatting(panorama)

            # Save Gaussian Splatting
            splat_path = os.path.join(self.args.output_dir, "splat.ply")
            splat.save(splat_path)
            print(f"Saved Gaussian Splatting to {splat_path}")

            # Step 3: Spawn NPC at the same spawn point (no sensors)
            print("\n=== Step 3: Spawning NPC vehicle at spawn point ===")
            blueprint_library = self.world.get_blueprint_library()
            vehicle_bp = blueprint_library.filter("vehicle.*")[0]
            self.vehicle = self.world.spawn_actor(vehicle_bp, selected_spawn_point)
            self.vehicle.set_autopilot(True, self.tm.get_port())

            # Configure Traffic Manager behavior for this specific vehicle
            self.tm.auto_lane_change(self.vehicle, True)  # Enable lane changes
            self.tm.distance_to_leading_vehicle(self.vehicle, 2.5)  # Safe distance
            self.tm.vehicle_percentage_speed_difference(
                self.vehicle, -20
            )  # Drive slightly slower
            self.tm.ignore_lights_percentage(self.vehicle, 0)  # Obey all traffic lights

            print(f"NPC vehicle spawned with autopilot (no sensors)")
            print(f"Vehicle ID: {self.vehicle.id}, Type: {vehicle_bp.id}")

            # Setup spectator camera if UI is enabled
            if self.args.with_ui:
                self.setup_spectator_camera()

            # Wait for vehicle to stabilize
            time.sleep(1.0)

            # Step 4: Render GS video following NPC movement
            print("\n=== Step 4: Rendering GS video following NPC ===")
            self.render_to_video(splat, selected_spawn_point)

            print("\n" + "=" * 70)
            print("✨ CARLA integration completed successfully! ✨")
            print(f"Output directory: {self.args.output_dir}")
            print(f"  - panorama.png: Captured panorama image")
            print(f"  - splat.ply: Gaussian Splatting")
            print(f"  - output.mp4: Rendered video (2x3 grid)")
            print("=" * 70)

        except Exception as e:
            print(f"Error: {e}")
            import traceback

            traceback.print_exc()
        finally:
            self.cleanup()


def main():
    parser = argparse.ArgumentParser(
        description="CARLA Integration for WorldGen (Simple)"
    )

    # CARLA settings
    parser.add_argument(
        "--start_carla", action="store_true", help="Start CARLA simulator"
    )
    parser.add_argument(
        "--with_ui",
        action="store_true",
        help="Start CARLA with UI (disable off-screen rendering)",
    )
    parser.add_argument(
        "--simulation_time",
        type=float,
        default=10.0,
        help="Simulation time in seconds (for video length)",
    )

    # Camera settings
    parser.add_argument("--camera_width", type=int, default=640, help="Camera width")
    parser.add_argument("--camera_height", type=int, default=480, help="Camera height")

    # WorldGen settings
    parser.add_argument(
        "--prompt",
        "-p",
        type=str,
        default="A modern city street with buildings and urban architecture",
        help="Prompt for world generation",
    )
    parser.add_argument(
        "--resolution", type=int, default=1600, help="Resolution for GS generation"
    )
    parser.add_argument(
        "--use_sharp", action="store_true", help="Use ml-sharp experimental feature"
    )
    parser.add_argument("--low_vram", action="store_true", help="Enable low VRAM mode")

    # Rendering settings
    parser.add_argument(
        "--render_width", type=int, default=640, help="Render width per camera"
    )
    parser.add_argument(
        "--render_height", type=int, default=480, help="Render height per camera"
    )

    # Output settings
    parser.add_argument(
        "--output_dir", "-o", type=str, default="carla_output", help="Output directory"
    )

    args = parser.parse_args()

    # Auto-detect low VRAM
    if not args.low_vram:
        if torch.cuda.is_available():
            if torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) < 24:
                print("Detected GPU VRAM less than 24GB, enabling low_vram mode")
                args.low_vram = True

    carla_worldgen = CARLAWorldGenSimple(args)
    carla_worldgen.run()


if __name__ == "__main__":
    main()
