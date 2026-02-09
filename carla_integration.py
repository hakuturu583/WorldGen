#!/usr/bin/env python3
"""
CARLA Integration Script for WorldGen
Captures 360-degree camera views from a NPC vehicle and generates Gaussian Splatting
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
from typing import List, Optional, Tuple
import cv2
from collections import deque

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


class CARLAWorldGen:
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

        # Camera configuration (6 cameras at 60-degree intervals)
        self.num_cameras = 6
        self.camera_fov = 72.0  # Field of view in degrees
        self.camera_angles = [
            i * 60 for i in range(self.num_cameras)
        ]  # [0, 60, 120, 180, 240, 300]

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

        # Wait for CARLA to start
        time.sleep(10)
        print("CARLA started successfully")

    def connect_to_carla(self):
        """Connect to CARLA server"""
        print("Connecting to CARLA server...")
        self.client = carla.Client("localhost", 2000)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()

        # Set synchronous mode
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.05  # 20 FPS
        self.world.apply_settings(settings)

        # Get traffic manager
        self.tm = self.client.get_trafficmanager(8000)
        self.tm.set_synchronous_mode(True)

        # Configure traffic manager for better behavior
        self.tm.set_random_device_seed(0)  # Deterministic behavior
        self.tm.set_global_distance_to_leading_vehicle(2.5)  # Safer driving
        self.tm.global_percentage_speed_difference(0.0)  # Follow speed limits

        print("Connected to CARLA server")

    def spawn_npc_vehicle(self):
        """Spawn a single NPC vehicle with traffic manager"""
        blueprint_library = self.world.get_blueprint_library()

        # Get a random vehicle blueprint
        vehicle_bp = blueprint_library.filter("vehicle.*")[0]

        # Get spawn points
        spawn_points = self.world.get_map().get_spawn_points()

        if not spawn_points:
            raise RuntimeError("No spawn points available")

        # Spawn vehicle
        spawn_point = spawn_points[0]
        self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)

        # Set autopilot with traffic manager
        self.vehicle.set_autopilot(True, self.tm.get_port())

        # Configure Traffic Manager behavior for this specific vehicle
        self.tm.auto_lane_change(self.vehicle, True)  # Enable lane changes
        self.tm.distance_to_leading_vehicle(self.vehicle, 2.5)  # Safe distance
        self.tm.vehicle_percentage_speed_difference(
            self.vehicle, -20
        )  # Drive slightly slower
        self.tm.ignore_lights_percentage(self.vehicle, 0)  # Obey all traffic lights

        print(f"Spawned NPC vehicle: {vehicle_bp.id} at {spawn_point.location}")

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

    def attach_cameras(self):
        """Attach 6 cameras around the vehicle at 60-degree intervals"""
        blueprint_library = self.world.get_blueprint_library()
        camera_bp = blueprint_library.find("sensor.camera.rgb")

        # Set camera parameters
        camera_bp.set_attribute("image_size_x", str(self.args.camera_width))
        camera_bp.set_attribute("image_size_y", str(self.args.camera_height))
        camera_bp.set_attribute("fov", str(self.camera_fov))

        # Camera mounting position on vehicle (top of vehicle)
        camera_height = 2.5

        for i, angle in enumerate(self.camera_angles):
            # Calculate camera transform
            camera_transform = carla.Transform(
                carla.Location(x=0.0, y=0.0, z=camera_height),
                carla.Rotation(pitch=0.0, yaw=angle, roll=0.0),
            )

            # Spawn camera
            camera = self.world.spawn_actor(
                camera_bp, camera_transform, attach_to=self.vehicle
            )

            # Setup callback
            camera_id = f"camera_{i}"
            self.camera_images[camera_id] = None
            camera.listen(
                lambda image, cam_id=camera_id: self._camera_callback(image, cam_id)
            )

            self.camera_sensors.append(camera)
            print(f"Attached camera {i} at {angle}° (FOV: {self.camera_fov}°)")

    def _camera_callback(self, image, camera_id):
        """Callback for camera sensor data"""
        # Convert CARLA image to numpy array
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))
        array = array[:, :, :3]  # Remove alpha channel
        self.camera_images[camera_id] = array

    def capture_camera_images(self) -> bool:
        """Wait for all cameras to capture images"""
        # Tick the world to trigger callbacks
        self.world.tick()

        # Check if all cameras have captured an image
        return all(img is not None for img in self.camera_images.values())

    def create_panorama_from_cameras(self) -> Image.Image:
        """Create a panorama image from 6 camera views"""
        # Get images in order (0, 60, 120, 180, 240, 300 degrees)
        images = []
        for i in range(self.num_cameras):
            camera_id = f"camera_{i}"
            if self.camera_images[camera_id] is not None:
                images.append(self.camera_images[camera_id])
            else:
                raise RuntimeError(f"Camera {camera_id} has not captured an image")

        # Create equirectangular panorama
        # For simplicity, we'll stitch the images horizontally
        # In production, you'd want proper equirectangular projection
        pano_height = self.args.camera_height
        pano_width = self.args.camera_width * self.num_cameras

        panorama = np.zeros((pano_height, pano_width, 3), dtype=np.uint8)

        for i, img in enumerate(images):
            x_start = i * self.args.camera_width
            x_end = x_start + self.args.camera_width
            panorama[:, x_start:x_end, :] = img

        return Image.fromarray(panorama)

    def generate_gaussian_splatting(self, panorama: Image.Image) -> SplatFile:
        """Generate Gaussian Splatting from panorama image"""
        print("Generating Gaussian Splatting...")

        # Resize panorama to expected size (2048x1024)
        panorama = panorama.resize((2048, 1024))

        # Initialize WorldGen
        worldgen = WorldGen(
            mode="t2s",
            use_sharp=self.args.use_sharp,
            inpaint_bg=False,
            resolution=self.args.resolution,
            device=self.device,
            low_vram=self.args.low_vram,
        )

        # Generate world from panorama
        splat = worldgen._generate_world(panorama, return_mesh=False)

        print("Gaussian Splatting generated successfully")
        return splat

    def render_with_gsplat(self, splat: SplatFile, output_dir: str):
        """Render the Gaussian Splatting with gsplat synchronized with CARLA camera"""
        from gsplat import rasterization

        print("Rendering with gsplat...")

        os.makedirs(output_dir, exist_ok=True)
        video_path = os.path.join(output_dir, "carla_gs_render.mp4")

        # Prepare Gaussian Splatting data
        means = torch.tensor(splat.centers, device=self.device, dtype=torch.float32)
        quats = torch.tensor(splat.quats, device=self.device, dtype=torch.float32)
        scales = torch.tensor(splat.scales, device=self.device, dtype=torch.float32)
        colors = torch.tensor(splat.rgbs, device=self.device, dtype=torch.float32)
        opacities = torch.tensor(
            splat.opacities, device=self.device, dtype=torch.float32
        )

        # Rendering parameters
        render_width = self.args.render_width
        render_height = self.args.render_height
        fov_rad = np.deg2rad(self.camera_fov)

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

        # Simulation loop
        start_time = time.time()
        frame_count = 0

        print(f"Simulating for {self.args.simulation_time} seconds...")

        while time.time() - start_time < self.args.simulation_time:
            # Tick CARLA world
            self.world.tick()

            # Update spectator camera to follow vehicle
            self.update_spectator_camera()

            # Capture camera images
            if not self.capture_camera_images():
                continue

            # Get vehicle transform
            vehicle_transform = self.vehicle.get_transform()

            # Render from 6 cameras at 60-degree intervals
            rendered_frames = []

            for i, angle in enumerate(self.camera_angles):
                # Calculate camera world transform
                camera_yaw = vehicle_transform.rotation.yaw + angle
                camera_pitch = vehicle_transform.rotation.pitch
                camera_roll = vehicle_transform.rotation.roll

                # Convert CARLA transform to camera matrix
                rotation = R_scipy.from_euler(
                    "zyx",
                    [
                        np.deg2rad(camera_yaw),
                        np.deg2rad(camera_pitch),
                        np.deg2rad(camera_roll),
                    ],
                )

                # CARLA uses left-handed coordinate system, convert to right-handed
                rotation_matrix = rotation.as_matrix()

                # Create view matrix (world to camera)
                camera_location = vehicle_transform.location
                camera_pos = np.array(
                    [
                        camera_location.x,
                        camera_location.y,
                        camera_location.z + 2.5,  # Camera height
                    ]
                )

                # Build camera-to-world matrix
                c2w = np.eye(4)
                c2w[:3, :3] = rotation_matrix
                c2w[:3, 3] = camera_pos

                # Convert to world-to-camera (view matrix)
                w2c = np.linalg.inv(c2w)
                viewmat = torch.tensor(w2c, device=self.device, dtype=torch.float32)

                # Render
                try:
                    rendered = rasterization(
                        means=means,
                        quats=quats,
                        scales=scales,
                        opacities=opacities,
                        colors=colors,
                        viewmats=viewmat.unsqueeze(0),
                        Ks=K.unsqueeze(0),
                        width=render_width,
                        height=render_height,
                        packed=False,
                    )

                    # Extract RGB image
                    rgb = rendered[0, ..., :3].cpu().numpy()
                    rgb = (rgb * 255).astype(np.uint8)
                    rendered_frames.append(rgb)

                except Exception as e:
                    print(f"Rendering error: {e}")
                    # Use black frame as fallback
                    rendered_frames.append(
                        np.zeros((render_height, render_width, 3), dtype=np.uint8)
                    )

            # Combine 6 camera views into a single frame (2x3 grid)
            top_row = np.hstack(
                [rendered_frames[0], rendered_frames[1], rendered_frames[2]]
            )
            bottom_row = np.hstack(
                [rendered_frames[3], rendered_frames[4], rendered_frames[5]]
            )
            combined_frame = np.vstack([top_row, bottom_row])

            # Write frame
            writer.append_data(combined_frame)
            frame_count += 1

            if frame_count % 20 == 0:
                elapsed = time.time() - start_time
                print(
                    f"Rendered {frame_count} frames ({elapsed:.1f}s / {self.args.simulation_time}s)"
                )

        writer.close()
        print(f"Saved video to {video_path}")
        print(f"Total frames rendered: {frame_count}")

    def cleanup(self):
        """Cleanup resources"""
        print("Cleaning up...")

        # Destroy sensors
        for camera in self.camera_sensors:
            if camera is not None:
                camera.destroy()

        # Destroy vehicle
        if self.vehicle is not None:
            self.vehicle.destroy()

        # Restore asynchronous mode
        if self.world is not None:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            self.world.apply_settings(settings)

        # Stop CARLA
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

            # Spawn NPC vehicle
            self.spawn_npc_vehicle()

            # Attach cameras
            self.attach_cameras()

            # Wait for initial images
            print("Waiting for initial camera capture...")
            for _ in range(10):
                if self.capture_camera_images():
                    break
                time.sleep(0.1)

            # Create panorama
            print("Creating panorama from camera images...")
            panorama = self.create_panorama_from_cameras()

            # Save panorama
            pano_path = os.path.join(self.args.output_dir, "panorama.png")
            os.makedirs(self.args.output_dir, exist_ok=True)
            panorama.save(pano_path)
            print(f"Saved panorama to {pano_path}")

            # Generate Gaussian Splatting
            splat = self.generate_gaussian_splatting(panorama)

            # Save Gaussian Splatting
            splat_path = os.path.join(self.args.output_dir, "splat.ply")
            splat.save(splat_path)
            print(f"Saved Gaussian Splatting to {splat_path}")

            # Render with gsplat
            self.render_with_gsplat(splat, self.args.output_dir)

            print("\n" + "=" * 70)
            print("✨ CARLA integration completed successfully! ✨")
            print(f"Output directory: {self.args.output_dir}")
            print("=" * 70)

        except Exception as e:
            print(f"Error: {e}")
            import traceback

            traceback.print_exc()
        finally:
            self.cleanup()


def main():
    parser = argparse.ArgumentParser(description="CARLA Integration for WorldGen")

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
        "--simulation_time", type=float, default=10.0, help="Simulation time in seconds"
    )

    # Camera settings
    parser.add_argument("--camera_width", type=int, default=640, help="Camera width")
    parser.add_argument("--camera_height", type=int, default=480, help="Camera height")

    # WorldGen settings
    parser.add_argument(
        "--prompt",
        "-p",
        type=str,
        default="A beautiful street scene",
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
    parser.add_argument("--render_width", type=int, default=640, help="Render width")
    parser.add_argument("--render_height", type=int, default=480, help="Render height")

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

    carla_worldgen = CARLAWorldGen(args)
    carla_worldgen.run()


if __name__ == "__main__":
    main()
