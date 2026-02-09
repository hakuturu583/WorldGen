#!/usr/bin/env python3
"""
CARLA Integration with Cube Map approach for 360-degree panorama
Uses 6 cameras (front, back, left, right, up, down) to create equirectangular panorama
"""

import os
import sys
import glob
import numpy as np
from PIL import Image
import cv2

# Add CARLA Python API to path
CARLA_EGG_PATH = os.environ.get("CARLA_PYTHON_API_PATH", None)
if CARLA_EGG_PATH and os.path.exists(CARLA_EGG_PATH):
    sys.path.append(CARLA_EGG_PATH)
else:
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
    sys.exit(1)


def cubemap_to_equirectangular(
    front, back, left, right, up, down, width=2048, height=1024
):
    """
    Convert cube map faces to equirectangular projection
    WorldGen convention: +X right, +Y down (so -Y up), +Z forward
    Panorama center (x=width/2) maps to +Z direction (front)
    """
    output = np.zeros((height, width, 3), dtype=np.uint8)

    for y in range(height):
        for x in range(width):
            # Convert pixel to spherical coordinates (WorldGen convention)
            theta = (x / width) * 2 * np.pi - np.pi  # Longitude: -π to π
            phi = np.pi / 2 - (y / height) * np.pi  # Latitude: +π/2 to -π/2

            # Convert spherical to Cartesian coordinates (WorldGen convention)
            # theta=0 (center) -> +Z (forward), theta=π/2 -> +X (right)
            cx = np.cos(phi) * np.sin(theta)  # X component
            cy = -np.sin(phi)  # Y component (negated, +Y is down)
            cz = np.cos(phi) * np.cos(theta)  # Z component

            # Determine which cube face to sample from (WorldGen convention)
            abs_x, abs_y, abs_z = abs(cx), abs(cy), abs(cz)

            if abs_z >= abs_x and abs_z >= abs_y:
                # Front (+Z) or Back (-Z) face
                if cz > 0:
                    # Front face: looking at +Z
                    face = front
                    u = (cx / abs_z + 1) / 2
                    v = (-cy / abs_z + 1) / 2
                else:
                    # Back face: looking at -Z
                    face = back
                    u = (-cx / abs_z + 1) / 2
                    v = (-cy / abs_z + 1) / 2
            elif abs_x >= abs_y and abs_x >= abs_z:
                # Right (+X) or Left (-X) face
                if cx > 0:
                    # Right face: looking at +X
                    face = right
                    u = (-cz / abs_x + 1) / 2
                    v = (-cy / abs_x + 1) / 2
                else:
                    # Left face: looking at -X
                    face = left
                    u = (cz / abs_x + 1) / 2
                    v = (-cy / abs_x + 1) / 2
            else:
                # Up (-Y) or Down (+Y) face
                if cy < 0:
                    # Up face: looking at -Y (up in world)
                    face = up
                    u = (cx / abs_y + 1) / 2
                    v = (cz / abs_y + 1) / 2
                else:
                    # Down face: looking at +Y (down in world)
                    face = down
                    u = (cx / abs_y + 1) / 2
                    v = (-cz / abs_y + 1) / 2

            # Sample from the face
            face_h, face_w = face.shape[:2]
            px = int(u * (face_w - 1))
            py = int(v * (face_h - 1))
            px = np.clip(px, 0, face_w - 1)
            py = np.clip(py, 0, face_h - 1)

            output[y, x] = face[py, px]

    return output


# Test function
if __name__ == "__main__":
    # Create test cube map faces (colored squares)
    size = 512
    front = np.full((size, size, 3), [255, 0, 0], dtype=np.uint8)  # Red
    back = np.full((size, size, 3), [0, 255, 0], dtype=np.uint8)  # Green
    left = np.full((size, size, 3), [0, 0, 255], dtype=np.uint8)  # Blue
    right = np.full((size, size, 3), [255, 255, 0], dtype=np.uint8)  # Yellow
    up = np.full((size, size, 3), [255, 0, 255], dtype=np.uint8)  # Magenta
    down = np.full((size, size, 3), [0, 255, 255], dtype=np.uint8)  # Cyan

    # Convert to equirectangular
    equirect = cubemap_to_equirectangular(front, back, left, right, up, down)

    # Save test image
    Image.fromarray(equirect).save("test_equirectangular.png")
    print("Saved test_equirectangular.png")
