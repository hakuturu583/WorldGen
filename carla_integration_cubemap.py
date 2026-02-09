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
CARLA_EGG_PATH = os.environ.get('CARLA_PYTHON_API_PATH', None)
if CARLA_EGG_PATH and os.path.exists(CARLA_EGG_PATH):
    sys.path.append(CARLA_EGG_PATH)
else:
    carla_root = os.path.dirname(os.environ.get('CARLA_EXECUTABLE', '/home/masaya/Downloads/carla/Carla-0.10.0-Linux-Shipping/CarlaUnreal.sh'))
    possible_paths = [
        os.path.join(carla_root, 'PythonAPI/carla/dist'),
        '/opt/carla-simulator/PythonAPI/carla/dist',
    ]
    for path in possible_paths:
        if os.path.exists(path):
            egg_files = glob.glob(os.path.join(path, 'carla-*.egg'))
            if egg_files:
                sys.path.append(egg_files[0])
                break

try:
    import carla
except ImportError:
    print("Error: Could not import CARLA Python API")
    sys.exit(1)


def cubemap_to_equirectangular(front, back, left, right, up, down, width=2048, height=1024):
    """
    Convert cube map faces to equirectangular projection
    """
    output = np.zeros((height, width, 3), dtype=np.uint8)

    for y in range(height):
        for x in range(width):
            # Convert pixel to spherical coordinates
            theta = (x / width) * 2 * np.pi  # Longitude: 0 to 2π
            phi = (y / height) * np.pi  # Latitude: 0 to π

            # Convert spherical to Cartesian coordinates
            cx = np.sin(phi) * np.cos(theta)
            cy = np.cos(phi)
            cz = np.sin(phi) * np.sin(theta)

            # Determine which cube face to sample from
            abs_x, abs_y, abs_z = abs(cx), abs(cy), abs(cz)

            if abs_x >= abs_y and abs_x >= abs_z:
                # Left or Right face
                if cx > 0:
                    face = right
                    u = (-cz / abs_x + 1) / 2
                    v = (-cy / abs_x + 1) / 2
                else:
                    face = left
                    u = (cz / abs_x + 1) / 2
                    v = (-cy / abs_x + 1) / 2
            elif abs_y >= abs_x and abs_y >= abs_z:
                # Up or Down face
                if cy > 0:
                    face = up
                    u = (cx / abs_y + 1) / 2
                    v = (cz / abs_y + 1) / 2
                else:
                    face = down
                    u = (cx / abs_y + 1) / 2
                    v = (-cz / abs_y + 1) / 2
            else:
                # Front or Back face
                if cz > 0:
                    face = back
                    u = (cx / abs_z + 1) / 2
                    v = (-cy / abs_z + 1) / 2
                else:
                    face = front
                    u = (-cx / abs_z + 1) / 2
                    v = (-cy / abs_z + 1) / 2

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
