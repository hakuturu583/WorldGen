"""
Rotation matrix and quaternion transformation utilities.
Replaces pytorch3d.transforms dependency.
"""

import torch


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation matrices to quaternions.

    Args:
        matrix: Rotation matrices with shape (..., 3, 3)

    Returns:
        quaternions with shape (..., 4) in wxyz order
    """
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}")

    batch_dim = matrix.shape[:-2]
    matrix = matrix.reshape(-1, 3, 3)
    num_matrices = matrix.shape[0]

    # Allocate quaternions
    quat = torch.zeros((num_matrices, 4), dtype=matrix.dtype, device=matrix.device)

    # Compute trace
    trace = matrix[:, 0, 0] + matrix[:, 1, 1] + matrix[:, 2, 2]

    # Case 1: trace > 0
    mask0 = trace > 0
    if mask0.any():
        s = torch.sqrt(trace[mask0] + 1.0) * 2  # s = 4 * qw
        quat[mask0, 0] = 0.25 * s
        quat[mask0, 1] = (matrix[mask0, 2, 1] - matrix[mask0, 1, 2]) / s
        quat[mask0, 2] = (matrix[mask0, 0, 2] - matrix[mask0, 2, 0]) / s
        quat[mask0, 3] = (matrix[mask0, 1, 0] - matrix[mask0, 0, 1]) / s

    # Case 2: m00 is the largest diagonal element
    mask1 = (
        (~mask0)
        & (matrix[:, 0, 0] > matrix[:, 1, 1])
        & (matrix[:, 0, 0] > matrix[:, 2, 2])
    )
    if mask1.any():
        s = (
            torch.sqrt(
                1.0 + matrix[mask1, 0, 0] - matrix[mask1, 1, 1] - matrix[mask1, 2, 2]
            )
            * 2
        )
        quat[mask1, 0] = (matrix[mask1, 2, 1] - matrix[mask1, 1, 2]) / s
        quat[mask1, 1] = 0.25 * s
        quat[mask1, 2] = (matrix[mask1, 0, 1] + matrix[mask1, 1, 0]) / s
        quat[mask1, 3] = (matrix[mask1, 0, 2] + matrix[mask1, 2, 0]) / s

    # Case 3: m11 is the largest diagonal element
    mask2 = (~mask0) & (~mask1) & (matrix[:, 1, 1] > matrix[:, 2, 2])
    if mask2.any():
        s = (
            torch.sqrt(
                1.0 + matrix[mask2, 1, 1] - matrix[mask2, 0, 0] - matrix[mask2, 2, 2]
            )
            * 2
        )
        quat[mask2, 0] = (matrix[mask2, 0, 2] - matrix[mask2, 2, 0]) / s
        quat[mask2, 1] = (matrix[mask2, 0, 1] + matrix[mask2, 1, 0]) / s
        quat[mask2, 2] = 0.25 * s
        quat[mask2, 3] = (matrix[mask2, 1, 2] + matrix[mask2, 2, 1]) / s

    # Case 4: m22 is the largest diagonal element
    mask3 = (~mask0) & (~mask1) & (~mask2)
    if mask3.any():
        s = (
            torch.sqrt(
                1.0 + matrix[mask3, 2, 2] - matrix[mask3, 0, 0] - matrix[mask3, 1, 1]
            )
            * 2
        )
        quat[mask3, 0] = (matrix[mask3, 1, 0] - matrix[mask3, 0, 1]) / s
        quat[mask3, 1] = (matrix[mask3, 0, 2] + matrix[mask3, 2, 0]) / s
        quat[mask3, 2] = (matrix[mask3, 1, 2] + matrix[mask3, 2, 1]) / s
        quat[mask3, 3] = 0.25 * s

    # Reshape to original batch dimensions
    return quat.reshape(*batch_dim, 4)


def quaternion_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternions to rotation matrices.

    Args:
        quaternion: Quaternions with shape (..., 4) in wxyz order

    Returns:
        Rotation matrices with shape (..., 3, 3)
    """
    if quaternion.size(-1) != 4:
        raise ValueError(f"Invalid quaternion shape {quaternion.shape}")

    # Normalize quaternion
    quaternion = quaternion / torch.norm(quaternion, dim=-1, keepdim=True)

    batch_dim = quaternion.shape[:-1]
    quaternion = quaternion.reshape(-1, 4)

    w, x, y, z = quaternion[:, 0], quaternion[:, 1], quaternion[:, 2], quaternion[:, 3]

    # Compute rotation matrix elements
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z

    matrix = torch.zeros(
        (quaternion.shape[0], 3, 3), dtype=quaternion.dtype, device=quaternion.device
    )

    matrix[:, 0, 0] = 1 - 2 * (yy + zz)
    matrix[:, 0, 1] = 2 * (xy - wz)
    matrix[:, 0, 2] = 2 * (xz + wy)

    matrix[:, 1, 0] = 2 * (xy + wz)
    matrix[:, 1, 1] = 1 - 2 * (xx + zz)
    matrix[:, 1, 2] = 2 * (yz - wx)

    matrix[:, 2, 0] = 2 * (xz - wy)
    matrix[:, 2, 1] = 2 * (yz + wx)
    matrix[:, 2, 2] = 1 - 2 * (xx + yy)

    # Reshape to original batch dimensions
    return matrix.reshape(*batch_dim, 3, 3)
