import numpy as np
import random
import numbers
import scipy
import scipy.ndimage
import scipy.interpolate
import scipy.stats
import numpy as np
import torch
import copy
from collections.abc import Sequence, Mapping
import numba
from numba import njit, prange

class CenterShiftGrid(object):
    """
    Grid Coordinate의 최소값을 빼서 (0,0,0) 근처로 당겨주는 클래스.
    Octree Depth 에러를 방지하기 위해 필수적입니다.
    """
    def __call__(self, data_dict):
        if "grid_coord" in data_dict:
            # grid_coord는 정수이므로 min을 빼서 0으로 맞춤
            data_dict["grid_coord"] -= data_dict["grid_coord"].min(axis=0)
        return data_dict

class CenterShift(object):
    def __init__(self, apply_z=True):
        self.apply_z = apply_z

    def __call__(self, data_dict):
        if "coord" in data_dict.keys():
            x_min, y_min, z_min = data_dict["coord"].min(axis=0)
            x_max, y_max, _ = data_dict["coord"].max(axis=0)
            if self.apply_z:
                shift = [(x_min + x_max) / 2, (y_min + y_max) / 2, z_min]
            else:
                shift = [(x_min + x_max) / 2, (y_min + y_max) / 2, 0]
            data_dict["coord"] -= shift
        return data_dict,shift

class NormalizeColor(object):
    def __call__(self, data_dict):
        if "color" in data_dict.keys():
            data_dict["color"] = data_dict["color"] / 127.5 - 1
        return data_dict

class ToTensor(object):
    def __call__(self, data):
        if isinstance(data, torch.Tensor):
            return data
        elif isinstance(data, str):
            # note that str is also a kind of sequence, judgement should before sequence
            return data
        elif isinstance(data, int):
            return torch.LongTensor([data])
        elif isinstance(data, float):
            return torch.FloatTensor([data])
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, bool):
            return torch.from_numpy(data)
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.integer):
            return torch.from_numpy(data).long()
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.floating):
            return torch.from_numpy(data).float()
        elif isinstance(data, Mapping):
            result = {sub_key: self(item) for sub_key, item in data.items()}
            return result
        elif isinstance(data, Sequence):
            result = [self(item) for item in data]
            return result
        else:
            raise TypeError(f"type {type(data)} cannot be converted to tensor.")

class Collect(object):
    def __init__(self, keys, offset_keys_dict=None, **kwargs):
        """
        e.g. Collect(keys=[coord], feat_keys=[coord, color])
        """
        if offset_keys_dict is None:
            offset_keys_dict = dict(offset="coord")
        self.keys = keys
        self.offset_keys = offset_keys_dict
        self.kwargs = kwargs

    def __call__(self, data_dict):
        data = dict()
        if isinstance(self.keys, str):
            self.keys = [self.keys]
        for key in self.keys:
            data[key] = data_dict[key]
        for key, value in self.offset_keys.items():
            data[key] = torch.tensor([data_dict[value].shape[0]])
        for name, keys in self.kwargs.items():
            name = name.replace("_keys", "")
            assert isinstance(keys, Sequence)
            data[name] = torch.cat([data_dict[key].float() for key in keys], dim=1)
        return data


class GridSample(object):
    def __init__(
        self,
        grid_size=0.05,
        hash_type="fnv",
        mode="train",
        keys=("coord", "color"),
        return_inverse=False,
        return_grid_coord=False,
        return_min_coord=False,
        return_displacement=False,
        project_displacement=False,
    ):
        self.grid_size = grid_size
        self.hash = self.fnv_hash_vec if hash_type == "fnv" else self.ravel_hash_vec
        assert mode in ["train", "test"]
        self.mode = mode
        self.keys = keys
        self.return_inverse = return_inverse
        self.return_grid_coord = return_grid_coord
        self.return_min_coord = return_min_coord
        self.return_displacement = return_displacement
        self.project_displacement = project_displacement

    def __call__(self, data_dict):
        assert "coord" in data_dict.keys()
        scaled_coord = data_dict["coord"] / np.array(self.grid_size)
        grid_coord = np.floor(scaled_coord).astype(int)
        min_coord = grid_coord.min(0)
        grid_coord -= min_coord
        scaled_coord -= min_coord
        min_coord = min_coord * np.array(self.grid_size)
        key = self.hash(grid_coord)
        idx_sort = np.argsort(key)
        key_sort = key[idx_sort]
        _, inverse, count = np.unique(key_sort, return_inverse=True, return_counts=True)
        
        if self.mode == "train":  # train mode
            idx_select = (
                np.cumsum(np.insert(count, 0, 0)[0:-1])
                + np.random.randint(0, count.max(), count.size) % count
            )
            idx_unique = idx_sort[idx_select]
            if "sampled_index" in data_dict:
                # for ScanNet data efficient, we need to make sure labeled point is sampled.
                idx_unique = np.unique(
                    np.append(idx_unique, data_dict["sampled_index"])
                )
                mask = np.zeros_like(data_dict["segment"]).astype(bool)
                mask[data_dict["sampled_index"]] = True
                data_dict["sampled_index"] = np.where(mask[idx_unique])[0]
            if self.return_inverse:
                data_dict["inverse"] = np.zeros_like(inverse)
                data_dict["inverse"][idx_sort] = inverse
            if self.return_grid_coord:
                data_dict["grid_coord"] = grid_coord[idx_unique]
            if self.return_min_coord:
                data_dict["min_coord"] = min_coord.reshape([1, 3])
            if self.return_displacement:
                displacement = (
                    scaled_coord - grid_coord - 0.5
                )  # [0, 1] -> [-0.5, 0.5] displacement to center
                if self.project_displacement:
                    displacement = np.sum(
                        displacement * data_dict["normal"], axis=-1, keepdims=True
                    )
                data_dict["displacement"] = displacement[idx_unique]
            for key in self.keys:
                data_dict[key] = data_dict[key][idx_unique]
            return data_dict

        elif self.mode == "test":  # test mode
            data_part_list = []
            for i in range(count.max()):
                idx_select = np.cumsum(np.insert(count, 0, 0)[0:-1]) + i % count
                idx_part = idx_sort[idx_select]
                data_part = dict(index=idx_part)
                if self.return_inverse:
                    data_dict["inverse"] = np.zeros_like(inverse)
                    data_dict["inverse"][idx_sort] = inverse
                if self.return_grid_coord:
                    data_part["grid_coord"] = grid_coord[idx_part]
                if self.return_min_coord:
                    data_part["min_coord"] = min_coord.reshape([1, 3])
                if self.return_displacement:
                    displacement = (
                        scaled_coord - grid_coord - 0.5
                    )  # [0, 1] -> [-0.5, 0.5] displacement to center
                    if self.project_displacement:
                        displacement = np.sum(
                            displacement * data_dict["normal"], axis=-1, keepdims=True
                        )
                    data_dict["displacement"] = displacement[idx_part]
                for key in data_dict.keys():
                    if key in self.keys:
                        data_part[key] = data_dict[key][idx_part]
                    else:
                        data_part[key] = data_dict[key]
                data_part_list.append(data_part)
            return data_part_list
        else:
            raise NotImplementedError

    # @staticmethod
    # def ravel_hash_vec(arr):
    #     """
    #     Ravel the coordinates after subtracting the min coordinates.
    #     """
    #     assert arr.ndim == 2
    #     arr = arr.copy()
    #     arr -= arr.min(0)
    #     arr = arr.astype(np.uint64, copy=False)
    #     arr_max = arr.max(0).astype(np.uint64) + 1

    #     keys = np.zeros(arr.shape[0], dtype=np.uint64)
    #     # Fortran style indexing
    #     for j in range(arr.shape[1] - 1):
    #         keys += arr[:, j]
    #         keys *= arr_max[j + 1]
    #     keys += arr[:, -1]
    #     return keys

    @staticmethod
    @njit(cache=True)
    def ravel_hash_vec(arr):
        """
        Ravel Hash optimized with Numba.
        """
        n_points, n_dim = arr.shape
        
        # Copy to avoid modifying original array if needed, 
        # but here we assume arr is already pre-processed (min subtracted)
        arr_min = np.empty(n_dim, dtype=np.int64)
        arr_max = np.empty(n_dim, dtype=np.uint64)
        
        # Find min/max manually to allow fusion
        for j in range(n_dim):
            min_val = arr[0, j]
            max_val = arr[0, j]
            for i in range(1, n_points):
                val = arr[i, j]
                if val < min_val: min_val = val
                if val > max_val: max_val = val
            arr_min[j] = min_val
            arr_max[j] = np.uint64(max_val - min_val) + 1

        keys = np.zeros(n_points, dtype=np.uint64)
        
        for i in range(n_points):
            current_key = np.uint64(0)
            for j in range(n_dim - 1):
                val = np.uint64(arr[i, j] - arr_min[j])
                current_key += val
                current_key *= arr_max[j + 1]
            current_key += np.uint64(arr[i, -1] - arr_min[-1])
            keys[i] = current_key
            
        return keys

    # @staticmethod
    # def fnv_hash_vec(arr):
    #     """
    #     FNV64-1A
    #     """
    #     assert arr.ndim == 2
    #     # Floor first for negative coordinates
    #     arr = arr.copy()
    #     arr = arr.astype(np.uint64, copy=False)
    #     hashed_arr = np.uint64(14695981039346656037) * np.ones(
    #         arr.shape[0], dtype=np.uint64
    #     )
    #     for j in range(arr.shape[1]):
    #         hashed_arr *= np.uint64(1099511628211)
    #         hashed_arr = np.bitwise_xor(hashed_arr, arr[:, j])
    #     return hashed_arr
    
    @staticmethod
    @njit(cache=True)
    def fnv_hash_vec(arr):
        """
        FNV64-1A Hash optimized with Numba.
        Avoids large intermediate array allocations of NumPy.
        """
        n_points, n_dim = arr.shape
        # FNV parameters
        fnv_prime = np.uint64(1099511628211)
        offset_basis = np.uint64(14695981039346656037)
        
        # Output array
        hashed_arr = np.empty(n_points, dtype=np.uint64)
        
        for i in range(n_points):
            h = offset_basis
            for j in range(n_dim):
                h *= fnv_prime
                # XOR with coordinate (cast to uint64)
                h = h ^ np.uint64(arr[i, j])
            hashed_arr[i] = h
            
        return hashed_arr



class SphereCrop(object):
    def __init__(self, point_max=80000, sample_rate=None, mode="random"):
        self.point_max = point_max
        self.sample_rate = sample_rate
        assert mode in ["random", "center", "all"]
        self.mode = mode

    def __call__(self, data_dict):
        point_max = (
            int(self.sample_rate * data_dict["coord"].shape[0])
            if self.sample_rate is not None
            else self.point_max
        )

        assert "coord" in data_dict.keys()
        # if self.mode == "all":
        #     # TODO: Optimize
        #     if "index" not in data_dict.keys():
        #         data_dict["index"] = np.arange(data_dict["coord"].shape[0])
        #     data_part_list = []
        #     # coord_list, color_list, dist2_list, idx_list, offset_list = [], [], [], [], []
        #     if data_dict["coord"].shape[0] > point_max:
        #         coord_p, idx_uni = np.random.rand(
        #             data_dict["coord"].shape[0]
        #         ) * 1e-3, np.array([])
        #         while idx_uni.size != data_dict["index"].shape[0]:
        #             init_idx = np.argmin(coord_p)
        #             dist2 = np.sum(
        #                 np.power(data_dict["coord"] - data_dict["coord"][init_idx], 2),
        #                 1,
        #             )
        #             idx_crop = np.argsort(dist2)[:point_max]

        #             data_crop_dict = dict()
        #             if "coord" in data_dict.keys():
        #                 data_crop_dict["coord"] = data_dict["coord"][idx_crop]
        #             if "grid_coord" in data_dict.keys():
        #                 data_crop_dict["grid_coord"] = data_dict["grid_coord"][idx_crop]
        #             if "normal" in data_dict.keys():
        #                 data_crop_dict["normal"] = data_dict["normal"][idx_crop]
        #             if "color" in data_dict.keys():
        #                 data_crop_dict["color"] = data_dict["color"][idx_crop]
        #             if "displacement" in data_dict.keys():
        #                 data_crop_dict["displacement"] = data_dict["displacement"][
        #                     idx_crop
        #                 ]
        #             if "strength" in data_dict.keys():
        #                 data_crop_dict["strength"] = data_dict["strength"][idx_crop]
        #             data_crop_dict["weight"] = dist2[idx_crop]
        #             data_crop_dict["index"] = data_dict["index"][idx_crop]
        #             data_part_list.append(data_crop_dict)

        #             delta = np.square(
        #                 1 - data_crop_dict["weight"] / np.max(data_crop_dict["weight"])
        #             )
        #             coord_p[idx_crop] += delta
        #             idx_uni = np.unique(
        #                 np.concatenate((idx_uni, data_crop_dict["index"]))
        #             )
        if self.mode == "all":
            if "index" not in data_dict.keys():
                data_dict["index"] = np.arange(data_dict["coord"].shape[0])
            data_part_list = []
            
            if data_dict["coord"].shape[0] > point_max:
                coord_p = np.random.rand(data_dict["coord"].shape[0]) * 1e-3
                idx_uni = np.array([], dtype=np.int64)
                
                # Loop condition
                while idx_uni.size != data_dict["index"].shape[0]:
                    init_idx = np.argmin(coord_p)
                    
                    # [Optimization] Numba를 사용하여 거리 계산 가속
                    # 기존: np.sum(np.power(..., 2), 1) -> 메모리 할당 큼
                    dist2 = compute_sq_dist_mat_njit(data_dict["coord"], data_dict["coord"][init_idx])
                    
                    idx_crop = np.argsort(dist2)[:point_max]
                    
                    data_crop_dict = dict()
                    # ... 데이터 복사 (키 필터링) ...
                    # 반복되는 키 복사 로직을 함수화하거나 기존대로 유지
                    for k in ["coord", "grid_coord", "normal", "color", "displacement", "strength", "segment", "instance"]:
                        if k in data_dict:
                            data_crop_dict[k] = data_dict[k][idx_crop]
                    
                    data_crop_dict["weight"] = dist2[idx_crop]
                    data_crop_dict["index"] = data_dict["index"][idx_crop]
                    data_part_list.append(data_crop_dict)

                    # Update logic
                    max_w = np.max(data_crop_dict["weight"])
                    if max_w > 0:
                        delta = np.square(1 - data_crop_dict["weight"] / max_w)
                        coord_p[idx_crop] += delta
                    
                    idx_uni = np.unique(np.concatenate((idx_uni, data_crop_dict["index"])))
        
            else:
                data_crop_dict = data_dict.copy()
                data_crop_dict["weight"] = np.zeros(data_dict["coord"].shape[0])
                data_crop_dict["index"] = data_dict["index"]
                data_part_list.append(data_crop_dict)
            return data_part_list
        # mode is "random" or "center"
        elif data_dict["coord"].shape[0] > point_max:
            if self.mode == "random":
                center = data_dict["coord"][
                    np.random.randint(data_dict["coord"].shape[0])
                ]
            elif self.mode == "center":
                center = data_dict["coord"][data_dict["coord"].shape[0] // 2]
            else:
                raise NotImplementedError
            idx_crop = np.argsort(np.sum(np.square(data_dict["coord"] - center), 1))[
                :point_max
            ]
            if "coord" in data_dict.keys():
                data_dict["coord"] = data_dict["coord"][idx_crop]
            if "origin_coord" in data_dict.keys():
                data_dict["origin_coord"] = data_dict["origin_coord"][idx_crop]
            if "grid_coord" in data_dict.keys():
                data_dict["grid_coord"] = data_dict["grid_coord"][idx_crop]
            if "color" in data_dict.keys():
                data_dict["color"] = data_dict["color"][idx_crop]
            if "normal" in data_dict.keys():
                data_dict["normal"] = data_dict["normal"][idx_crop]
            if "segment" in data_dict.keys():
                data_dict["segment"] = data_dict["segment"][idx_crop]
            if "instance" in data_dict.keys():
                data_dict["instance"] = data_dict["instance"][idx_crop]
            if "displacement" in data_dict.keys():
                data_dict["displacement"] = data_dict["displacement"][idx_crop]
            if "strength" in data_dict.keys():
                data_dict["strength"] = data_dict["strength"][idx_crop]
        return data_dict
    

class CameraInfo():
    """ Camera intrisics for point cloud creation. """

    def __init__(self, width, height, fx, fy, cx, cy, scale):
        self.width = width
        self.height = height
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.scale = scale


def create_point_cloud_from_depth_image(depth, camera, organized=True):
    """ Generate point cloud using depth image only.

        Input:
            depth: [numpy.ndarray, (H,W), numpy.float32]
                depth image
            camera: [CameraInfo]
                camera intrinsics
            organized: bool
                whether to keep the cloud in image shape (H,W,3)

        Output:
            cloud: [numpy.ndarray, (H,W,3)/(H*W,3), numpy.float32]
                generated cloud, (H,W,3) for organized=True, (H*W,3) for organized=False
    """
    assert (depth.shape[0] == camera.height and depth.shape[1] == camera.width)
    xmap = np.arange(camera.width)
    ymap = np.arange(camera.height)
    xmap, ymap = np.meshgrid(xmap, ymap)
    points_z = depth / camera.scale
    points_x = (xmap - camera.cx) * points_z / camera.fx
    points_y = (ymap - camera.cy) * points_z / camera.fy
    cloud = np.stack([points_x, points_y, points_z], axis=-1)
    if not organized:
        cloud = cloud.reshape([-1, 3])
    return cloud



# def transform_point_cloud(cloud, transform, format='4x4'):
#     """ Transform points to new coordinates with transformation matrix.

#         Input:
#             cloud: [np.ndarray, (N,3), np.float32]
#                 points in original coordinates
#             transform: [np.ndarray, (3,3)/(3,4)/(4,4), np.float32]
#                 transformation matrix, could be rotation only or rotation+translation
#             format: [string, '3x3'/'3x4'/'4x4']
#                 the shape of transformation matrix
#                 '3x3' --> rotation matrix
#                 '3x4'/'4x4' --> rotation matrix + translation matrix

#         Output:
#             cloud_transformed: [np.ndarray, (N,3), np.float32]
#                 points in new coordinates
#     """
#     if not (format == '3x3' or format == '4x4' or format == '3x4'):
#         raise ValueError('Unknown transformation format, only support \'3x3\' or \'4x4\' or \'3x4\'.')
#     if format == '3x3':
#         cloud_transformed = np.dot(transform, cloud.T).T
#     elif format == '4x4' or format == '3x4':
#         ones = np.ones(cloud.shape[0])[:, np.newaxis]
#         cloud_ = np.concatenate([cloud, ones], axis=1)
#         cloud_transformed = np.dot(transform, cloud_.T).T
#         cloud_transformed = cloud_transformed[:, :3]
#     return cloud_transformed

@njit(cache=True)
def transform_point_cloud(cloud, transform):
    """
    Applies 4x4 or 3x3 transformation using Numba.
    Automatically detects if transform is 3x3, 3x4, or 4x4.
    """
    n_points = cloud.shape[0]
    out = np.empty((n_points, 3), dtype=np.float32)
    
    r_rows, r_cols = transform.shape
    
    # Case: Rotation only (3x3)
    if r_rows == 3 and r_cols == 3:
        for i in range(n_points):
            for j in range(3):
                out[i, j] = (cloud[i, 0] * transform[j, 0] + 
                             cloud[i, 1] * transform[j, 1] + 
                             cloud[i, 2] * transform[j, 2])

    # Case: Rotation + Translation (3x4 or 4x4)
    else:
        # If 4x4, we only use the top 3x4 part
        for i in range(n_points):
            for j in range(3):
                out[i, j] = (cloud[i, 0] * transform[j, 0] + 
                             cloud[i, 1] * transform[j, 1] + 
                             cloud[i, 2] * transform[j, 2] +
                             transform[j, 3]) # Translation
    return out

@njit(parallel=True, cache=True)
def compute_sq_dist_mat_njit(coords, query_point):
    """
    Computes squared Euclidean distance between all points and a query point.
    Much faster than np.sum((coords - query)**2, axis=1).
    """
    n_points = coords.shape[0]
    dist2 = np.empty(n_points, dtype=np.float32)
    
    qx, qy, qz = query_point[0], query_point[1], query_point[2]
    
    for i in prange(n_points):
        dx = coords[i, 0] - qx
        dy = coords[i, 1] - qy
        dz = coords[i, 2] - qz
        dist2[i] = dx*dx + dy*dy + dz*dz
        
    return dist2


# def get_workspace_mask(cloud, seg, trans=None, organized=True, outlier=0):
#     """ Keep points in workspace as input.

#         Input:
#             cloud: [np.ndarray, (H,W,3), np.float32]
#                 scene point cloud
#             seg: [np.ndarray, (H,W,), np.uint8]
#                 segmantation label of scene points
#             trans: [np.ndarray, (4,4), np.float32]
#                 transformation matrix for scene points, default: None.
#             organized: [bool]
#                 whether to keep the cloud in image shape (H,W,3)
#             outlier: [float]
#                 if the distance between a point and workspace is greater than outlier, the point will be removed
                
#         Output:
#             workspace_mask: [np.ndarray, (H,W)/(H*W,), np.bool]
#                 mask to indicate whether scene points are in workspace
#     """
#     if organized:
#         h, w, _ = cloud.shape
#         cloud = cloud.reshape([h * w, 3])
#         seg = seg.reshape(h * w)
#     if trans is not None:
#         cloud = transform_point_cloud(cloud, trans)
#     foreground = cloud[seg > 0]
#     xmin, ymin, zmin = foreground.min(axis=0)
#     xmax, ymax, zmax = foreground.max(axis=0)
#     mask_x = ((cloud[:, 0] > xmin - outlier) & (cloud[:, 0] < xmax + outlier))
#     mask_y = ((cloud[:, 1] > ymin - outlier) & (cloud[:, 1] < ymax + outlier))
#     mask_z = ((cloud[:, 2] > zmin - outlier) & (cloud[:, 2] < zmax + outlier))
#     workspace_mask = (mask_x & mask_y & mask_z)
#     if organized:
#         workspace_mask = workspace_mask.reshape([h, w])

#     return workspace_mask


def get_workspace_mask(cloud, seg, trans=None, outlier=0):
    """ Keep points in workspace as input.
        Workspace here refers to the space with objects.

        Input:
            cloud: [np.ndarray, (H,W,3), np.float32]
                scene point cloud
            seg: [np.ndarray, (H,W,), np.uint8]
                segmantation label of scene points
            trans: [np.ndarray, (4,4), np.float32]
                transformation matrix for scene points, default: None.
            organized: [bool]
                whether to keep the cloud in image shape (H,W,3)
            outlier: [float]
                if the distance between a point and workspace is greater than outlier, the point will be removed

        Output:
            workspace_mask: [np.ndarray, (H,W)/(H*W,), np.bool]
                mask to indicate whether scene points are in workspace
    """
    h, w, _ = cloud.shape
    cloud = cloud.reshape([h * w, 3])
    seg = seg.reshape(h * w)
    if trans is not None:
        cloud = transform_point_cloud_4x4_njit(cloud, trans)
    foreground = cloud[seg > 0]
    xmin, ymin, zmin = foreground.min(axis=0)
    xmax, ymax, zmax = foreground.max(axis=0)
    mask_x = ((cloud[:, 0] > xmin - outlier) & (cloud[:, 0] < xmax + outlier))
    mask_y = ((cloud[:, 1] > ymin - outlier) & (cloud[:, 1] < ymax + outlier))
    mask_z = ((cloud[:, 2] > zmin - outlier) & (cloud[:, 2] < zmax + outlier))
    workspace_mask = (mask_x & mask_y & mask_z)
    workspace_mask = workspace_mask.reshape([h, w])

    return workspace_mask

def visualize_masked_cloud(
    cloud,
    mask,
    color=[1.0, 0.0, 0.0],
    title="Masked Cloud",
    base_cloud=None,
    base_color=[0.6, 0.6, 0.6]
):
    """
    cloud: (N,3)
    mask:  (N,) bool
    """

    geoms = []

    if base_cloud is not None:
        base_pcd = o3d.geometry.PointCloud()
        base_pcd.points = o3d.utility.Vector3dVector(base_cloud.astype(np.float64))
        base_pcd.paint_uniform_color(base_color)
        geoms.append(base_pcd)

    masked_pcd = o3d.geometry.PointCloud()
    masked_pcd.points = o3d.utility.Vector3dVector(
        cloud[mask].astype(np.float64)
    )
    masked_pcd.paint_uniform_color(color)

    geoms.append(masked_pcd)

    coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
    geoms.append(coord)

    o3d.visualization.draw_geometries(geoms, window_name=title)
    
def get_target_surrounding_mask(cloud, seg, obj_id, trans=None, outlier=0.05):
    """ Get mask for points surrounding a target object.
    
    This function creates a mask for points that are within a certain distance
    (outlier) from the target object specified by obj_id.
    
    Input:
        cloud: [np.ndarray, (H,W,3) or (N,3), np.float32]
            scene point cloud (organized or unorganized)
        seg: [np.ndarray, (H,W,) or (N,), np.uint8]
            segmentation label of scene points
        obj_id: [int]
            target object ID to get surrounding mask for
        trans: [np.ndarray, (4,4), np.float32]
            transformation matrix for scene points, default: None.
        outlier: [float]
            if the distance between a point and target object is greater than outlier, 
            the point will be excluded from the mask
            
    Output:
        target_surrounding_mask: [np.ndarray, (H,W)/(H*W,)/(N,), np.bool]
            mask to indicate whether scene points are in the surrounding area of target object
    """
    # ✅ 2차원 배열(이미 reshape된 경우)과 3차원 배열(organized) 모두 처리
    original_shape = cloud.shape
    if len(cloud.shape) == 3:
        # 3차원 배열 (H, W, 3) - organized
        h, w, _ = cloud.shape
        cloud = cloud.reshape([h * w, 3])
        seg = seg.reshape(h * w)
        need_reshape = True
    else:
        # 2차원 배열 (N, 3) - 이미 reshape됨
        h, w = None, None
        need_reshape = False
    if trans is not None:
        cloud = transform_point_cloud_4x4_njit(cloud, trans)
    foreground = cloud[seg == obj_id]
    center = foreground.mean(axis=0)
    dist = np.linalg.norm(foreground - center, axis=1)

    r = np.percentile(dist, 97)  # 상위 5% 제거
    foreground_filtered = foreground[dist < r]
    if foreground_filtered.shape[0] > 0:
            foreground = foreground_filtered
    else:
        # 필터링했더니 다 사라지면, 그냥 원본(foreground)을 씀
        pass

    xmin, ymin, zmin = foreground.min(axis=0)
    xmax, ymax, zmax = foreground.max(axis=0)
    mask_x = ((cloud[:, 0] > xmin - outlier) & (cloud[:, 0] < xmax + outlier))
    mask_y = ((cloud[:, 1] > ymin - outlier) & (cloud[:, 1] < ymax + outlier))
    mask_z = ((cloud[:, 2] > zmin - outlier) & (cloud[:, 2] < zmax + outlier))
    #mask_z = cloud[:, 2]
    workspace_mask = (mask_x & mask_y & mask_z)
    #workspace_mask = (mask_x & mask_y)

    # ✅ Reshape to original shape if needed
    if need_reshape:
        workspace_mask = workspace_mask.reshape([h, w])
    # 2차원 배열인 경우 그대로 반환 (이미 올바른 shape)

    # debug 파라미터는 사용하지 않으므로 제거 (필요시 추가 가능)
    # if debug:
    #     foreground_mask = (seg == obj_id)
    #     visualize_masked_cloud(
    #         cloud,
    #         foreground_mask,
    #         color=[1.0, 0.0, 0.0],
    #         title="Target Foreground",
    #         base_cloud=cloud
    #     )
    #     # visualize_masked_cloud(cloud, workspace_mask,
    #     #                     title="Final Surrounding Mask",
    #     #                     base_cloud=cloud)
    return workspace_mask

@numba.njit(cache=True)
def transform_point_cloud_4x4_njit(cloud, transform):
    mat_3x4 = transform[:3, :]
    mat_3x4_T_contig = np.ascontiguousarray(mat_3x4.T)
    ones = np.ones((cloud.shape[0], 1), dtype=cloud.dtype)
    cloud_homogeneous = np.concatenate((cloud, ones), axis=1)
    cloud_transformed = np.dot(cloud_homogeneous, mat_3x4_T_contig)
    return cloud_transformed