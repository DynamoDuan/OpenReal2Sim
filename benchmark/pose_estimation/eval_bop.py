import os
import glob
import cv2
import numpy as np
import torch
from torchvision import transforms
import pickle
import sys
from pathlib import Path

from tqdm import tqdm
from omegaconf import OmegaConf
import torch.nn.functional as F
from visdom import Visdom
from typing import Tuple, Optional, List
from pathlib import Path
from torch.utils.data import Dataset
import json
from pose_utils import parse_sym_info_to_symlabel, rot_diff_sym
import trimesh

REPO_DIR = str(Path.cwd() / Path('third_party/FoundationPose'))
sys.path.append(REPO_DIR)
from learning.training.predict_score import ScorePredictor
from learning.training.predict_pose_refine import PoseRefinePredictor
from estimater import FoundationPose
viz = Visdom()
import logging
logger = logging.getLogger(__name__)
import bdb
import nvdiffrast.torch as dr

glctx   = dr.RasterizeCudaContext()
scorer  = ScorePredictor()
refiner = PoseRefinePredictor()

def resize_rgb(rgb: np.ndarray, W: int, H: int) -> np.ndarray:
    return cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)

def resize_depth(depth: np.ndarray, W: int, H: int) -> np.ndarray:
    return cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)

def resize_mask(msk: np.ndarray, W: int, H: int) -> np.ndarray:
    return cv2.resize(msk, (W, H), interpolation=cv2.INTER_NEAREST)

class FoundationPoseReader:
    def __init__(self,
                 imgs: np.ndarray, # (N, H, W, 3) uint8
                 depths: np.ndarray, # (N, H, W) float32
                 Ks: np.ndarray, # (N, 3, 3) float32
                 mask_array: np.ndarray, # (N, H, W) uint8
                 shorter_side: Optional[int] = None,
                 zfar: float = float("inf")):
        assert imgs.ndim == 4 and imgs.shape[-1] == 3
        assert depths.ndim == 3
        assert Ks.ndim == 3 and Ks.shape[1:] == (3,3)
        assert mask_array is not None and mask_array.ndim == 3 and mask_array.shape[0] == imgs.shape[0]
        self.N, self.H0, self.W0 = imgs.shape[0], imgs.shape[1], imgs.shape[2]
        self.downscale = 1.0
        if shorter_side is not None:
            self.downscale = float(shorter_side) / float(min(self.H0, self.W0))
        self.H = int(round(self.H0 * self.downscale))
        self.W = int(round(self.W0 * self.downscale))
        self.colors = np.stack([resize_rgb(imgs[i], self.W, self.H) for i in range(self.N)], axis=0)
        self.depths = np.stack([resize_depth(depths[i], self.W, self.H) for i in range(self.N)], axis=0)
        self.Ks = Ks.copy().astype(np.float32)
        self.Ks[:, :2, :] *= self.downscale
        for i in range(self.N):
            d = self.depths[i]
            d[(d < 1e-3) | (d >= zfar)] = 0.0
            self.depths[i] = d
        self._masks: List[np.ndarray] = []
        for i in range(self.N):
            m = (mask_array[i] > 0).astype(np.uint8)
            m = resize_mask(m, self.W, self.H)
            self._masks.append(m)
        self.id_strs = [f"{i:06d}" for i in range(self.N)]

    def __len__(self) -> int: return self.N
    @property
    def K(self) -> np.ndarray: return self.Ks[0]
    def get_color(self, i: int) -> np.ndarray: return self.colors[i]
    def get_depth(self, i: int) -> np.ndarray: return self.depths[i]
    def get_mask(self, i: int) -> np.ndarray:  return self._masks[i]
    def get_K(self, i: int) -> np.ndarray: return self.Ks[i]



def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as quaternions to rotation matrices.

    Args:
        quaternions: quaternions with real part first,
            as tensor of shape (..., 4).

    Returns:
        Rotation matrices as tensor of shape (..., 3, 3).
    """
    r, i, j, k = torch.unbind(quaternions, -1)
    # pyre-fixme[58]: `/` is not supported for operand types `float` and `Tensor`.
    two_s = 2.0 / (quaternions * quaternions).sum(-1)

    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def average_quaternion_batch(Q, weights=None):
    """calculate the average quaternion of the multiple quaternions
    Args:
        Q (tensor): [B, num_quaternions, 4]
        weights (tensor, optional): [B, num_quaternions]. Defaults to None.

    Returns:
        oriented_q_avg: average quaternion, [B, 4]
    """
    
    if weights is None:
        weights = torch.ones((Q.shape[0], Q.shape[1]), device=Q.device) / Q.shape[1]
    A = torch.zeros((Q.shape[0], 4, 4), device=Q.device)
    weight_sum = torch.sum(weights, axis=-1)

    oriented_Q = ((Q[:, :, 0:1] > 0).float() - 0.5) * 2 * Q
    A = torch.einsum("abi,abk->abik", (oriented_Q, oriented_Q))
    A = torch.sum(torch.einsum("abij,ab->abij", (A, weights)), 1)
    A /= weight_sum.reshape(A.shape[0], -1).unsqueeze(-1).repeat(1, 4, 4)

    q_avg = torch.linalg.eigh(A)[1][:, :, -1]
    oriented_q_avg = ((q_avg[:, 0:1] > 0).float() - 0.5) * 2 * q_avg
    return oriented_q_avg



def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    """
    Returns torch.sqrt(torch.max(0, x))
    but with a zero subgradient where x is 0.
    """
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    ret[positive_mask] = torch.sqrt(x[positive_mask])
    return ret


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert rotations given as rotation matrices to quaternions.

    Args:
        matrix: Rotation matrices as tensor of shape (..., 3, 3).

    Returns:
        quaternions with real part first, as tensor of shape (..., 4).
    """
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
        matrix.reshape(batch_dim + (9,)), dim=-1
    )

    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )

    # we produce the desired quaternion multiplied by each of r, i, j, k
    quat_by_rijk = torch.stack(
        [
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            # pyre-fixme[58]: `**` is not supported for operand types `Tensor` and
            #  `int`.
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )

    # We floor here at 0.1 but the exact level is not important; if q_abs is small,
    # the candidate won't be picked.
    flr = torch.tensor(0.1).to(dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))

    # if not for numerical problems, quat_candidates[i] should be same (up to a sign),
    # forall i; we pick the best-conditioned one (with the largest denominator)

    return quat_candidates[
        F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :
    ].reshape(batch_dim + (4,))



def draw_pose(image, rot, trans, scale, intrinsics, color=(255, 0, 0), size=3):
    bbox_3d = np.array([[scale[0] / 2, +scale[1] / 2, scale[2] / 2],
                  [scale[0] / 2, +scale[1] / 2, -scale[2] / 2],
                  [-scale[0] / 2, +scale[1] / 2, scale[2] / 2],
                  [-scale[0] / 2, +scale[1] / 2, -scale[2] / 2],
                  [+scale[0] / 2, -scale[1] / 2, scale[2] / 2],
                  [+scale[0] / 2, -scale[1] / 2, -scale[2] / 2],
                  [-scale[0] / 2, -scale[1] / 2, scale[2] / 2],
                  [-scale[0] / 2, -scale[1] / 2, -scale[2] / 2]])
    bbox_3d = rot @ bbox_3d.T + trans[:, None]
    bbox_3d = intrinsics @ bbox_3d
    bbox_3d = bbox_3d.T
    bbox_2d = bbox_3d[:, :2] / bbox_3d[:, 2:3]
    bbox_2d = bbox_2d.astype(np.int32)
    
    xyz_axis = scale.max() / 3 * np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]])
    xyz_axis = rot @ xyz_axis.T + trans[:, None]
    xyz_axis = intrinsics @ xyz_axis
    xyz_axis = xyz_axis.T
    xyz_axis = xyz_axis[:, :2] / xyz_axis[:, 2:3]
    xyz_axis = xyz_axis.astype(np.int32)

    # draw ground layer in darker color
    color_ground = (int(color[0]), int(color[1]), int(color[2]))
    for i, j in zip([4, 5, 6, 7],[5, 7, 4, 6]):
        image = cv2.line(image, tuple(bbox_2d[i]), tuple(bbox_2d[j]), color_ground, size)


    # draw pillars in blue color
    color_pillar = (int(color[0]), int(color[1]), int(color[2]))
    for i, j in zip(range(4),range(4,8)):
        image = cv2.line(image, tuple(bbox_2d[i]), tuple(bbox_2d[j]), color_pillar, size)

    
    # finally, draw top layer in color
    for i, j in zip([0, 1, 2, 3],[1, 3, 0, 2]):
        image = cv2.line(image, tuple(bbox_2d[i]), tuple(bbox_2d[j]), color, size)

    # draw axes
    image = cv2.line(image, tuple(xyz_axis[0]), tuple(xyz_axis[2]), (0, 255, 0), size)  # y
    image = cv2.line(image, tuple(xyz_axis[0]), tuple(xyz_axis[3]), (255, 0, 0), size)  # x
    image = cv2.line(image, tuple(xyz_axis[0]), tuple(xyz_axis[1]), (0, 0, 255), size)  # z

    return image



class BOP_PoseDataset(Dataset):
    def __init__(self, root, split, stride=1, use_moge_depth=False):
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.use_moge_depth = use_moge_depth
        self.image_ext = 'png'
        self.scene_gt_fns = list(sorted((self.root / f'{self.split}').glob('*/scene_gt.json')))
        image_idxs = []
        for i, scene_gt_fn in enumerate(self.scene_gt_fns):
            scene_gt = json.load(open(scene_gt_fn, 'r'))
            for k in scene_gt.keys():
                if (Path(scene_gt_fn).parent / 'rgb' / f'{int(k):06d}.png').exists():
                    image_idxs.append((i, int(k)))
        self.image_idxs = list(sorted(set(image_idxs)))[::stride]
        
        self.model_info = json.load(open(self.root / 'models' / 'models_info.json', 'r'))
        
        convert_info = json.load(open(self.root / f'{self.root.stem}_convert.json', 'r'))
        self.name2canon = convert_info['name2canon']
        self.orient_align = convert_info['trans2canon']
        self.sym_info = convert_info['sym_info']
        self.obj_size = convert_info['obj_size']

    def __len__(self):
        return len(self.image_idxs)

    def get_dataset_name(self):
        return self.root.stem.upper()

    def __getitem__(self, idx):
        try:
            scene_idx, image_idx = self.image_idxs[idx]
            scene_dir = self.scene_gt_fns[scene_idx].parent
            scene_id = int(scene_dir.name)

            # camera
            cam = json.load(open(scene_dir / 'scene_camera.json', 'r'))[f"{image_idx}"]
            cam_K = np.array(cam['cam_K']).reshape(3, 3)
            depth_scale = cam['depth_scale']

            # rgb
            rgb_path = scene_dir / 'rgb' / f'{image_idx:06d}.{self.image_ext}'
            rgb = cv2.imread(str(rgb_path))
            if rgb is None:
                raise FileNotFoundError(f"RGB not found: {rgb_path}")
            rgb = rgb[..., [2, 1, 0]]
            H, W = rgb.shape[:2]

            # depth modal fg
            # depth_path = scene_dir / 'depth' / f'{image_idx:06d}.png'
            if self.use_moge_depth:
                depth_path = scene_dir / 'rgb' / f'{image_idx:06d}_depth_moge.png'
            else:
                depth_path = scene_dir / 'depth' / f'{image_idx:06d}.png'
            depth = cv2.imread(str(depth_path), cv2.IMREAD_ANYDEPTH).astype(np.float32) / 1000.0
            
            if not self.use_moge_depth:
                depth *= depth_scale

            # gt objects
            gt_list = json.load(open(scene_dir / 'scene_gt.json', 'r'))[f"{image_idx}"]
            num_inst = len(gt_list)
            masks = []
            RT_o2c_list = []
            obj_size_list = []
            sym_info_list = []  # list of symmetry information
            cat_name_list = []  # list of category names
            mesh_list = []
            # orient align list for each object using category if available, else identity
            for inst_idx in range(num_inst):
                # mask visib
                modal_path_inst = scene_dir / 'mask_visib' / f'{image_idx:06d}_{inst_idx:06d}.png'
                mask_modal_inst = cv2.imread(str(modal_path_inst), cv2.IMREAD_GRAYSCALE)
                if mask_modal_inst is None:
                    mask_modal_inst = np.zeros((H, W), dtype=np.uint8)
                masks.append((mask_modal_inst > 0).astype(np.float32))

                # pose
                gt = gt_list[inst_idx]
                pose = np.eye(4, dtype=np.float32)
                pose[:3, :3] = np.array(gt['cam_R_m2c']).reshape(3, 3)
                pose[:3, 3] = np.array(gt['cam_t_m2c']).astype(np.float32) / 1000.0

                # category-based orientation align if we can infer category from models_info identifier
                obj_id = int(gt['obj_id'])
                obj_name = str(obj_id)
                obj_size = np.array(self.obj_size[obj_name], dtype=np.float32)
                
                mesh = trimesh.load(self.root / 'models' / f'obj_{obj_id:06d}.ply')
                mesh.apply_scale(1e-3)
                
                cat_name_list.append(self.name2canon[obj_name])
                sym_info_list.append(self.sym_info[obj_name])
                OA = np.array(self.orient_align[obj_name], dtype=np.float32)
                if OA.shape == (3, 3):
                    OA4 = np.eye(4, dtype=np.float32)
                    OA4[:3, :3] = OA
                else:
                    OA4 = OA
                    
                mesh.apply_transform(OA4)
                
                mesh_list.append(mesh)
                
                # import pdb; pdb.set_trace()
                pose = pose @ np.linalg.inv(OA4)

                RT_o2c_list.append(pose)
                obj_size_list.append(obj_size)

            masks = np.stack(masks, axis=-1).astype(np.float32)
            RT_o2c_list = np.stack(RT_o2c_list, axis=0).astype(np.float32)
            obj_size_list = np.stack(obj_size_list, axis=0).astype(np.float32)

            fx, fy, cx, cy = float(cam_K[0, 0]), float(cam_K[1, 1]), float(cam_K[0, 2]), float(cam_K[1, 2])
            
            

            result = {
                'rgb': rgb,
                'masks': masks,
                'mesh_list': mesh_list,
                'obj_size_list': obj_size_list,
                'RT_o2c_list': RT_o2c_list,
                'cat_name_list': cat_name_list,
                'sym_info_list': sym_info_list,
                'depth': depth,
                'fx': fx,
                'fy': fy,
                'cx': cx,
                'cy': cy,
                'meta': {
                    'rgb_path': str(rgb_path)
                },
            }
            return result
        except bdb.BdbQuit:
            raise
        except Exception as e:
            print(f"Warning: Error loading sample {idx}: {e}")
            return self.__getitem__((idx + 1) % len(self))


# ----------------------------
# Per-sample evaluation (CPPF3-GM pipeline)
# ----------------------------
@torch.no_grad()
def evaluate_single_sample(
    dataset: BOP_PoseDataset,
    idx: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:

    data = dataset[idx]
    rgb = data['rgb']
    depth = data['depth']
    intrinsics = np.eye(3, dtype=np.float32)
    intrinsics[0, 0] = data['fx']
    intrinsics[1, 1] = data['fy']
    intrinsics[0, 2] = data['cx']
    intrinsics[1, 2] = data['cy']
    instance_masks = data['masks']
    mesh_list = data['mesh_list']
    im_H, im_W = rgb.shape[:2]
    
    pred_RTs = []
    pred_scales = []
    for i in range(instance_masks.shape[-1]):
        mask = instance_masks[..., i]
        reader = FoundationPoseReader(
            imgs=rgb[None, ...], depths=depth[None, ...], Ks=intrinsics[None, ...],
            mask_array=mask[None, ...].astype(np.uint8),
            shorter_side=None,
            zfar=float("inf")
        )
        mesh = mesh_list[i]
        est = FoundationPose(
            model_pts=mesh.vertices,
            model_normals=mesh.vertex_normals if mesh.vertex_normals is not None else None,
            mesh=mesh,
            scorer=scorer,
            refiner=refiner,
            debug_dir='./debug',
            debug=1,
            glctx=glctx
        )
        for j in range(len(reader)):
            K_j   = reader.Ks[j].astype(np.float64, copy=False)
            color = reader.get_color(j)
            depth = reader.get_depth(j)
            ob_mask_j = reader.get_mask(j).astype(bool)
            pose = est.register(K=K_j, rgb=color, depth=depth, ob_mask=ob_mask_j,
                                            iteration=5)
            pred_RTs.append(pose)
            pred_scales.append(data['obj_size_list'][i])
    pred_RTs = np.stack(pred_RTs)
    pred_scales = np.stack(pred_scales)
    if args.visdom:
        rgb_pred = rgb.copy()
        rgb_gt = rgb.copy()
        for i in range(len(pred_RTs)):
            rgb_pred = draw_pose(rgb_pred, pred_RTs[i][:3, :3], pred_RTs[i][:3, 3], pred_scales[i], intrinsics, color=(255, 0, 0), size=3)
            rgb_gt = draw_pose(rgb_gt, data['RT_o2c_list'][i][:3, :3], data['RT_o2c_list'][i][:3, 3], data['obj_size_list'][i], intrinsics, color=(0, 255, 0), size=3)
        viz.image(np.moveaxis(rgb_gt, [0, 1, 2], [1, 2, 0]), win='rgb_gt', opts=dict(title='rgb_gt'))
        viz.image(np.moveaxis(rgb_pred, [0, 1, 2], [1, 2, 0]), win='rgb_pred', opts=dict(title='rgb_pred'))
        
        import pdb; pdb.set_trace()
    return {
        'gt_RTs': data['RT_o2c_list'],
        'sym_info_list': data['sym_info_list'],
        'pred_RTs': pred_RTs,
        'pred_scales': pred_scales,
        'obj_size_list': data['obj_size_list'],
        'intrinsics': intrinsics,
        'rgb': rgb,
    }


def should_process_index(index: int, process_id: int, total_processes: int) -> bool:
    if total_processes <= 1:
        return True
    return (index % total_processes) == process_id


def main(args):

    dataset = BOP_PoseDataset(root=f'/orion/u/yangyou/PoseInfra/data/bop/{args.dataset_name}', split=args.split, stride=args.stride, use_moge_depth=args.use_moge_depth)

    total_len = len(dataset)
    eval_len = total_len if getattr(args, 'max_samples', 0) <= 0 else min(total_len, args.max_samples)
    print(f"[rank {args.process_id}] Evaluating on {eval_len} samples (of {total_len})... shard: i % {args.total_processes} == {args.process_id}")

    # Accumulators for metrics
    angle_diffs_deg_all = []
    trans_diffs_cm_all = []

    # Optional results saving dir (per-rank)
    results_dir = None
    if getattr(args, 'save_results', False):
        results_dir = Path(getattr(args, 'save_dir', './eval_results')) / f"results_rank{args.process_id}"
        results_dir.mkdir(parents=True, exist_ok=True)

    for i in tqdm(range(eval_len), disable=not args.show_progress, miniters=100):
        if not should_process_index(i, args.process_id, args.total_processes):
            continue
        # try:

        result = evaluate_single_sample(
            dataset,
            i
        )
        
        if result is None:
            continue

        # Save per-sample results if requested
        num_pred = len(result['pred_RTs'])
        num_gt = len(result['gt_RTs'])
        num = min(num_pred, num_gt)
        if results_dir is not None and num > 0:
            np.savez_compressed(
                results_dir / f"{i:06d}.npz",
                gt_RTs=result['gt_RTs'][:num],
                pred_RTs=result['pred_RTs'][:num],
                intrinsics=result['intrinsics'],
                obj_size_list=result['obj_size_list'][:num],
                rgb=result['rgb'],
            )

        for i, (gt_RT, sym_info, pred_RT, pred_scale) in enumerate(zip(result['gt_RTs'], result['sym_info_list'], result['pred_RTs'], result['pred_scales'])):
            sym_label = parse_sym_info_to_symlabel(sym_info)
            angle_diff_deg = rot_diff_sym(pred_RT[:3, :3], gt_RT[:3, :3], sym_label) * 180 / np.pi
            trans_diff_cm = np.linalg.norm(pred_RT[:3, 3] - gt_RT[:3, 3]) * 100.0  # meters -> cm
            # import pdb; pdb.set_trace()
            angle_diffs_deg_all.append(float(angle_diff_deg))
            trans_diffs_cm_all.append(float(trans_diff_cm))

    # Compute metrics (per-rank)
    if len(angle_diffs_deg_all) > 0:
        angles_np = np.array(angle_diffs_deg_all, dtype=np.float32)
        trans_np = np.array(trans_diffs_cm_all, dtype=np.float32)

        # Rotation accuracies @ 15/10/5 degrees
        accR15 = float(np.mean(angles_np <= 15.0)) * 100.0
        accR10 = float(np.mean(angles_np <= 10.0)) * 100.0
        accR5  = float(np.mean(angles_np <= 5.0)) * 100.0

        # Translation accuracies @ 15/10/5 cm
        accT15 = float(np.mean(trans_np <= 15.0)) * 100.0
        accT10 = float(np.mean(trans_np <= 10.0)) * 100.0
        accT5  = float(np.mean(trans_np <= 5.0)) * 100.0
        # Also report @ 2 cm
        accT2  = float(np.mean(trans_np <= 2.0)) * 100.0

        # Medians
        med_angle_deg = float(np.median(angles_np))
        med_trans_cm = float(np.median(trans_np))
    else:
        accR15 = accR10 = accR5 = 0.0
        accT15 = accT10 = accT5 = 0.0
        accT2 = 0.0
        med_angle_deg = float('nan')
        med_trans_cm = float('nan')

    # Prepare save dir and dump metrics (per-rank file to allow multi-process)
    save_dir = Path(getattr(args, 'save_dir', './eval_results'))
    save_dir.mkdir(parents=True, exist_ok=True)
    out_metrics = {
        "num_instances": len(angle_diffs_deg_all),
        "acc_rot_15deg_percent": accR15,
        "acc_rot_10deg_percent": accR10,
        "acc_rot_5deg_percent": accR5,
        "acc_trans_15cm_percent": accT15,
        "acc_trans_10cm_percent": accT10,
        "acc_trans_5cm_percent": accT5,
        "acc_trans_2cm_percent": accT2,
        "median_angle_deg": med_angle_deg,
        "median_trans_cm": med_trans_cm,
        "dataset": dataset.get_dataset_name(),
        "process_id": args.process_id,
        "total_processes": args.total_processes,
    }
    with open(save_dir / f"metrics_rank{args.process_id}.json", "w") as f:
        json.dump(out_metrics, f, indent=2)

    print(f"[rank {args.process_id}] "
          f"R-acc@15/10/5deg: {accR15:.2f}% / {accR10:.2f}% / {accR5:.2f}% | "
          f"T-acc@15/10/5/2cm: {accT15:.2f}% / {accT10:.2f}% / {accT5:.2f}% / {accT2:.2f}% | "
          f"med angle: {med_angle_deg:.2f} deg | med trans: {med_trans_cm:.2f} cm")
    print(f"[rank {args.process_id}] Evaluation completed. Results saved to {str(save_dir)}")


import logging
logger = logging.getLogger(__name__)
# python eval_cppf3_gm_bop.py --dataset-name ycbv --split test_keyframe --stride 50 --clustering --num-tuples 1000 --nocs-repeat-num 10 --ransac-max-iterations 100
# [rank 0] R-acc@15/10/5deg: 68.46% / 60.57% / 42.29% | T-acc@15/10/5cm: 99.64% / 99.64% / 98.57% | med angle: 6.66 deg | med trans: 0.91 cm
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='BOP dataset evaluation (GM Parallel, RANK-sharded)')
    parser.add_argument(
        "--dataset-name", type=str, default="ycbv", help="dataset name"
    )
    parser.add_argument(
        "--split", type=str, default="test_keyframe", help="split name"
    )
    parser.add_argument(
        "--black-background", action="store_true", help="use black background when cropping"
    )
    parser.add_argument(
        "--total-processes", type=int, default=1, help="Total number of processes (world size)"
    )
    parser.add_argument(
        "--process-id", type=int, default=0, help="This process rank id (0-based)"
    )
    parser.add_argument(
        "--no-progress", dest="show_progress", action="store_false", help="Disable tqdm progress bar"
    )
    parser.add_argument(
        "--max-samples", type=int, default=0, help="If > 0, only evaluate on the first N samples"
    )
    parser.add_argument(
        "--stride", type=int, default=1, help="Stride for sampling the dataset"
    )
    parser.add_argument(
        "--visdom", action="store_true", help="Use visdom to visualize results"
    )
    parser.add_argument(
        "--use-moge-depth", action="store_true", help="Use MoGe depth"
    )
    parser.add_argument(
        "--save-results", action="store_true", help="Save per-sample results (gt/pred/intrinsics/size/rgb)"
    )
    parser.add_argument(
        "--save-dir", type=str, default="results_bop", help="Directory to save results"
    )
    args = parser.parse_args()

    main(args)


