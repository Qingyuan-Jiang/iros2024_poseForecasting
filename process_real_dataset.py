"""
GTA-IM Dataset
"""

import argparse
import os

import cv2
import numpy as np
import open3d as o3d
import torch
import yaml
from tqdm import tqdm

from utils.gta_utils import compute_heading_direction, traj2map
from utils.vis_utils import vis_skeleton_pcd
from utils.pcd_utils import draw_frame
import matplotlib.pyplot as plt
from utils.pcd_utils import np2pcd_xyzrgb


def preprocess_dataset(rec_idx, f_id, data_dir='data_v2_downsample0.02'):
    room = rec_idx.split('/')[-1].split('_')[0]

    pcd_path = rec_idx + '/pcd.pcd'
    pcd = o3d.io.read_point_cloud(pcd_path)

    cfg_name = 'cfg/%s.yml' % 'real_Path_MLP'
    cfg = yaml.safe_load(open(cfg_name, 'r'))
    scale = 1.0
    n_hist = cfg['dataset_specs']['n_hist']
    n_pred = cfg['dataset_specs']['n_pred']
    n_total = n_hist + n_pred
    step = cfg['dataset_specs']['step']
    max_dist_from_human = cfg['dataset_specs']['max_dist_from_human'] * scale
    root_idx = cfg['dataset_specs']['root_idx']
    left_hip_idx = cfg['dataset_specs']['left_hip_idx']
    right_hip_idx = cfg['dataset_specs']['right_hip_idx']
    map_size = cfg['dataset_specs']['map_size']

    os.makedirs(f"./data/{data_dir}", exist_ok=True)

    nf = len(os.listdir(rec_idx)) // 2 - 1
    joints = []
    for file in os.listdir(rec_idx):
        if file.endswith(".npy") and file.startswith("pose"):
            idx = file.split('.')[0].split('_')[-1]
            pose_i = np.load(rec_idx + '/' + file)
            joints.append(pose_i)
    joints = np.stack(joints, axis=0)

    # Since the output of yolov8 human pose does not have root hip, we add it here.
    joints_left_hip = joints[:, :, left_hip_idx:left_hip_idx + 1, :]
    joints_right_hip = joints[:, :, right_hip_idx:right_hip_idx + 1, :]
    joints_root = (joints_left_hip + joints_right_hip) / 2
    joints = np.concatenate((joints, joints_root), axis=2)
    # Now the root joint is the last one, joints shape: n * 18 * 3

    # # Visualize the human pose. Comment this line if you don't want to visualize.
    # n_vis = 100
    # line = vis_skeleton_pcd(n_vis, n_joints=18, pose=joints[:n_vis], color='b', dataset='Real')
    # o3d.visualization.draw_geometries([line, draw_frame()])

    # Address human poses and representation.
    seq_len = joints.shape[0]
    idxs_frame = np.arange(0, seq_len - n_total + 1, step)
    joints_a = []  # joints in actor frame
    pose_a_mat_list = []  # pose transformation matrix
    traj_map_hist_list, traj_map_label_list = [], []  # 2D trajectory maps.

    for fidx in idxs_frame:
        pose = torch.tensor(joints[fidx]).float()
        pos_curr = pose[n_hist - 1, root_idx:root_idx + 1]
        pos_last = pose[n_hist - 2, root_idx:root_idx + 1]
        pose_a_mat = compute_heading_direction(pos_curr, pos_last)
        pose_a_mat_list.append(pose_a_mat)

        R, t = pose_a_mat.inverse()[:3, :3], pose_a_mat.inverse()[:3, 3].unsqueeze(dim=0)

        # Transform the human pose to the actor's coordinate system.
        n_frames, n_joints, _ = pose.shape
        pose_a_flatten = pose.reshape(-1, 3)
        pose_a = (R @ pose_a_flatten.T + t.T).T.reshape(n_frames, n_joints, 3)
        joints_a.append(pose_a)  # Save into joints in actor frame

        #
        device = torch.device('cpu')
        pose_hist = pose_a[:n_hist]
        pose_label = pose_a[n_hist:]
        resol = 2 * max_dist_from_human / map_size
        traj_hist = pose_hist[:, root_idx, :2]
        traj_label = pose_label[:, root_idx, :2]
        traj_map_hist = traj2map(traj_hist.unsqueeze(0), max_dist_from_human, resol,
                                 (1, n_hist, map_size, map_size, 1), device)[0]
        traj_map_label = traj2map(traj_label.unsqueeze(0), max_dist_from_human, resol,
                                  (1, n_pred, map_size, map_size, 1), device, binary=True)[0]
        traj_map_hist_list.append(traj_map_hist)
        traj_map_label_list.append(traj_map_label)
    joints_a = torch.stack(joints_a, dim=0).numpy()
    pose_a_mat_save = torch.stack(pose_a_mat_list, dim=0).numpy()
    traj_map_hist_save = torch.stack(traj_map_hist_list, dim=0).numpy()
    traj_map_label_save = torch.stack(traj_map_label_list, dim=0).numpy()

    # ---------------------------------------------------
    # Address point cloud.
    downpcd = pcd.voxel_down_sample(voxel_size=0.02)
    points = np.array(downpcd.points, dtype=np.float32)
    colors = (np.array(downpcd.colors) * 255).astype(np.uint8)

    occ_map_path = rec_idx + '/occ_map.npz'
    occ_map_full = dict(np.load(occ_map_path))
    origin = np.asarray(occ_map_full['origin'])
    resolution = float(occ_map_full['resolution'])
    map_shape = np.asarray(occ_map_full['map_shape'])
    occ_map_global = occ_map_full['occ_map']

    # ---------------------------------------------------
    print("Start addressing occupancy map.")
    occ_map_list = []
    for fidx in tqdm(idxs_frame):
        pose_a_mat = pose_a_mat_save[fidx]
        d = max_dist_from_human
        crop_size = int(d / float(resolution))
        T_m2a = np.linalg.inv(pose_a_mat)
        # pos_a = pose_a_mat[:3, 3]
        # Coordinate project to image matrix.
        K = np.eye(3)
        K[:2, :2] = 1 / resolution * np.eye(2)
        K[:2, 2] = (-1) / resolution * origin[:2]
        K_a = K.copy()
        K_a[:2, 2] = np.asarray(map_shape) / 2
        # T = np.eye(3)
        # T[:2, :2] = T_m2a[:2, :2]
        # T[:2, 2] = T_m2a[:2]
        T = T_m2a[[0, 1, 3], :][:, [0, 1, 3]]
        H = K_a @ T @ np.linalg.inv(K)
        occ_map_rot = cv2.warpPerspective(occ_map_global, H, map_shape, flags=cv2.INTER_NEAREST)
        occ_map_local = occ_map_rot[map_shape[1] // 2 - crop_size:map_shape[1] // 2 + crop_size,
                        map_shape[0] // 2 - crop_size:map_shape[0] // 2 + crop_size]
        occ_map = cv2.resize(occ_map_local, (map_size, map_size), interpolation=cv2.INTER_NEAREST)
        occ_map_list.append(torch.from_numpy(occ_map).unsqueeze(0).unsqueeze(-1) / 100.0)

    occ_map_save = torch.stack(occ_map_list, dim=0).float().numpy()
    np.savez_compressed(f"./data/{data_dir}/{rec_idx.split('/')[-1]}.npz",
                        joints=joints,
                        scene_points=points,
                        scene_colors=colors,
                        room=room,
                        joints_a=joints_a,
                        pose_a_mat_list=pose_a_mat_save,
                        traj_map_hist=traj_map_hist_save,
                        traj_map_label=traj_map_label_save,
                        occ_map_list=occ_map_save,
                        )

    # Visualize the data.
    pcd = np2pcd_xyzrgb(np.hstack((points, colors.astype(np.float32) / 255.0)))
    o3d.visualization.draw_geometries([pcd, draw_frame()])

    #
    # print(f">>> {rec_idx.split('/')[-1]} done, time {time.time() - st:.1f}")
    # f = open("./data/files.txt", "a")
    # f.writelines([rec_idx.split('/')[-1] + '\n'])
    # f.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=None)
    parser.add_argument('-pa', '--path', default='./data/Real-IM-Dataset/')
    parser.add_argument('-f', '--frame', default=180, type=int, help='frame to visualize')
    parser.add_argument('-fw', '--fusion-window', default=20, type=int, help='timesteps of RGB frames for fusing', )
    parser.add_argument('-data_dir', type=str, default='Real-IM-Dataset-processed')

    list1 = []

    args = parser.parse_args()
    for file in (os.listdir(args.path)):
        if file.endswith(".zip"):
            continue
        print("Start working on ", file)
        preprocess_dataset(args.path + '/' + file, args.frame, args.data_dir)
