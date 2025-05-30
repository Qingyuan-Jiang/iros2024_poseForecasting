"""
GTA-IM Dataset
"""

import argparse
import os
import pickle
import sys
import time
from copy import deepcopy

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
import yaml
from tqdm import tqdm

from utils.gta_utils import LIMBS, read_depthmap, compute_heading_direction, traj2map
from utils.gta_utils import pcd2occmap
from utils.pcd_utils import np2pcd_xyzrgb
from utils.pcd_utils import draw_frame

sys.path.append('./')


def create_skeleton_viz_data(nskeletons, njoints):
    lines = []
    colors = []
    for i in range(nskeletons):
        cur_lines = np.asarray(LIMBS)
        cur_lines += i * njoints
        lines.append(cur_lines)

        single_color = np.zeros([njoints, 3])
        single_color[:] = [0.0, float(i) / nskeletons, 1.0]
        colors.append(single_color[1:])

    lines = np.concatenate(lines, axis=0)
    colors = np.asarray(colors).reshape(-1, 3)
    return lines, colors


def vis_skeleton_pcd(rec_idx, f_id, cfg, fusion_window=20, data_dir='data_v2_downsample0.02'):
    info = pickle.load(open(rec_idx + '/info_frames.pickle', 'rb'))
    info_npz = np.load(rec_idx + '/info_frames.npz')
    info_real = pickle.load(open(rec_idx + '/realtimeinfo.gz', 'rb'))
    room = info_real['setting']['room']

    cfg_name = 'cfg/%s.yml' % cfg
    cfg = yaml.safe_load(open(cfg_name, 'r'))
    scale = 1.0
    n_hist = cfg['dataset_specs']['n_hist']
    n_pred = cfg['dataset_specs']['n_pred']
    n_total = n_hist + n_pred
    step = cfg['dataset_specs']['step']
    num_scene_points = cfg['dataset_specs']['num_scene_points']
    max_dist_from_human = cfg['dataset_specs']['max_dist_from_human'] * scale
    root_idx = cfg['dataset_specs']['root_idx']
    map_size = cfg['dataset_specs']['map_size']
    voxel_size = max_dist_from_human / map_size
    z_min, z_max = cfg['dataset_specs']['z_min'], cfg['dataset_specs']['z_max']
    z_floor = cfg['dataset_specs']['z_floor']

    os.makedirs(f"./data/{data_dir}", exist_ok=True)

    joints = info_npz['joints_3d_world']
    fn = joints.shape[0]

    # Address human poses and representation.
    seq_len = joints.shape[0]
    idxs_frame = np.arange(0, seq_len - n_total + 1, step)
    joints_a = []  # joints in actor frame
    pose_a_mat_list = []  # pose transformation matrix
    traj_map_hist_list, traj_map_label_list = [], []  # 2D trajecotry maps.

    for fidx in idxs_frame:
        pose = torch.tensor(joints[fidx:fidx + n_total]).float()
        pos_curr = pose[n_hist, root_idx:root_idx + 1]
        pos_last = pose[n_hist - 1, root_idx:root_idx + 1]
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
    pose_a_mat_list = torch.stack(pose_a_mat_list, dim=0).numpy()
    traj_map_hist_list = torch.stack(traj_map_hist_list, dim=0).numpy()
    traj_map_label_list = torch.stack(traj_map_label_list, dim=0).numpy()

    # ---------------------------------------------------
    # Address surrounding point cloud.
    print("Start addressing surrounding point cloud.")
    st = time.time()
    # use nearby RGB-D frames to create the environment point cloud
    sp = 0
    # for sp in splits_idx:
    # pcd = o3d.geometry.PointCloud()
    if os.path.exists(f"./data/{data_dir}/{rec_idx.split('/')[-1]}_r{room:03d}_sf{sp:d}.npz"):
        return

    global_pcd = o3d.geometry.PointCloud()
    for i in tqdm(list(range(0, fn, 10))):
        fname = rec_idx + '/' + '{:05d}'.format(i) + '.png'
        if os.path.exists(fname):
            infot = info[i]
            cam_near_clip = infot['cam_near_clip']
            if 'cam_far_clip' in infot.keys():
                cam_far_clip = infot['cam_far_clip']
            else:
                cam_far_clip = 800.
            depth = read_depthmap(fname, cam_near_clip, cam_far_clip)
            # delete points that are more than 20 meters away
            depth[depth > 10.0] = 0

            # obtain the human mask
            p = info_npz['joints_2d'][i, 0]
            fname = rec_idx + '/' + '{:05d}'.format(i) + '_id.png'
            id_map = cv2.imread(fname, cv2.IMREAD_ANYDEPTH)
            human_id = id_map[
                np.clip(int(p[1]), 0, 1079), np.clip(int(p[0]), 0, 1919)
            ]

            mask = id_map == human_id
            kernel = np.ones((3, 3), np.uint8)
            mask_dilation = cv2.dilate(
                mask.astype(np.uint8), kernel, iterations=1
            )
            depth = depth * (1 - mask_dilation[..., None])
            depth = o3d.geometry.Image(depth.astype(np.float32))
            # cv2.imshow('tt', mask.astype(np.uint8)*255)
            # cv2.waitKey(0)

            fname = rec_idx + '/' + '{:05d}'.format(i) + '.jpg'
            color_raw = o3d.io.read_image(fname)

            focal_length = info_npz['intrinsics'][f_id, 0, 0]
            rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_raw,
                depth,
                depth_scale=1.0,
                depth_trunc=10.0,
                convert_rgb_to_intensity=False,
            )
            pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
                rgbd_image,
                o3d.camera.PinholeCameraIntrinsic(
                    o3d.camera.PinholeCameraIntrinsic(
                        1920, 1080, focal_length, focal_length, 960.0, 540.0
                    )
                ),
            )
            # o3d.visualization.draw_geometries([pcd, draw_frame()])
            depth_pts = np.asarray(pcd.points)

            depth_pts_aug = np.hstack(
                [depth_pts, np.ones([depth_pts.shape[0], 1])]
            )
            cam_extr_ref = np.linalg.inv(info_npz['world2cam_trans'][i])
            depth_pts = depth_pts_aug.dot(cam_extr_ref)[:, :3]
            pcd.points = o3d.utility.Vector3dVector(depth_pts)
            pcd_down = pcd.voxel_down_sample(voxel_size=0.01)
            global_pcd.points.extend(pcd_down.points)
            global_pcd.colors.extend(pcd_down.colors)
            # if (i//10+1) % 20 == 0:
            #     global_pcd = o3d.geometry.voxel_down_sample(global_pcd, voxel_size=0.005)
            # if (i//10+1) % 100 == 0 and (i//10) < (len(list(range(splits[sp],splits[sp+1],10)))-100):
            #     global_pcd = o3d.geometry.voxel_down_sample(global_pcd, voxel_size=0.01)

    downpcd = global_pcd.voxel_down_sample(voxel_size=0.02)
    points = np.array(downpcd.points, dtype=np.float32)
    colors = (np.array(downpcd.colors) * 255).astype(np.uint8)

    # ---------------------------------------------------
    print("Start addressing occupancy map.")
    occ_map_list = []
    points_full_np = points
    colors_full_np = colors.astype(np.float32) / 255.0
    pcd_w_sampled = np2pcd_xyzrgb(np.hstack((points_full_np, colors_full_np)))
    for fidx in tqdm(idxs_frame):
        pose_a_mat = pose_a_mat_list[fidx]
        pcd_a = deepcopy(pcd_w_sampled).transform(np.linalg.inv(pose_a_mat))
        d = max_dist_from_human
        floor_bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=[-d, -d, z_min], max_bound=[d, d, z_floor])
        env_bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=[-d, -d, z_floor], max_bound=[d, d, z_max])
        floor_pcd = deepcopy(pcd_a).crop(floor_bbox).voxel_down_sample(voxel_size=voxel_size)
        env_pcd = deepcopy(pcd_a).crop(env_bbox).voxel_down_sample(voxel_size=voxel_size)
        # o3d.visualization.draw_geometries([floor_pcd, draw_frame()])
        # o3d.visualization.draw_geometries([env_pcd, draw_frame()])
        floor_map2d = pcd2occmap(floor_pcd, [-d, -d, z_min], [d, d, z_floor], voxel_size, map_size)
        env_map2d = pcd2occmap(env_pcd, [-d, -d, z_floor], [d, d, z_max], voxel_size, map_size)
        occ_map2d = np.ones((map_size, map_size)) * -1
        occ_map2d[floor_map2d > 0] = 0
        occ_map2d[env_map2d > 0] = 1
        # # Plot the occupancy map. Comment out for testing.
        # fig, ax = plt.subplots(1, 1)
        # ax.plot(pose_hist[:, root_idx, 0], pose_hist[:, root_idx, 1], 'r')
        # ax.plot(pose_label[:, root_idx, 0], pose_label[:, root_idx, 1], 'b')
        # ax.imshow(occ_map2d.squeeze(), cmap='gray', vmin=-1, vmax=1, alpha=0.5, extent=[-d, d, -d, d])
        # plt.show()
        occ_map_list.append(torch.from_numpy(occ_map2d).unsqueeze(0).unsqueeze(-1))

    occ_map_list = torch.stack(occ_map_list, dim=0).float().numpy()

    np.savez_compressed(f"./data/{data_dir}/{rec_idx.split('/')[-1]}_r{room:03d}_sf{sp:d}.npz",
                        joints=joints,
                        scene_points=points,
                        scene_colors=colors,
                        room=room,
                        joints_a=joints_a,
                        pose_a_mat_list=pose_a_mat_list,
                        traj_map_hist=traj_map_hist_list,
                        traj_map_label=traj_map_label_list,
                        occ_map_list=occ_map_list,
                        )

    print(f">>> {rec_idx.split('/')[-1]} done, time {time.time() - st:.1f}")
    f = open("./data/files.txt", "a")
    f.writelines([rec_idx.split('/')[-1] + '\n'])
    f.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=None)
    parser.add_argument('-c', '--cfg', default='gta_Path_GRU')
    parser.add_argument('-pa', '--path', default='./data/GTA-IM-Dataset/')
    parser.add_argument('-f', '--frame', default=180, type=int, help='frame to visualize')
    parser.add_argument('-fw', '--fusion-window', default=20, type=int, help='timesteps of RGB frames for fusing', )
    parser.add_argument('-data_dir', type=str, default='GTA-IM-Dataset-processed')

    list1 = []

    args = parser.parse_args()
    for file in (os.listdir(args.path)):
        if '2020' not in file:
            continue
        if file.endswith(".zip"):
            continue
        print("Start working on ", file)
        vis_skeleton_pcd(args.path + '/' + file, args.frame, args.cfg, args.fusion_window, args.data_dir)
