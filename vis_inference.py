import os
import time

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.dataset_gta import DatasetGTA
from models.motion_pred import get_model
from utils.pcd_utils import np2pcd_xyzrgb, draw_frame
from utils.vis_utils import vis_skeleton_pcd, pad_with
from utils.vis_utils import o3d_save_visualization


def test(args):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    cfg_name = 'cfg/%s.yml' % args.cfg
    cfg = yaml.safe_load(open(cfg_name, 'r'))
    cfg['mode'] = 'test' if not args.test_pose else 'train'
    cfg['dataset_specs']['use_env_pcd'] = args.vis_skeleton or cfg['dataset_specs']['use_env_pcd']
    cfg['dataset_specs']['use_env_pcd_vis'] = True
    cfg['dataset_specs']['max_dist_from_human_vis'] = 5
    cfg['dataset_specs']['num_scene_points_vis'] = 500000
    cfg['model_specs']['traj_interp'] = False

    vis_stride = 3

    """model"""
    model = get_model(cfg)
    epoch = args.epoch
    weights_dir = os.getcwd() + f'/results/{args.cfg}_{args.exp}/models/'
    os.makedirs(weights_dir, exist_ok=True)
    pathnet_path = weights_dir + 'pathnet_{:03d}.pt'.format(epoch)
    posenet_path = weights_dir + 'posenet_{:03d}.pt'.format(epoch)
    model.load_model(pathnet_path, posenet_path)
    model.float().to(device).eval()
    print('loading model from checkpoint: %s' % pathnet_path)
    print('loading model from checkpoint: %s' % posenet_path)

    root_idx = cfg['dataset_specs']['root_idx']

    bs = args.batch_size
    dataset = DatasetGTA('test', cfg)
    dataloader = DataLoader(dataset, batch_size=bs, shuffle=True, num_workers=0)

    n_hist = cfg['dataset_specs']['n_hist']
    n_pred = cfg['dataset_specs']['n_pred']
    n_joints = cfg['dataset_specs']['n_joints']

    vis_dir = os.path.join(os.path.dirname(__file__), f'results/{args.cfg}_{args.exp}/vis/')
    os.makedirs(vis_dir, exist_ok=True)

    vis_traj_map = args.vis_traj_map
    vis_traj_map = vis_traj_map and cfg['loss']['use_traj_map']
    vis_skeleton = args.vis_skeleton

    with torch.no_grad():
        for poses_inp, poses_label in tqdm(dataloader):
            bs = poses_inp['pose']['pose'].shape[0]
            poses_pred = model(poses_inp)

            """mpjpe error"""
            pose_hist = poses_inp['pose']['pose'].to(device)
            pose_pred = poses_pred['pose']['pose'].to(device)
            pose_label = poses_label['pose']['pose'].to(device)
            pose_idx = np.setdiff1d(np.arange(n_joints), root_idx)

            # Visualize the predicted poses with the environment point cloud.
            for i in range(bs):
                if vis_traj_map:
                    map_env = poses_inp['env']['map'][i, 0, :, :, 0]
                    map_inp_i = poses_inp['pose']['traj_map'][i, :, :, :, 0]
                    map_pred_i = poses_pred['pose']['traj_map'][i, :, :, :, 0]
                    map_gt_i = poses_label['pose']['traj_map'][i, :, :, :, 0]
                    img_name = poses_inp['env']['item_key'][i]
                    map_inp_i_sum = map_inp_i.sum(dim=0).detach().cpu().numpy()
                    map_pred_i_sum = map_pred_i.sum(dim=0).detach().cpu().numpy()
                    map_gt_i_sum = map_gt_i.sum(dim=0).detach().cpu().numpy()

                    map_env_vis = np.pad(map_env, 2, pad_with, padder=1)
                    map_inp_i_sum_vis = np.pad(map_inp_i_sum, 2, pad_with, padder=1)
                    map_pred_i_sum_vis = np.pad(map_pred_i_sum, 2, pad_with, padder=1)
                    map_gt_i_sum_vis = np.pad(map_gt_i_sum, 2, pad_with, padder=1)

                    map_vis = np.hstack((map_env_vis, map_inp_i_sum_vis, map_pred_i_sum_vis, map_gt_i_sum_vis))
                    plt.imsave(vis_dir + f'traj_map_{img_name}.png', map_vis)
                    print(f'Saved {vis_dir + f"traj_map_{img_name}.png"}')

                if vis_skeleton:
                    points_local, colors_local = poses_inp['env']['pcd_vis.points'][i], poses_inp['env']['pcd_vis.colors'][i]
                    points_local, colors_local = points_local.detach().cpu().numpy(), colors_local.detach().cpu().numpy()

                    pose_hist_np = pose_hist[i].detach().cpu().numpy()
                    pose_pred_np = pose_pred[i].detach().cpu().numpy()
                    pose_label_np = pose_label[i].detach().cpu().numpy()

                    dataset_name = cfg['dataset']
                    n_hist_vis, n_pred_vis = n_hist // vis_stride, n_pred // vis_stride
                    pose_hist_np_vis = pose_hist_np[::vis_stride]
                    pose_pred_np_vis = pose_pred_np[::vis_stride]
                    pose_label_np_vis = pose_label_np[::vis_stride]
                    line_set_hist = vis_skeleton_pcd(n_hist_vis, n_joints, pose_hist_np_vis, color='g', dataset=dataset_name)
                    line_set_pred = vis_skeleton_pcd(n_pred_vis, n_joints, pose_pred_np_vis, color='r', dataset=dataset_name)
                    line_set_label = vis_skeleton_pcd(n_pred_vis, n_joints, pose_label_np_vis, color='b', dataset=dataset_name)
                    line_sets = line_set_hist + line_set_pred + line_set_label

                    pcd = np2pcd_xyzrgb(np.hstack((points_local, colors_local)))
                    box_crop = o3d.geometry.AxisAlignedBoundingBox(min_bound=(-5, -1, -1), max_bound=(5, 10, 2))
                    pcd_crop = pcd.crop(box_crop)
                    pcd_crop = pcd_crop.voxel_down_sample(voxel_size=0.005)
                    # mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd_crop, alpha=0.3)

                    img_name = poses_inp['env']['item_key'][i]
                    save_path = vis_dir + 'skeleton_{}_{}.png'
                    vis_list = [pcd_crop, draw_frame()] + line_sets
                    vis_list_raw = line_sets
                    # vis_list = [mesh, draw_frame()] + line_sets
                    o3d_save_visualization(vis_list, save_path.format(img_name, 'side'),
                                           rotate=(0, -523.6), zoom=0.4)
                    o3d_save_visualization(vis_list_raw, save_path.format(img_name, 'side_raw'),
                                           rotate=(0, -523.6), zoom=1.0)
                    o3d_save_visualization(vis_list, save_path.format(img_name, 'top'),
                                           zoom=0.4)
                    o3d_save_visualization(vis_list_raw, save_path.format(img_name, 'top_raw'),
                                           zoom=1.0)

                    # o3d.visualization.draw_geometries([pcd_crop, draw_frame()] + line_sets,
                    #                                   zoom=0.55999999999999983,
                    #                                   front=[-0.394, -0.918, -0.0395],
                    #                                   lookat=[-2.281e-05, 0.750, 0.506],
                    #                                   up=[-0.0203, -0.0343, 0.999],
                    #                                   )


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default='real_baseline_DCT')
    parser.add_argument('--test_pose', action='store_true', default=False)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epoch', type=int, default=1200)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--vis_traj_map', action='store_true', default=False)
    parser.add_argument('--vis_skeleton', action='store_true', default=True)
    parser.add_argument('--exp', default='1012', type=str, help='experiment name')
    args = parser.parse_args()

    """setup"""
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dtype = torch.float32
    torch.set_default_dtype(dtype)

    test(args)
