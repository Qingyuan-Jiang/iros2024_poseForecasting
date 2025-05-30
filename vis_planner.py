import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch
import torchvision.transforms.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.dataset_gta import DatasetGTA
from models.motion_pred import get_model
from utils.pcd_utils import np2pcd_xyzrgb, draw_frame
from utils.vis_utils import vis_skeleton_pcd, pad_with
from dp import DPPlanner
from greedy import GreedyPlanner


@torch.no_grad()
def test(args):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    cfg_name = 'cfg/%s.yml' % args.cfg
    cfg = yaml.safe_load(open(cfg_name, 'r'))
    cfg['mode'] = 'test' if not args.test_pose else 'train'
    cfg['dataset_specs']['use_env_pcd'] = args.vis_skeleton or cfg['dataset_specs']['use_env_pcd']
    cfg['model_specs']['traj_interp'] = False

    """model"""
    model = get_model(cfg)
    epoch = args.epoch
    weights_dir = os.getcwd() + f'/results/{args.cfg}_{args.exp}/models/'
    os.makedirs(weights_dir, exist_ok=True)
    pathnet_path = weights_dir + 'pathnet_{:03d}.pt'.format(epoch)
    posenet_path = weights_dir + 'posenet_{:03d}.pt'.format(epoch)
    model.load_model(pathnet_path, posenet_path, device)
    # model.load_state_dict(torch.load(cp_path))
    model.float().to(device).eval()
    print('loading model from checkpoint: %s' % pathnet_path)
    print('loading model from checkpoint: %s' % posenet_path)

    root_idx = cfg['dataset_specs']['root_idx']
    # root_joint_idx = 14
    # root_idx = [root_joint_idx * 3, root_joint_idx * 3 + 1, root_joint_idx * 3 + 2]

    bs = args.batch_size
    dataset = DatasetGTA('test', cfg)
    dataloader = DataLoader(dataset, batch_size=bs, shuffle=True, num_workers=6)
    # dataloader = DataLoader(dataset, batch_size=bs, shuffle=True, num_workers=0)

    n_hist = cfg['dataset_specs']['n_hist']
    n_pred = cfg['dataset_specs']['n_pred']
    n_joints = cfg['dataset_specs']['n_joints']

    vis_dir = os.path.join(os.path.dirname(__file__), f'results/{args.cfg}_{args.exp}/vis/')
    os.makedirs(vis_dir, exist_ok=True)

    vis_traj_map = args.vis_traj_map
    vis_traj_map = vis_traj_map and cfg['loss']['use_traj_map']
    vis_skeleton = args.vis_skeleton

    size = 40

    with torch.no_grad():
        for poses_inp, poses_label in tqdm(dataloader):
            bs = poses_inp['pose']['pose'].shape[0]
            poses_pred = model(poses_inp)

            """mpjpe error"""
            pose_hist = poses_inp['pose']['pose'].to(device)
            pose_pred = poses_pred['pose']['pose'].to(device)
            pose_label = poses_label['pose']['pose'].to(device)
            pose_idx = np.setdiff1d(np.arange(n_joints), root_idx)

            traj_hist = pose_hist[:, :, root_idx, :2].cpu().numpy()
            traj_pred = pose_pred[:, :, root_idx, :2].cpu().numpy()
            traj_label = pose_label[:, :, root_idx, :2].cpu().numpy()

            pose_r = np.array([1.0, -0.2, 0.0])
            planner_dp = DPPlanner(n_pred, 4.0, n_sample=1)
            planner_greedy = GreedyPlanner(n_pred, 4.0, n_sample=1)

            # Visualize the predicted poses with the environment point cloud.
            alen = 0.25
            d_max = 4.0
            for i in range(bs):
                map_env = poses_inp['env']['map'][i, 0, :, :, 0].numpy()
                img_name = poses_inp['env']['item_key'][i]

                # Visualize the planned robot path.
                traj_r_pred = planner_dp.plan(pose_r, traj_pred[i][None, ...], map_env)
                traj_r_ub = planner_dp.plan(pose_r, traj_label[i][None, ...], map_env)
                traj_r_greedy = planner_greedy.plan(pose_r, traj_pred[i][None, ...], map_env)

                extent = (-d_max, d_max, -d_max, d_max)

                # ---------------------------------------------------------------
                # # Visualize the map and the trajectory and save as a gif.
                # # We same the n_pred steps separately.
                # for t in range(n_pred):
                #     fig, axs = plt.subplots(1, 1)
                #     axs.imshow(map_env, cmap='gray', alpha=0.5, vmin=-1, vmax=1, extent=extent)
                #     axs.scatter(traj_hist[i, :, 0], traj_hist[i, :, 1], c='g', label='hist')
                #     axs.scatter(traj_label[i, :t, 0], traj_label[i, :t, 1], c='b', label='label')
                #     axs.scatter(traj_pred[i, :t, 0], traj_pred[i, :t, 1], c='r', label='pred')
                #     # axs.plot(traj_hist[i, :, 0], traj_hist[i, :, 1], 'b', label='hist')
                #     # axs.plot(traj_label[i, :, 0], traj_label[i, :, 1], 'g', label='label')
                #     # axs.plot(traj_pred[i, :, 0], traj_pred[i, :, 1], 'r', label='pred')
                #
                #     # for t in range(n_pred):
                #     # Plot the robot pose as a vector, color in red.
                #     axs.arrow(traj_r_pred[t, 0], traj_r_pred[t, 1],
                #               alen * np.cos(traj_r_pred[t, 2]), alen * np.sin(traj_r_pred[t, 2]),
                #               head_width=0.2, color='r', label='pred')
                #     axs.arrow(traj_r_ub[t, 0], traj_r_ub[t, 1],
                #               alen * np.cos(traj_r_ub[t, 2]), alen * np.sin(traj_r_ub[t, 2]),
                #               head_width=0.2, color='b', label='ub')
                #     axs.arrow(traj_r_greedy[t, 0], traj_r_greedy[t, 1],
                #               alen * np.cos(traj_r_greedy[t, 2]), alen * np.sin(traj_r_greedy[t, 2]),
                #               head_width=0.2, color='g', label='greedy')
                #     axs.set_xlim(-d_max, d_max)
                #     axs.set_ylim(-d_max, d_max)
                #     axs.set_xticks([])
                #     axs.set_yticks([])
                #     axs.set_aspect('equal', 'box')
                #     plt.tight_layout()
                #     # plt.show()
                #
                #     # Label on the left top corner.
                #     # Blue dots
                #     axs.text(-d_max + 0.5, d_max - 0.5, f'Time step: {t}', fontsize=12, color='black')
                #
                #     # Save the figure.
                #     plt.savefig(vis_dir + "traj_map_{}_{:02d}.png".format(img_name, t))
                #     print(f'Saved {vis_dir + "traj_map_{}_{:02d}.png".format(img_name, t)}')
                #     plt.close()
                # ---------------------------------------------------------------

                # # ---------------------------------------------------------------
                # # Visualize the trajectories as one figure. Comment out the above code.
                # fig, axs = plt.subplots(1, 1)
                # axs.imshow(map_env, cmap='gray', alpha=0.5, vmin=-1, vmax=1, extent=extent)
                # axs.plot(traj_hist[i, :, 0], traj_hist[i, :, 1], c='g', label='hist', alpha=0.5)
                # axs.plot(traj_label[i, :, 0], traj_label[i, :, 1], c='b', label='label', alpha=0.5)
                # axs.plot(traj_pred[i, :, 0], traj_pred[i, :, 1], c='r', label='pred', alpha=0.5)
                # # axs.plot(traj_hist[i, :, 0], traj_hist[i, :, 1], 'b', label='hist')
                # # axs.plot(traj_label[i, :, 0], traj_label[i, :, 1], 'g', label='label')
                # # axs.plot(traj_pred[i, :, 0], traj_pred[i, :, 1], 'r', label='pred')
                #
                # # for t in range(n_pred):
                # # Plot the robot pose as a vector, color in red.
                # for t in range(n_pred):
                #     axs.arrow(traj_r_pred[t, 0], traj_r_pred[t, 1],
                #               alen * np.cos(traj_r_pred[t, 2]), alen * np.sin(traj_r_pred[t, 2]),
                #               head_width=0.1, color='r', label='pred')
                #     axs.arrow(traj_r_ub[t, 0], traj_r_ub[t, 1],
                #               alen * np.cos(traj_r_ub[t, 2]), alen * np.sin(traj_r_ub[t, 2]),
                #               head_width=0.1, color='b', label='ub')
                #     axs.arrow(traj_r_greedy[t, 0], traj_r_greedy[t, 1],
                #               alen * np.cos(traj_r_greedy[t, 2]), alen * np.sin(traj_r_greedy[t, 2]),
                #               head_width=0.1, color='g', label='greedy')
                # axs.set_xlim(-d_max, d_max)
                # axs.set_ylim(-d_max, d_max)
                # axs.set_xticks([])
                # axs.set_yticks([])
                # axs.set_aspect('equal', 'box')
                # plt.tight_layout()
                # # plt.show()
                # # Save the figure.
                # plt.savefig(vis_dir + "traj_map_{}.png".format(img_name))
                # print(f'Saved {vis_dir + "traj_map_{}.png".format(img_name)}')
                # plt.close()
                # # ---------------------------------------------------------------

                # # ---------------------------------------------------------------
                # # Visualize the trajectories (Greedy, ub, DP) as three sub-figures. Comment out the above code.
                # fig, axs = plt.subplots(1, 2, figsize=(10, 5))
                #
                # # # Greedy
                # # axs[0].imshow(map_env, cmap='gray', alpha=0.5, vmin=-1, vmax=1, extent=extent)
                # # axs[0].plot(traj_hist[i, :, 0], traj_hist[i, :, 1], c='g', label='hist', alpha=0.5)
                # # axs[0].plot(traj_pred[i, :, 0], traj_pred[i, :, 1], c='r', label='pred', alpha=0.5)
                # # for t in range(n_pred):
                # #     axs[0].arrow(traj_r_greedy[t, 0], traj_r_greedy[t, 1],
                # #                  alen * np.cos(traj_r_greedy[t, 2]), alen * np.sin(traj_r_greedy[t, 2]),
                # #                  head_width=0.2, color='g')
                # # axs[0].set_xlim(-d_max, d_max)
                # # axs[0].set_ylim(-d_max, d_max)
                # # axs[0].set_xticks([])
                # # axs[0].set_yticks([])
                # # axs[0].set_aspect('equal', 'box')
                # # axs[0].legend()
                # # axs[0].text(-d_max + 0.5, -d_max + 0.5, f'Greedy + Predicted trajectory', fontsize=12, color='black')
                #
                # # UB
                # axs[0].imshow(map_env, cmap='gray', alpha=0.5, vmin=-1, vmax=1, extent=extent)
                # axs[0].plot(traj_hist[i, :, 0], traj_hist[i, :, 1], c='g', label='hist', alpha=0.5)
                # axs[0].plot(traj_label[i, :, 0], traj_label[i, :, 1], c='b', label='label', alpha=0.5)
                # for t in range(n_pred):
                #     axs[0].arrow(traj_r_ub[t, 0], traj_r_ub[t, 1],
                #                  alen * np.cos(traj_r_ub[t, 2]), alen * np.sin(traj_r_ub[t, 2]),
                #                  head_width=0.2, color='b')
                # axs[0].set_xlim(-d_max, d_max)
                # axs[0].set_ylim(-d_max, d_max)
                # axs[0].set_xticks([])
                # axs[0].set_yticks([])
                # axs[0].set_aspect('equal', 'box')
                # axs[0].legend()
                # axs[0].text(-d_max + 0.5, -d_max + 0.5, f'DP + G.T. trajectory', fontsize=12, color='black')
                #
                # # DP
                # axs[1].imshow(map_env, cmap='gray', alpha=0.5, vmin=-1, vmax=1, extent=extent)
                # axs[1].plot(traj_hist[i, :, 0], traj_hist[i, :, 1], c='g', label='hist', alpha=0.5)
                # axs[1].plot(traj_pred[i, :, 0], traj_pred[i, :, 1], c='r', label='pred', alpha=0.5)
                # for t in range(n_pred):
                #     axs[1].arrow(traj_r_pred[t, 0], traj_r_pred[t, 1], alen * np.cos(traj_r_pred[t, 2]), alen * np.sin(traj_r_pred[t, 2]),
                #                  head_width=0.2, color='r')
                # axs[1].set_xlim(-d_max, d_max)
                # axs[1].set_ylim(-d_max, d_max)
                # axs[1].set_xticks([])
                # axs[1].set_yticks([])
                # axs[1].set_aspect('equal', 'box')
                # # axs[2].set_title('DP + Predicted trajectory')
                # axs[1].legend()
                # axs[1].text(-d_max + 0.5, -d_max + 0.5, f'DP + Predicted trajectory', fontsize=12, color='black')
                #
                # plt.tight_layout()
                # # plt.show()
                #
                # # Save the figure.
                # plt.savefig(vis_dir + "traj_map_{}_sep.png".format(img_name))
                # print(f'Saved {vis_dir + "traj_map_{}_sep.png".format(img_name)}')
                # # ---------------------------------------------------------------


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default='real_Path_GRU')
    parser.add_argument('--mode', default='test')
    parser.add_argument('--test_pose', action='store_true', default=False)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epoch', type=int, default=3600)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--vis_traj_map', action='store_true', default=False)
    parser.add_argument('--vis_skeleton', action='store_true', default=False)
    parser.add_argument('--exp', default='1114', type=str, help='experiment name')
    parser.add_argument('--map', default='def', type=str, help='map visibility')
    args = parser.parse_args()

    """setup"""
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dtype = torch.float32
    torch.set_default_dtype(dtype)

    test(args)
