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
import time

plt.rcParams["savefig.bbox"] = 'tight'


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
    # data_time_start = time.time()
    dataset = DatasetGTA('test', cfg)
    dataloader = DataLoader(dataset, batch_size=bs, shuffle=True, num_workers=6)
    # data_time_end = time.time()

    # data_time = data_time_end - data_time_start
    # dataloader = DataLoader(dataset, batch_size=bs, shuffle=True, num_workers=0)

    # inf_time_list = []

    vis_dir = os.path.join(os.path.dirname(__file__), f'results/{args.cfg}_{args.exp}/vis/')
    os.makedirs(vis_dir, exist_ok=True)

    with torch.no_grad():
        num_samples = 0
        start = time.time()

        for poses_inp, poses_label in tqdm(dataloader):
            bs = poses_inp['pose']['pose'].shape[0]
            poses_pred = model(poses_inp)
            num_samples += bs

        stop = time.time()
        time_perimg = (stop - start) / num_samples
        # inf_time_list.append(time_perimg)

    # print("Average inference time in seconds: ", np.mean(np.array(inf_time_list)+data_time))
    print("Average inference time in seconds: ", time_perimg)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default='real_Path_GRU')
    parser.add_argument('--mode', default='test')
    parser.add_argument('--test_pose', action='store_true', default=False)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epoch', type=int, default=1800)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--vis_traj_map', action='store_true', default=False)
    parser.add_argument('--vis_skeleton', action='store_true', default=False)
    parser.add_argument('--exp', default='1012', type=str, help='experiment name')
    parser.add_argument('--map', default='def', type=str, help='map visibility')
    args = parser.parse_args()

    """setup"""
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dtype = torch.float32
    torch.set_default_dtype(dtype)


    test(args)
