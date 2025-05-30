import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

# from datasets.dataset_test import DatasetGTA
from datasets.dataset_gta import DatasetGTA
from models.motion_pred import get_model


# from torch.utils.tensorboard import SummaryWriter


class DPPlanner:

    def __init__(self, n_pred, d_max, n_sample):
        self.n_time = n_pred
        self.d_max = d_max
        self.n_sample = n_sample

        # Kinematic constraints.
        self.v_max = 0.5
        self.max_rot = 30. / 180. * np.pi

        self.offset = 1.0  # Offset for the distance to the human.

        self.lamb_t = 0.9  # Decay factor for the value function.
        self.lamb_v = 1.0  # Factor for the view planning metric.
        self.lamb_o = 1.0  # Factor for the collision.

        # Setup parameters for the state space discretization.
        self.vs_xy = np.array(0.1)  # Voxel size in x and y.
        self.vs_theta = np.array(15. / 180. * np.pi)  # Voxel size in theta.
        self.n_voxel_xy = round(2 * d_max / self.vs_xy) + 1
        self.n_voxel_theta = round(2 * np.pi / self.vs_theta) + 1
        self.n_neighbor = round(self.v_max / self.vs_xy)

        # Discretize the state space and time horizon, prepare the value function.
        # Define the state space as (x, y, theta).
        xx = np.linspace(-self.d_max, self.d_max, self.n_voxel_xy)
        yy = np.linspace(-self.d_max, self.d_max, self.n_voxel_xy)
        rr = np.linspace(-np.pi, np.pi, self.n_voxel_theta)  # Use r for theta to avoid confusion.
        xyr = np.meshgrid(xx, yy, rr)  # Note: xyr is in (x, y, r) order.
        self.xyr = torch.from_numpy(np.stack(xyr, axis=-1).reshape(-1, 3))
        self.n_xyr = self.xyr.shape[0]

        # Discretize the action space.
        vv = np.linspace(0, self.v_max, round(self.v_max / self.vs_xy) + 1)
        ww = np.linspace(-np.pi / 6, np.pi / 6, round((2 * np.pi / 6) / self.vs_theta) + 1)
        vw = np.meshgrid(vv, ww)
        self.vw = torch.from_numpy(np.stack(vw, axis=-1).reshape(-1, 2))
        self.n_vw = self.vw.shape[0]

        # Prepare the value function.
        # Value function is a function of (x, y, theta, t).
        self.V = torch.zeros((self.n_voxel_xy, self.n_voxel_xy, self.n_voxel_theta, self.n_time))

        # Also prepare the method for state-index conversion.
        self.state2idx = lambda x, y, r: (torch.round((x + self.d_max) / self.vs_xy),
                                          torch.round((y + self.d_max) / self.vs_xy),
                                          torch.round((r + np.pi) / self.vs_theta))
        self.action2idx = lambda v, w: (torch.round(v / self.vs_xy), torch.round((w + np.pi) / self.vs_theta))

        self.dt = 1
        # self.colors_inp = [colorFader('#ff8f06', '#1f06ff', i / n_pred) for i in range(n_pred)]

        # Prepare the weight among the samples. Assume uniform weight for now.
        self.lamb_samp = torch.ones(n_sample) / n_sample

    def build_cost_map(self, traj, map):
        """
        Given the predicted trajectory (n_samples), we build the cost map for the path planning.
        The cost function is written as two terms.
        The first term is the PPA value, defined by dist / cos(theta).
        The second term is the collision between the local map, defined by the Signed Distance Function (SDF).
        """
        # We will first calculate the summed cost for each time step separately.
        # Then we will use dynamic programming to iterate the value function.
        tau = torch.from_numpy(traj)
        n_sample, n_pred, _ = tau.shape
        tau_rep = tau.repeat(self.n_xyr, 1, 1, 1)  # (n_xyr, n_sample, n_pred, 2)
        xy_rep = self.xyr[:, :2].repeat(n_sample, n_pred, 1, 1).permute(2, 0, 1, 3)  # (n_xyr, n_sample, n_pred, 2)
        vec_t2r = xy_rep - tau_rep  # (n_xyr, n_sample, n_pred, 2)
        dist_nsample = torch.norm(vec_t2r, dim=-1)  # (n_xyr, n_sample, n_pred)
        dist_shift = torch.abs(dist_nsample - self.offset) + self.offset  # (n_xyr, n_sample, n_pred)

        # # Sum over n_sample. Note dist is in (y, x, t) order.
        # self.dist = dist_shift.sum(dim=1).reshape(self.n_voxel_xy, self.n_voxel_xy, self.n_voxel_theta, n_pred)

        # Calculate the heading direction and viewing direction for each state.
        # 1. The heading direction of the human (given trajectory).
        theta = torch.atan2(tau[:, 1:, 1] - tau[:, :-1, 1], tau[:, 1:, 0] - tau[:, :-1, 0])
        theta = torch.cat((theta, theta[:, -1].unsqueeze(1)), dim=1)  # Repeat the last element. (n_sample, n_pred)
        u_tau = torch.cat((torch.cos(theta).unsqueeze(-1), torch.sin(theta).unsqueeze(-1)), dim=-1)
        u_tau_rep = u_tau.unsqueeze(0).repeat(self.n_xyr, 1, 1, 1)  # (n_xyr, n_sample, n_pred, 2)
        # 2. The viewing direction of the robot (given state) in cos(theta).
        u_r = torch.cat((torch.cos(self.xyr[:, 2]).unsqueeze(-1), torch.sin(self.xyr[:, 2]).unsqueeze(-1)), dim=-1)
        u_r_rep = u_r[:, None, None, :].repeat(1, n_sample, n_pred, 1)  # (n_xyr, n_sample, n_pred, 2)
        cos_theta = (u_tau_rep * u_r_rep).sum(-1)
        cos_theta_filter = torch.max(cos_theta, torch.tensor(0.001)) + 1  # Filter out negative values.
        # 3. Filter out the states that the robot is behind the human.
        cos_theta_filter[(vec_t2r * u_tau_rep).sum(-1) < 0] = 1
        # 4. Calculate the PPA values (inverse) defined by dist / cos(theta).
        self.ppa_inv = (dist_shift / cos_theta_filter).reshape(self.n_voxel_xy, self.n_voxel_xy, self.n_voxel_theta, n_sample, n_pred)

        # # Visualize the summed cost for test purpose. Uncomment this part for visualization.
        # fig, axs = plt.subplots(1, n_pred)
        # for t in range(n_pred):
        #     ax = axs[t]
        #     dist_t = self.dist[:, :, 0, t].cpu().numpy()
        #     ax.imshow(dist_t, cmap='jet', alpha=0.5, aspect='auto',
        #               extent=(-self.d_max, self.d_max, -self.d_max, self.d_max), origin='lower')
        #     ax.scatter(traj[:, t, 0], traj[:, t, 1], c='r')
        #     ax.set_xlim(-self.d_max, self.d_max)
        #     ax.set_ylim(-self.d_max, self.d_max)
        #     ax.set_xticks([])
        #     ax.set_yticks([])
        #     ax.set_aspect('equal', 'box')
        # plt.tight_layout()
        # plt.show()

        # Calculate the collision cost.
        self.epsilon = 0.1
        # First we figure out the states that are occupied in the local map.
        # Only consider the collision with the obstacles (1), not the free space (0) or the unknown (-1).
        map_occ = torch.abs(torch.from_numpy(map))  # (n_y, n_x)
        idx_map = torch.round((xy_rep + self.d_max) / (2 * self.d_max) * (map_occ.shape[1] - 1)).long()
        idx_map = torch.clamp(idx_map, 0, map_occ.shape[1] - 1)
        occupied = map_occ[idx_map[:, :, :, 1], idx_map[:, :, :, 0]]  # (n_xyr, n_sample, n_pred)
        # Then we calculate the SDF value for the occupied states.
        # sdf = - dist_nsample + self.epsilon  # (n_xyr, n_sample, n_pred)
        # sdf = torch.clamp(sdf, min=0)
        # sdf = sdf * occupied  # (n_xyr, n_sample, n_pred)
        self.occ = occupied.reshape(self.n_voxel_xy, self.n_voxel_xy, self.n_voxel_theta, n_sample, n_pred).int()

        # # Visualize the sdf function for test purpose. Uncomment this part for visualization.
        # fig, axs = plt.subplots(1, n_pred)
        # for t in range(n_pred):
        #     ax = axs[t]
        #     vis = self.occ[:, :, 0, 0, t].cpu().numpy()
        #     ax.imshow(vis, cmap='gray', alpha=0.5, aspect='auto', vmin=0, vmax=1,
        #               extent=(-self.d_max, self.d_max, -self.d_max, self.d_max), origin='lower')
        #     ax.scatter(traj[:, t, 0], traj[:, t, 1], c='r')
        #     ax.set_xlim(-self.d_max, self.d_max)
        #     ax.set_ylim(-self.d_max, self.d_max)
        #     ax.set_xticks([])
        #     ax.set_yticks([])
        #     ax.set_aspect('equal', 'box')
        # plt.tight_layout()
        # plt.show()

        # Combine the two costs.
        self.cost_map = self.lamb_v * self.ppa_inv + self.lamb_o * self.occ

    # def update_weight_posterior(self, traj_obs, traj_pred):
    #     prob_norm = get_posterior_probability(traj_obs[None, ...], traj_pred[None, ...])
    #     self.lamb_samp = torch.from_numpy(prob_norm.squeeze(0))

    def plan(self, pose, traj, map):
        """
        Given the predicted trajectory (n_samples), we plan the optimal path using dynamic programming.
        Denote the trajectory as tau = {x_0, x_1, ..., x_{n_pred}}.
        Define the cost function J = sum_{t=0}^{n_pred} lambda_{tau} sum_{i=1}^{n_sample} ||x_i - tau_t||_2^2.
        Find the optimal action u = (v, w) at each time step t, such that J is minimized.
        :param pose: The robot position, in (x, y, theta) format.
        :param traj: The desired trajectory, in (n_sample, n_pred, 2) format.
        """

        # Count calculation time.
        start_time = time.time()

        # Build the cost map.
        self.build_cost_map(traj, map)

        # Set up the value function at the last time step.
        # dist = torch.norm(xy - r, dim=1).reshape(n_voxel, n_voxel)  # Note dist is in (y, x) order.
        # Sum over n_sample using the weight lambda_weight. Note dist is in (y, x, t) order.
        cost_map_weighted = self.lamb_samp[None, None, None, :] * self.cost_map[:, :, :, :, -1]
        self.V[:, :, :, -1] = cost_map_weighted.sum(dim=-1)

        # We calculate all the potential 'next' state using the transition function.
        # The transition function is a function of (x, y, theta, v, w).
        # (x, y, theta) = (x, y, theta) + (v * cos(theta),
        #                                  v * sin(theta),
        #                                  w).
        #               = (x, y, theta) + B * (v, w).
        # B = [[cos(theta), 0],
        #      [sin(theta), 0],
        #      [0, 1]].
        # Note that we use repeat_interleave to repeat the rows for the states, and repeat for the actions.
        # i.e. (n_xyr, n_vw, 3) and (n_xyr, n_vw, 2) respectively.
        # For states [[x1, y1, r1], [x2, y2, r2]], and actions [[v1, w1], [v2, w2]], for example
        # We order the repeated states as [[x1, y1, r1], [x1, y1, r1], [x1, y1, r1], [x2, y2, r2], [x2, y2, r2]],
        # and the repeated actions as [[v1, w1], [v2, w2], [v1, w1], [v2, w2]].
        cos_theta = torch.cos(self.xyr[:, 2]).unsqueeze(1)
        sin_theta = torch.sin(self.xyr[:, 2]).unsqueeze(1)
        B = torch.cat((cos_theta, sin_theta, torch.ones_like(cos_theta)), dim=1)
        B_rep = B.repeat_interleave(self.n_vw, dim=0)
        xyr_rep = self.xyr.repeat_interleave(self.n_vw, dim=0)
        xyr_next = xyr_rep
        vw_rep = self.vw.repeat(self.n_xyr, 1)
        xyr_next[:, 0] = xyr_next[:, 0] + vw_rep[:, 0] * B_rep[:, 0] * self.dt  # x' = x + v * cos(theta) * dt
        xyr_next[:, 1] = xyr_next[:, 1] + vw_rep[:, 0] * B_rep[:, 1] * self.dt  # y' = y + v * sin(theta) * dt
        xyr_next[:, 2] = xyr_next[:, 2] + vw_rep[:, 1] * B_rep[:, 2] * self.dt  # r' = r + w * dt
        xyr_next[:, 0] = torch.clamp(xyr_next[:, 0], -self.d_max, self.d_max)
        xyr_next[:, 1] = torch.clamp(xyr_next[:, 1], -self.d_max, self.d_max)
        xyr_next[:, 2] = (xyr_next[:, 2] + np.pi) % (2 * np.pi) - np.pi
        self.xyr_next = xyr_next.reshape(self.n_xyr * self.n_vw, 3)  # (n_xyr * n_vw, 3)

        # Construct value function using dynamic programming, from the last time step to the first.
        for t in reversed(range(self.n_time - 1)):
            # Get index of the next state.
            i, j, k = self.state2idx(self.xyr_next[:, 0], self.xyr_next[:, 1], self.xyr_next[:, 2])
            i, j, k = i.long(), j.long(), k.long()

            V_next = self.V[j, i, k, t + 1].reshape(self.n_xyr, self.n_vw)  # order could be wrong
            V_min = V_next.min(dim=1).values.reshape(self.n_voxel_xy, self.n_voxel_xy, self.n_voxel_theta)

            # Construct among all the state-action pairs.
            cost_map_weighted = self.lamb_samp[None, None, None, :] * self.cost_map[:, :, :, :, t]
            self.V[:, :, :, t] = cost_map_weighted.sum(dim=-1) + self.lamb_t * V_min

            # # Visualize the minimum value function for test purpose. Uncomment this part for visualization.
            # v_min_vis = V_min.cpu().numpy()
            # fig, axs = plt.subplots(1, self.n_voxel_theta, figsize=(self.n_voxel_theta, 1))
            # for r in range(self.n_voxel_theta):
            #     ax = axs[r]
            #     ax.imshow(v_min_vis[:, :, r], cmap='jet', alpha=0.5, vmin=0, vmax=2, aspect='auto',
            #               extent=(-self.d_max, self.d_max, -self.d_max, self.d_max), origin='lower')
            #     ax.scatter(tau[0, t, 0], tau[0, t, 1], c='r')
            #     ax.set_xlim(-self.d_max, self.d_max)
            #     ax.set_ylim(-self.d_max, self.d_max)
            #     ax.set_xticks([])
            #     ax.set_yticks([])
            #     ax.set_aspect('equal', 'box')
            # plt.tight_layout()
            # plt.show()

        # # ---------------------------------------------------------------------
        # # Now we visualize the value function.
        # vis_step = 1
        # fig, axs = plt.subplots(1, self.n_time // vis_step)
        # for t in range(0, self.n_time, vis_step):
        #     ax = axs[t // vis_step]
        #     # v_t_vis = V[:, :, t].cpu().numpy().transpose()
        #     v_t_vis = self.V[:, :, 0, t].cpu().numpy()  # theta = 0
        #     ax.imshow(v_t_vis, cmap='jet', alpha=0.5, vmin=0, vmax=10, aspect='auto',
        #               extent=(-self.d_max, self.d_max, -self.d_max, self.d_max), origin='lower')
        #     ax.scatter(tau[0, t, 0], tau[0, t, 1], c='r')
        #     ax.set_xlim(-self.d_max, self.d_max)
        #     ax.set_ylim(-self.d_max, self.d_max)
        #     ax.set_xticks([])
        #     ax.set_yticks([])
        #     ax.set_aspect('equal', 'box')
        # plt.tight_layout()
        # plt.show()
        # # ---------------------------------------------------------------------

        # ---------------------------------------------------------------------
        # Given the value function, we calculate the optimal path using dynamic programming.
        pose = torch.from_numpy(pose)
        path = [pose]
        for t in range(1, self.n_time):
            # Calculate the potential next state.
            B = torch.tensor([[torch.cos(pose[2]), 0],
                              [torch.sin(pose[2]), 0],
                              [0, 1]])
            pose_rep = pose[None, :].repeat(self.n_vw, 1)
            pose_next_rep = pose_rep + (B @ self.vw.T).T * self.dt
            pose_next_rep[:, 0] = torch.clamp(pose_next_rep[:, 0], -self.d_max, self.d_max)
            pose_next_rep[:, 1] = torch.clamp(pose_next_rep[:, 1], -self.d_max, self.d_max)
            pose_next_rep[:, 2] = (pose_next_rep[:, 2] + np.pi) % (2 * np.pi) - np.pi

            # Get index of the next state.
            i, j, k = self.state2idx(pose_next_rep[:, 0], pose_next_rep[:, 1], pose_next_rep[:, 2])
            i, j, k = i.long(), j.long(), k.long()
            v_next = self.V[j, i, k, t]
            idx = torch.argmin(v_next)
            # v_min = v_next.min(dim=1).values

            # Iterate the pose.
            pose_next = pose + (B @ self.vw[idx].unsqueeze(0).T).T * self.dt
            pose_next = pose_next.squeeze(0)
            pose_next[0] = np.clip(pose_next[0], -self.d_max, self.d_max)
            pose_next[1] = np.clip(pose_next[1], -self.d_max, self.d_max)
            pose_next[2] = (pose_next[2] + np.pi) % (2 * np.pi) - np.pi
            path.append(pose_next)
            pose = pose_next
        # ---------------------------------------------------------------------

        path = torch.stack(path).cpu().numpy()

        # # ---------------------------------------------------------------------
        # # Now we visualize the optimal path.
        # alen = self.v_max * self.dt * 0.5
        # fig, axs = plt.subplots(1, 1)
        # axs.imshow(self.V[:, :, 0, -1].numpy(), cmap='gray', alpha=0.5,
        #            extent=(-self.d_max, self.d_max, -self.d_max, self.d_max), origin='lower')
        # axs.plot(traj[0, :, 0], traj[0, :, 1], c='r')  # For test purpose,
        # axs.scatter(path[:, 0], path[:, 1], c=self.colors_inp)
        # for t in range(self.n_time):
        #     axs.arrow(path[t, 0], path[t, 1], alen * np.cos(path[t, 2]), alen * np.sin(path[t, 2]),
        #               color=self.colors_inp[t], head_width=0.05)  # Plot the robot pose as a vector, color in red.
        # axs.set_xlim(-self.d_max, self.d_max)
        # axs.set_ylim(-self.d_max, self.d_max)
        # axs.set_xticks([])
        # axs.set_yticks([])
        # axs.set_aspect('equal', 'box')
        # plt.tight_layout()
        # plt.show()
        # # ---------------------------------------------------------------------

        # Print the calculation time.
        print('[DP] Path planning time: {:.4f} s'.format(time.time() - start_time))
        return path


def test(args):
    # construct model
    # Load config.
    cfg_name = 'cfg/%s.yml' % args.cfg
    cfg = yaml.safe_load(open(cfg_name, 'r'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pose_predictor = get_model(cfg).to(dtype=torch.float32, device=device)

    # Set random seed for reproducibility.
    seed = 6
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Setup parameters
    epoch = args.epoch
    batch_size = args.batch_size
    n_sample = 10

    n_pred = cfg['dataset_specs']['n_pred']  # Number of predicted frames
    d_max = cfg['dataset_specs']['max_dist_from_human']

    weights_dir = os.getcwd() + f'/results/{args.cfg}_{args.exp}/models/'
    os.makedirs(weights_dir, exist_ok=True)
    net_path_save = weights_dir + 'net_{:03d}.pt'.format(epoch)
    pose_predictor.load_model(net_path_save)
    print(f'Loaded model from {net_path_save}')

    dataset = DatasetGTA('train', cfg)
    n_train_samp = int(0.8 * len(dataset))
    dataset_train, dataset_test = torch.utils.data.random_split(dataset, [n_train_samp, len(dataset) - n_train_samp])
    # dataloader_train = DataLoader(dataset_train, batch_size=batch_size, shuffle=True, num_workers=6)
    # dataloader_test = DataLoader(dataset_test, batch_size=batch_size, shuffle=True, num_workers=6)
    # dataloader_train = DataLoader(dataset_train, batch_size=batch_size, shuffle=True, num_workers=0)
    dataloader_test = DataLoader(dataset_test, batch_size=batch_size, shuffle=True, num_workers=0)

    with torch.no_grad():
        poses_inp, poses_label = next(iter(dataloader_test))
        poses_outp = pose_predictor.inference(poses_inp, n_sample=n_sample)

        traj_pred = poses_outp['pose']['traj'].cpu().numpy()

        pose_inp = poses_inp['pose']['pose'].cpu().numpy()
        traj_inp = pose_inp[:, :, cfg['dataset_specs']['root_idx'], :2]

        pose_label = poses_label['pose']['pose'].cpu().numpy()
        traj_gt = pose_label[:, :, cfg['dataset_specs']['root_idx'], :2]
        traj_gt_repeat = np.repeat(traj_gt, n_sample, axis=0)

        loss = F.mse_loss(torch.from_numpy(traj_pred), torch.from_numpy(traj_gt_repeat))
        print(f'Loss: {loss}')
        # print(traj_pred[0])

        # Visualize the trajectory inputs and predictions.
        # samples are bsx10x2. Draw them all in subplots.
        # Note that x, y should be at equal distance from the origin.

        bs = batch_size

        # We are using the map for now. Uncomment this part for visualization.
        # Prepare the map.
        maps_raw = poses_inp['env']['map'].cpu().numpy().squeeze()
        maps = np.repeat(maps_raw, n_sample, axis=0)
        maps_vis = maps.reshape((bs, n_sample, maps_raw.shape[1], maps_raw.shape[2]))

        i_batch, i_s = 2, 4
        traj_pred_vis = traj_pred.reshape((bs, n_sample, n_pred, 2))
        # traj_pred_vis = traj_pred_vis[:, i_sample, :, :][:, None, :, :].repeat(n_sample, 1)    # Test purpose
        traj_gt_vis = traj_gt_repeat.reshape((bs, n_sample, n_pred, 2))

        # # Create a linear trajectory for testing.
        # xx = np.linspace(0, 2.1, n_pred)
        # yy = np.linspace(0, 1.4, n_pred)
        # traj_pred_test = np.stack((xx, yy), axis=-1)[None, :, :]

        # Sample a robot position.
        # pose = np.random.rand(2) * 2 * d_max - d_max
        pose = np.array([1.0, 0., 0.0])
        print("Robot position:", pose)

        planner = DPPlanner(n_pred, d_max, n_sample=1)

        # ---------------------------------------------------------------------
        # Now we visualize the optimal path.
        colors_inp = [colorFader('#ff8f06', '#1f06ff', i / n_pred) for i in range(n_pred)]
        ks = torch.arange(0, n_pred + 1, 3)
        alen = 0.25
        fig, axs = plt.subplots(1, len(ks))
        extent = (-d_max, d_max, -d_max, d_max)
        for ki, k in enumerate(ks):
            planner.update_weight_posterior(traj_gt_vis[i_batch, :, :k + 1], traj_pred_vis[i_batch])
            prob_norm = planner.lamb_samp
            path = planner.plan(pose, traj_pred_vis[i_batch], maps_raw[i_batch])
            prob_vis = prob_norm.cpu().numpy()
            prob_vis = (prob_vis - prob_vis.min()) / (prob_vis.max() - prob_vis.min())

            # V = planner.V
            # axs.imshow(V[:, :, 0, -1].numpy(), cmap='gray', alpha=0.5, extent=extent, origin='lower')
            axs[ki].imshow(maps_vis[i_batch, 0], cmap='gray', vmin=-1, vmax=1, alpha=0.5, extent=extent)
            axs[ki].scatter(traj_inp[i_batch, :, 0], traj_inp[i_batch, :, 1], c='g')
            # axs.plot(traj_pred_vis[i_batch, 0, :, 0], traj_pred_vis[i_batch, 0, :, 1], c='r')  # For test purpose,
            for i_s in range(n_sample):
                axs[ki].plot(traj_pred_vis[i_batch, i_s, :, 0], traj_pred_vis[i_batch, i_s, :, 1],  c='r', alpha=float(prob_vis[i_s]))
                # axs[ki].plot(traj_pred_vis[i_batch, i_s, :k + 1, 0], traj_pred_vis[i_batch, i_s, :k + 1, 1], c='r', alpha=float(prob_vis[i_s]))
            for t in range(n_pred):
                axs[ki].arrow(path[t, 0], path[t, 1], alen * np.cos(path[t, 2]), alen * np.sin(path[t, 2]),
                              color=colors_inp[t], head_width=0.05)  # Plot the robot pose as a vector, color in red.
            axs[ki].plot(traj_gt[i_batch, :, 0], traj_gt[i_batch, :, 1], c='b', alpha=0.5)
            axs[ki].scatter(path[:, 0], path[:, 1], c=colors_inp)
            axs[ki].text(-d_max + 0.5, d_max - 0.5, f'k={k}', fontsize=12, color='white')
            axs[ki].set_xlim(-d_max, d_max)
            axs[ki].set_ylim(-d_max, d_max)
            axs[ki].set_xticks([])
            axs[ki].set_yticks([])
            axs[ki].set_aspect('equal', 'box')
        plt.tight_layout()
        plt.show()
        # ---------------------------------------------------------------------


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default='gta_Path_DIF')
    parser.add_argument('--mode', default='train')
    parser.add_argument('--test', action='store_true', default=False)
    parser.add_argument('--train_pathnet', action='store_true', default=True)
    parser.add_argument('--train_posenet', action='store_true', default=True)
    parser.add_argument('--epoch', default=1000, type=int, help='number of total epochs to run')
    parser.add_argument('--batch_size', default=5, type=int, help='batch size')
    parser.add_argument('--exp', default='1104', type=str, help='experiment name')

    args = parser.parse_args()

    test(args)
