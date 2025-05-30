import torch
import yaml
from torch.cuda.amp import autocast

from models.pvcnn_dct import PVCNN2_DCT_CONT
from models.rnn import GRU_POSE
from utils.util import get_dct_matrix


class Baseline_DCT(torch.nn.Module):

    def __init__(self, cfg):
        super(Baseline_DCT, self).__init__()
        self.cfg = cfg
        self.n_hist = cfg['dataset_specs']['n_hist']
        self.n_pred = cfg['dataset_specs']['n_pred']
        self.n_joints = cfg['dataset_specs']['n_joints']
        self.test_mode = not (cfg['mode'] == 'train' and cfg['dataset_specs']['use_pose_gt'])
        self.train_pathnet = cfg['model_specs']['train_pathnet']
        self.train_posenet = cfg['model_specs']['train_posenet']

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        data_name = 'gta' if cfg['dataset'] == 'GTA' else 'real'
        cfg_pathnet = yaml.safe_load(open('cfg/%s.yml' % '{}_PVCNN2_DCT_CONT'.format(data_name), 'r'))
        cfg_posenet = yaml.safe_load(open('cfg/%s.yml' % '{}_GRU_POSE'.format(data_name), 'r'))
        self.pathnet = PVCNN2_DCT_CONT(cfg_pathnet['model_specs'])
        self.posenet = GRU_POSE(cfg_posenet['model_specs'])
        self.pathnet.train() if self.train_pathnet else self.pathnet.eval()
        self.posenet.train() if self.train_posenet else self.posenet.eval()

        self.sigma = cfg_pathnet['dataset_specs']['sigma']
        self.pad_idx = list(range(self.n_hist)) + [self.n_hist - 1] * self.n_pred
        self.dtype = torch.float32
        self.n_hist = cfg['dataset_specs']['n_hist']
        self.n_pred = cfg['dataset_specs']['n_pred']
        dct_n = cfg['model_specs']['dct_n']
        n_total = self.n_hist + self.n_pred
        self.dct_m, self.idct_m = get_dct_matrix(n_total, is_torch=True)
        self.dct_m = self.dct_m.to(dtype=self.dtype, device=self.device)[:dct_n]
        self.idct_m = self.idct_m.to(dtype=self.dtype, device=self.device)[:, :dct_n]
        params = {}
        params['dct_m'] = self.dct_m
        params['idct_m'] = self.idct_m

        self.max_dist_from_human = cfg['dataset_specs']['max_dist_from_human']
        self.map_size = cfg['dataset_specs']['map_size']
        self.resol = 2 * self.max_dist_from_human / self.map_size
        self.root_idx = cfg['dataset_specs']['root_idx']
        self.is_amp = False
        self.root_idx_list = [self.root_idx * 3, self.root_idx * 3 + 1, self.root_idx * 3 + 2]

        self.wscene = cfg_posenet['model_specs']['wscene']
        self.wcont = cfg_posenet['model_specs']['wcont']

    def pred_pathnet(self, pose, scene_vert):
        device = self.device
        with torch.no_grad():
            joints = pose.to(device=device)
            bs, _, jn, _ = pose.shape
            scene_vert = scene_vert.to(device=device)
            sn = scene_vert.shape[1]
            with autocast(enabled=self.is_amp):
                is_cont = (scene_vert[:, None, :, None, :] - joints[:, :, None, :, :]).norm(dim=-1)
                is_cont = torch.exp(-0.5 * is_cont ** 2 / self.sigma ** 2)  # [bs,seq,sn,21]
                is_cont_pad = is_cont[:, self.pad_idx].reshape([bs, self.n_hist + self.n_pred, -1])
                is_cont_dct = torch.matmul(self.dct_m[None], is_cont_pad).reshape([bs, self.dct_n, sn, jn])
                is_cont_dct = is_cont_dct.permute(0, 1, 3, 2).reshape([bs, self.dct_n * jn, sn])

            # if is_rand_rot:
            #     ang = torch.zeros([bs, 3], device=device, dtype=self.dtype)
            #     ang[:, 2] = torch.rand(bs, device=device, dtype=self.dtype) * math.pi
            #     rand_rot = torchgeometry.angle_axis_to_rotation_matrix(ang).unsqueeze(1)
            #     rand_tran = torch.rand([bs, 3], device=device, dtype=dtype) - 0.5
            #     rand_rot[:, 0, :3, 3] = rand_tran
            #     if wscene:
            #         scene_vert = torch.matmul(rand_rot[:, 0, :3, :3], scene_vert.transpose(1, 2)).transpose(1, 2) \
            #                      + rand_rot[:, :1, :3, 3]
            #
            #     joints = torch.matmul(rand_rot[:, :, :3, :3], joints.transpose(2, 3)).transpose(2, 3) \
            #              + rand_rot[:, :1, None, :3, 3]
            # else:
            #     rand_rot = None
            rand_rot = None

            joints_orig = joints[:, :, self.root_idx:self.root_idx + 1]
            joints = joints - joints_orig
            joints[:, :, self.root_idx:self.root_idx + 1] = joints_orig
        with autocast(enabled=self.is_amp):
            # def forward(self, x, scene, aux=None, cont_dct=None):
            cont_dct_est = self.model_cont(joints[:, :self.n_hist].reshape([bs, self.n_hist, -1]).transpose(0, 1),
                                           scene_vert.transpose(1, 2),
                                           None, cont_dct=is_cont_dct)  # (x, z, scene, aux_data=None, horizon=30, nk=5)
            cont_dct_est = cont_dct_est.reshape([bs, self.dct_n, jn, sn]).reshape([bs, self.dct_n, jn * sn])
            cont_est = torch.matmul(self.idct_m[None], cont_dct_est)
            cont_est = cont_est.reshape([bs, self.n_hist + self.n_pred, jn, sn]).transpose(2, 3)

        return cont_est, is_cont

    def pred_posenet(self, pose, scene_vert):
        device = self.device
        with torch.no_grad():
            bs = pose.shape[0]
            nj = pose.shape[2]
            joints = pose.to(device=device)
            if self.wscene or self.wcont:
                scene_vert = scene_vert.to(device=device).float()  # [:,:10000]

            # if is_rand_rot:
            #     ang = torch.zeros([bs, 3], device=device, dtype=dtype)
            #     ang[:, 2] = torch.rand(bs, device=device, dtype=dtype) * math.pi
            #     rand_rot = torchgeometry.angle_axis_to_rotation_matrix(ang).unsqueeze(1)
            #     rand_tran = torch.rand([bs, 3], device=device, dtype=dtype) - 0.5
            #     rand_rot[:, 0, :3, 3] = rand_tran
            #     if wscene or wcont:
            #         scene_vert = torch.matmul(rand_rot[:, 0, :3, :3], scene_vert.transpose(1, 2)).transpose(1, 2) \
            #                      + rand_rot[:, :1, :3, 3]
            #     joints = torch.matmul(rand_rot[:, :, :3, :3], joints.transpose(2, 3)).transpose(2, 3) \
            #              + rand_rot[:, :1, None, :3, 3]
            # else:
            #     rand_rot = None

            if self.wcont:
                dist = (scene_vert[:, None, :, None, :] - joints[:, :, None, :, :]).norm(dim=-1)
                min_dist_value = (dist.min(dim=2)[0] < 0.3).to(dtype=self.dtype)
                min_dist_idx = dist.min(dim=2)[1].reshape([-1])
                idx_tmp = torch.arange(bs, device=device)[:, None].repeat(
                    [1, (self.n_pred + self.n_hist) * nj]).reshape([-1])

                cont_points = scene_vert[idx_tmp, min_dist_idx, :].reshape([bs, self.n_hist + self.n_pred, nj, 3])
                cont_points = cont_points * min_dist_value[..., None]
                cont_points = torch.cat([cont_points, min_dist_value[..., None]], dim=-1)

            joints_orig = joints[:, :, self.root_idx:self.root_idx + 1]
            joints = joints - joints_orig
            joints[:, :, self.root_idx:self.root_idx + 1] = joints_orig

        with autocast(enabled=self.is_amp):

            # def forward(self, x, cont, cont_mask, aux=None, horizon=30,
            #             dct_m=None, idct_m=None, root_idx=None):
            y, root_traj = self.posenet(joints[:, :self.n_hist].reshape([bs, self.n_hist, -1]).transpose(0, 1),
                                        cont_points[:, self.n_hist:].reshape(
                                            [bs, self.n_pred, -1]) if self.wcont else None,
                                        None, None, self.n_pred, dct_m=self.dct_m, idct_m=self.idct_m,
                                        root_idx=self.root_idx_list)

            y = y.transpose(0, 1)
            y = y.reshape([bs, self.n_pred, -1, 3])
            return y

    def forward(self, poses_inp):
        # pred_info = {'pose': pose_pred, 'traj_map': traj_map_pred, 'traj': traj_raw}
        pred_info = {}
        pose = poses_inp['pose']['pose'].to(self.device)
        points = poses_inp['env']['pcd.points'].to(self.device)

        pose_gt = poses_inp['pose']['pose_gt'].to(self.device)
        joints_full = torch.cat([pose, pose_gt], dim=1).float()

        # if self.train_pathnet:
        #     pose_pred, traj_map_pred = self.pred_pathnet(pose, points)
        #     pred_info['traj'] = pose_pred.float()
        #     pred_info['traj_map'] = traj_map_pred.float()

        if self.train_posenet:
            pose_pred = self.pred_posenet(joints_full, points)
            pred_info['pose'] = pose_pred.float()
            pred_info['traj'] = pose_pred[:, :, self.root_idx, :2].float()

        # if self.test_mode:
        #     traj_pred, traj_map_pred = self.pred_pathnet(pose, occ_map, traj_map_hist)
        #     if self.traj_interp:
        #         traj_pred_x, traj_pred_y = traj_pred[:, :, 0], traj_pred[:, :, 1]
        #         traj_pred_x_new, traj_pred_y_new = [], []
        #         for traj_x, traj_y in zip(traj_pred_x, traj_pred_y):
        #             traj_x = traj_x.detach().cpu().numpy()
        #             traj_y = traj_y.detach().cpu().numpy()
        #             new_x = np.linspace(np.min(traj_x), np.max(traj_x), num=np.size(traj_x))
        #             coefs = np.polyfit(traj_x, traj_y, 2)
        #             new_y = np.polyval(coefs, new_x)
        #             traj_pred_x_new.append(new_x)
        #             traj_pred_y_new.append(new_y)
        #         traj_pred_x_new = torch.from_numpy(np.stack(traj_pred_x_new))
        #         traj_pred_y_new = torch.from_numpy(np.stack(traj_pred_y_new))
        #         traj_pred_interp = torch.stack((traj_pred_x_new, traj_pred_y_new), dim=-1)
        #         traj_pred_interp = traj_pred_interp.to(self.device).float()
        #         pose_pred = self.pred_posenet(pose, traj_pred_interp)
        #         pred_info = {'pose': pose_pred, 'traj_map': traj_map_pred, 'traj': traj_pred_interp}
        #     else:
        #         pose_pred = self.pred_posenet(pose, traj_pred)
        #         pred_info = {'pose': pose_pred, 'traj_map': traj_map_pred, 'traj': traj_pred}
        # else:
        #     traj_gt = poses_inp['pose']['pose_gt'][:, :, self.root_idx, :2].to(self.device)
        #     if self.train_pathnet:
        #         traj_pred, traj_map_pred = self.pred_pathnet(pose, occ_map, traj_map_hist)
        #         pred_info['traj'] = traj_pred.float()
        #         pred_info['traj_map'] = traj_map_pred.float()
        #     else:
        #         pred_info['traj'] = traj_gt.float()
        #         resol = 2 * self.max_dist_from_human / self.map_size
        #         map_shape = (traj_gt.shape[0], self.n_pred, self.map_size, self.map_size, 1)
        #         pred_info['traj_map'] = traj2map(traj_gt.float(), self.max_dist_from_human, resol, map_shape,
        #                                          device=None, binary=True).float()
        #         # pred_info['traj_map'] = traj_map_pred.float()
        #
        #     if self.train_posenet:
        #         pose_pred = self.pred_posenet(pose, traj_gt)
        #         pred_info['pose'] = pose_pred.float()
        #     else:
        #         traj_pred_3d_nj, pose_last_nf = self.prepare_pose_raw(pose, traj_gt)
        #         pose_pred_raw = traj_pred_3d_nj + pose_last_nf
        #         pred_info['pose'] = pose_pred_raw.float()

        pred = {'env': poses_inp['env'], 'pose': pred_info}
        return pred

    def load_model(self, pathnet_path, posenet_path,
                   device=torch.device("cuda" if torch.cuda.is_available() else "cpu")):
        self.pathnet.load_state_dict(torch.load(pathnet_path, map_location=device))
        self.posenet.load_state_dict(torch.load(posenet_path, map_location=device))

    def save_model(self, pathnet_path, posenet_path):
        torch.save(self.pathnet.state_dict(), pathnet_path)
        torch.save(self.posenet.state_dict(), posenet_path)
