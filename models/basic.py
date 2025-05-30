import torch
import torch.nn.functional as F
from torch import nn


class Basic_MLP(torch.nn.Module):

    def __init__(self, cfg):
        super(Basic_MLP, self).__init__()
        self.n_hist = cfg['dataset_specs']['n_hist']
        self.n_pred = cfg['dataset_specs']['n_pred']
        self.n_joints = cfg['dataset_specs']['n_joints']
        self.n_feats = cfg['model_specs']['n_feats']
        self.fc1 = torch.nn.Linear(self.n_hist * self.n_joints * 3, self.n_feats)  # 5*5 from image dimension
        self.fc2 = torch.nn.Linear(self.n_feats, self.n_feats * 2)
        self.fc3 = nn.Linear(self.n_feats * 2, self.n_feats)
        self.fc4 = torch.nn.Linear(self.n_feats, self.n_pred * self.n_joints * 3)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def forward(self, poses_inp):
        x = poses_inp['pose']['pose'].to(self.device)
        bs = x.shape[0]
        x = x.reshape(bs, -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        x = x.reshape(bs, -1, self.n_joints, 3)

        pred = {'pose': x}
        return pred
