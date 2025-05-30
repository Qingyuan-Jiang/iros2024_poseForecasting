#!/bin/bash -l
#SBATCH --time=6:00:00
#SBATCH --mem=20g
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:a100:1
#SBATCH --mail-type=ALL
#SBATCH --mail-user=jian0345@umn.edu
#SBATCH -p a100-4

module load conda cuda/11.2 cudnn/8.2.0 gcc

conda activate venv_pf
# source /home/isleri/jian0345/venv/venv_pf3/bin/activate

cd /home/isleri/jian0345/projects/humanPosePrediction

python train.py --cfg gta_Pose_VIT --train_pathnet --start_epoch 0 --epoch 1200 --batch_size 256 --lr 0.001 --exp 1109
python train.py --cfg gta_Pose_VIT --train_posenet --start_epoch 1200 --epoch 1200 --batch_size 256 --lr 0.00001 --exp 1109

conda deactivate
