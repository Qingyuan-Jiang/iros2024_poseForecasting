#!/bin/bash

source ~/venv/venv_pf/bin/activate
python train.py --cfg real_Path_GRU --train_pathnet --start_epoch 0 --epoch 1200 --batch_size 128 --lr 0.001 --exp 1013
python train.py --cfg real_Path_GRU --train_posenet --start_epoch 1200 --epoch 1200 --batch_size 128 --lr 0.000001 --exp 1013

#python train.py --cfg gta_Path_GRU --train_pathnet --start_epoch 0 --epoch 600 --batch_size 128
#python train.py --cfg gta_Path_GRU --train_posenet --start_epoch 600 --epoch 600 --batch_size 128

#python train.py --cfg gta_Path_MLP --train_pathnet --train_posenet --start_epoch 0 --epoch 600
#python train.py --cfg gta_Path_MLP --train_posenet --start_epoch 600 --epoch 600
