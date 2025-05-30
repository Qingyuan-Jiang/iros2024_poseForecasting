# humanPosePrediction

This repo contains the code for the Human Pose Forecast
paper [overleaf link](https://www.overleaf.com/project/64d1dffe8706a4c0d7ebac1c).

More documentation
slide: [link](https://docs.google.com/presentation/d/1XTxL-u39fu0WNJi36Z74OqHeSe1lcrcDUB2tuuaOjb0/edit?pli=1#slide=id.g256736044eb_1_24)

## Setup

Once you have cloned the repo, download the data
from [here](https://drive.google.com/drive/folders/1ped6jvGrmi7C5Ywc3P7ujWdHYs1AxML9) and place it in the `data` folder.
To start with, choose FPS-5 version and select any one of the folders. It is recommended to
use `2020-06-09-17-14-03.zip` to start with.

### Preprocess

Run `python process_gta_dataset.py` to preprocess the data. This will create a folder `pf_preprocessed` inside
the `data` folder.

The data folder should look like this:

```
humanPosePrediction
├── data
│   ├── GTA-IM-Dataset
│   │   ├── 2020-06-03-13-31-46
│   │   │   ├── 0000.jpg
│   ├── pf_preprocessed
│   │   ├── 2020-06-03-13-31-46_r001_sf0.npz
├── datasets
├── results
```

## Training

Simply run `python train.py` to start training.

### Training with more networks.

1. To add more models, add scripts in the `models` folder. Either create a new file or add to any exists scripts. Then,
   add the model name to the `models/motion_pred.py` file in the `get_model` function.

2. Meanwhile, add the configuration file in the `cfg` folder. All dataset and model related hyper-params are saved in
   the config file. Remember to correctly name the model in the `model_name` field.

3. Run `python train.py --cfg <config_file_name>` to start training.

## Evaluation

Run `python eval.py` to visualize the results.

## Reference.

This repo take reference from the Mao et al. open source code [link](https://github.com/wei-mao-2019/ContAwareMotionPred)
