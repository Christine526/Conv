### Train

```bash
python main.py -task train -model_task lle -device cuda
```

### Convert
需要在yaml中配置deploy_folder: /home/zhouzhiyan-uestc/workspace/Conv/experiments/2025-08-11 17-16-40 train_lle/models
注意使用时在utils中调用的WConv2dPlus和上述文件夹训练时使用的WConv2dPlus的增强开关需保持一致，且deploy设置为False，且yaml中的pretrained设置为false
```bash
python main.py -task convert -model_task lle -device cuda
```

### Test
需要在yaml中配置pretrained: /home/zhouzhiyan-uestc/workspace/Conv/experiments/2025-08-11 17-16-40 train_lle/models/model_best_deploy.pkl
注意使用时在utils中调用的WConv2dPlus和上述文件夹训练时使用的WConv2dPlus的增强开关需保持一致，且deploy设置为True
```bash
python main.py -task test -model_task lle -device cuda
```

### Demo
```bash
python main.py -task demo -model_task lle/isp -device cuda
```