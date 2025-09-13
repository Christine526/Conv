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
(1)需要在yaml中配置pretrained: /home/zhouzhiyan-uestc/workspace/Conv/experiments/2025-08-11 17-16-40 train_lle/models/model_best_deploy.pkl
注意使用时在utils中调用的WConv2dPlus和上述文件夹训练时使用的WConv2dPlus的增强开关需保持一致，且deploy设置为True

(2)如果不经过Convert直接测试训练结果，即在yaml中配置pretrained: /home/zhouzhiyan-uestc/workspace/Conv/experiments/2025-08-11 17-16-40 train_lle/models/model_best.pkl
注意使用时在utils中调用的WConv2dPlus和上述文件夹训练时使用的WConv2dPlus的增强开关需保持一致，且deploy设置为False

两者的PNSR、SSIM、LPIPS1效果是一样的，但是DSRC-based得到的model_best.pkl会比经过convert之后的model_best_deploy.pkl的Param要大一点。另外每次运行得到的avg_infer_time都不一样，会有波动。
GMACs和GFLOPs即使使用model_best.pkl也会在计算前调用fuse方法，所以（1）和（2）的效果一样。

(3)对于baseline模型，注意utils中调用的Conv是经典卷积。经过convert之后的model_best_deploy.pkl测试得到的Param与baseline模型测试得到的结果一致，说明重参数化成功。
```bash
python main.py -task test -model_task lle -device cuda
```

### Demo
需要在yaml文件中配置demo_inp: /home/zhouzhiyan-uestc/workspace/Conv/datasets/lle/input
注意使用时在utils中调用的WConv2dPlus和上述文件夹训练时使用的WConv2dPlus的增强开关需保持一致，且deploy设置为False
```bash
python main.py -task demo -model_task lle -device cuda
```