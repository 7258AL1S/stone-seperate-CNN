# 训练记录
--------------------------------------------------------------------------------------
由于每轮训练都会测试一遍acc，最终仅采用acc最高的一组参数，故可忽略对于训练数据的过拟合。

**第一次训练** 未启用ColerJitter，启用RandomResizedCrop，下限较高
```python
T.Compose([
    T.RandomResizedCrop(224, scale=(0.9, 1.0)),   # ①
    T.RandomHorizontalFlip(),                      # ②
    #T.ColorJitter(0.2, 0.2, 0.2, 0.1),            # ③
    T.ToTensor(),                                  # ④
])
```
测试acc达0.88。总轮数40轮，最高acc来自第29轮，后期出现过拟合

**第二次训练** ColerJitter和RandomResizedCrop均启用，参数较为激进：
```python
T.Compose([
    T.RandomResizedCrop(224, scale=(0.8, 1.0)),   # ①
    T.RandomHorizontalFlip(),                      # ②
    T.ColorJitter(0.2, 0.2, 0.2, 0.1),            # ③
    T.ToTensor(),                                  # ④
])
```
测试acc反而有所下降，达0.85。总轮数50轮，观察到acc上升显著减缓，最高acc来自40多轮
推测：1、数据增强幅度大，学习难度大  2、数据量不大，有一定随机性

**第三次训练** 采用更为保守的ColerJitter和RandomResizedCrop参数：
```python
T.Compose([
    T.RandomResizedCrop(224, scale=(0.9, 1.0)),   # ①
    T.RandomHorizontalFlip(),                      # ②
    T.ColorJitter(0.1, 0.1, 0.1, 0.05),            # ③
    T.ToTensor(),                                  # ④
])
```
观察到训练耗时下降，acc上升变快。总训练轮数60acc为0.84.



用同一测试集对三次训练进行测试，得到acc分别为0.8670,0.8460,0.8474.
猜想：colorjitter对优化模型准确度没有帮助

**第四次训练** 关闭ColerJitter和RandomResizedCrop，仅保留水平翻转：
```python
T.Compose([
    T.RandomResizedCrop(224, scale=(1.0, 1.0)),   # ①
    T.RandomHorizontalFlip(),                      # ②
    #T.ColorJitter(0.1, 0.1, 0.1, 0.05),            # ③
    T.ToTensor(),                                  # ④
])
```
由于数据增强简化，本次模型训练速度显著下降（可达原来的八分之一左右）
训练60次，本次acc为0.8775，出乎意料。
用同一测试集测试前边几次的模型，分别为: 0.8670,0.8370,0.8382
初步结论：ColorJitter 和 RandomResizedCrop对宝石分类任务有害
原因：1、宝石分类高度依赖颜色判断，颜色的抖动会导致判断失误

**第五次训练** 关闭ColerJitter和RandomResizedCrop，仅保留水平翻转（与第四次完全一致）：/////////////未进行/////////////////////////////
```python
T.Compose([
    T.RandomResizedCrop(224, scale=(1.0, 1.0)),   # ①
    T.RandomHorizontalFlip(),                      # ②
    #T.ColorJitter(0.1, 0.1, 0.1, 0.05),            # ③
    T.ToTensor(),                                  # ④
])
```


TestLog.md的数据显示对于随机测试集，第四次训练的模型的acc依旧领先。


**结论：**
    **1、优化CNN架构对于宝石分类任务来说提升显著**
    **2、ColorJitter 和 RandomResizedCrop数据增强对宝石分类任务提升不明显，甚至会有负面作用**
   
