### 图图、图文
```bash
传统目标检测：
    分类头-输出分类分数
    工作流程：特征图 -> 分类头 -> softmax -> 类别概率
    特点：类别固定，需预定义类别数量
开放词汇目标检测/开集OD 图文多模态：
eg.CLIP：视觉区域 - 文本语义的对齐
    分类头-输出区域特征向量
    工作流程：区域特征向量<->Text Encoder向量 -> 余弦相似度 -> 类别概率
    特点：通过相似度打分实现 开放类别识别
## 顶刊顶会的方向
    强调开集检测能力(Open-Vocabulary)
    依赖大规模视觉-语言预训练模型 算力要求高的！
    需大规模图文/检测/grounding数据
    在COCO、LVIS等数据集
    评估base类/ novel类/ generalized setting
## 我们则定位为
利用"多模态"概念，用文本信息增强目标检测性能 -> 类似图图多模态利用不同模态图像信息增强检测
定位:
    Semantic Aware Closed-Vocab Detection
    Text-Enhanced Object Detection
    Language-Guided Closed- Set Object Detection
专注于利用文本语义先验提升闭集检测性能

# 现有开放词汇路线：YOLO-World /YOLOE /GroundingDINO
    目标:检测任意类别，尽可能的检测提到的类
    核心:"泛化”能力，强调Zero-shot
    工程重心: prompt工程+大规模图文对齐
    局限: 泛化强，但闭集精度未必高，对于大部分人所从事的工作来说，真的需要所谓的泛化和Zero-shot
# 图文增强闭集路线：YOLOVO
    目标: 把固定类别做得更准，视觉能力更强大
    核心: "增强"能力，强调作用表现
    工程重心: vision一text一vision 双向交互闭环的底层重构
    优势: 闭集精度做深做强，同时保留一定开放能力，也可以做泛化更加符合大部分的工作场景的需要

提示词丰富的层次框架,例如：
L1基础类别 : 
    vehicle
L2颜色、纹理、形状: 
    a rectangular vehicle with metallic surface
L3尺度、空间关系、数量特征 : 
    a small rectangular vehicle, much smaller than buildings, often appearing in rows
L4场景上下文、语义关系： 
    a small vehicle parked in a parking lot or driving on a road, viewedfrom above
L5成像特性专业描述 ：
    a tiny top-down view of a vehicle in high-resolution satellite imagery,appearing as a small rectangular object with a distinct shadow, oftenclustered in parking areas or aligned along road edges

类别内细粒度拆分

漱活对齐能力：更充分激活多模态模型的跨模态对齐能力
注入领域知识：将领域先验知识以自然语言形式注入模型
无需修改结构：在不修改模型结构的前提下提升检测精度
判别性文本错点：为闭集检测提供更具判别性的文本锚点

------

# CVPR2026 YOLO-Master
～问题：网络结构由人拍板，而非由数据决定！（不同数据集适合不同模块，可能尽管都是 全局特征提取模块）
假设两张图像尺寸均为 640×640，传统 YOLO 对它们执行的卷积运算量通常是相同的。这样可能导致两个问题：
    对于简单图像，计算资源存在浪费。
    对于复杂图像，有限的特征提取能力可能不足。

～解决：异构混合专家 + 专家剪枝闭环：网络结构由数据投票
YOLO-Master 的核心思路就是将静态密集计算（Static Dense Computation）转换为输入条件驱动的自适应计算（Instance-conditional Adaptive Computation）。
也就是说，让网络根据输入特征决定使用哪些计算模块，而不是所有输入都走完全相同的路径。
    论文提出了 ES-MoE（Efficient Sparse Mixture-of-Experts，高效稀疏混合专家）模块，通过轻量级动态路由和专家分工，实现按需分配计算资源。

用途：可以通过热图来解释多模态的贡献度

传统 YOLO 主要研究如何设计一个更强的特征提取网络，而 YOLO-Master 进一步研究如何让模型根据输入特征，主动选择更合适的特征提取网络。
从固定计算到条件计算，从统一特征提取到专家特化，这正是混合专家机制在目标检测领域的研究价值所在。
```
![Alt text](./image/yolo-master.png)
![Alt text](./image/baseldlc.png)

```bash
python selfcheck.py
# check passed
tri 三模态
1.单模态的混合专家改进（neck\head
2.单模态 -> lora多模态微调(可生成信模态) fusion\moe_fusuion
lora 新的训练方法，
几个模态几个检测
```

![Alt text](./image/e-m-r.png)
```bash
门控与路由的含义非常接近，在很多论文中甚至会被混用，但从功能上可以这样区分：
    # 门控负责评分，路由负责选择，专家负责计算，混合专家负责将它们组织起来。
1. 专家（Expert）：具体干活的子网络
专家本质上就是一个具有独立可学习参数的神经网络模块。
    `在大语言模型中，专家通常是 FFN（前馈神经网络）；
    `在 YOLO-Master 论文中，专家主要由不同卷积核尺寸的深度可分离卷积构成。
        假设我们构建四个专家：
        专家 假设的网络结构 潜在的特征提取倾向
        Expert 1 3×3 DWConv  边缘、纹理、局部细节
        Expert 2 5×5 DWConv  局部结构与邻域关系
        Expert 3 7×7 DWConv 更大范围的上下文
        Expert 4 9×9 DWConv 更广范围的空间信息
    这里需要注意：上述专家职责是为了便于理解而设置的示例，并不是论文人为规定的专家分工，也不是对官方源码中四个专家配置的逐一复现。
专家的实际专长主要通过端到端训练形成，这种现象称为 Expert Specialization（专家特化）。
并不是说 Expert 1 只检测小目标，Expert 2 只检测汽车，而是不同专家逐渐学习到具有互补性的特征变换能力。
```
![Alt text](./image/expert.png)

```bash
2. 门控（Gating）：判断谁更适合处理当前输入
门控网络接收特征图，输出每个专家的分数。
    可以理解为一种输入相关的、可学习的软开关，它不一定只有打开和关闭两种状态，还可以控制专家输出的贡献程度。
```
![Alt text](./image/gate.png)
![Alt text](./image/gate-weight.png)

```bash
3. 路由（Routing）：决定实际走哪条计算路径
门控已经给出了四个专家的权重，但是不是所有专家都要执行计算呢？不一定。
    假设采用 Top-2 路由，即只选择权重最大的两个专家。
```
![Alt text](./image/routing.png)

```bash
4. 混合专家（MoE）：多个专家组成的条件计算系统
    MoE 的动态性主要体现在：
    同一个网络、同一组训练好的参数，在面对不同输入时，可以激活不同的子网络组合。
    动态路由并不意味着模型在推理时动态修改卷积核参数，而是动态选择已有的、训练好的参数。
    还有一个非常重要的区别：
        固定 Top-2 路由下，简单图像和复杂图像都是选择两个专家，只是专家组合及贡献权重可能不同。
        如果想实现简单图像选择一个专家、复杂图像选择三个专家，还需要引入 Adaptive Top-K 等额外机制，不能直接把固定 Top-K 理解为动态专家数量。

负载均衡不等于每张图像都必须平均使用所有专家。 它关注的是一批输入或整体训练过程中的利用情况。单张图像依然可以采用稀疏路由。

区别于注意力机制：
    SE、CBAM、Attention 和 MoE 都会涉及权重计算，那么它们有什么本质区别？
    注意力主要解决“应该关注什么”，稀疏混合专家主要解决“应该调用什么网络来处理”。
    注意力与门控并不是完全互斥的概念。MoE 的门控本身也可以借鉴注意力机制来进行专家评分。
```
![Alt text](./image/moe.png)
![Alt text](./image/attention-moe.png)

```bash

```