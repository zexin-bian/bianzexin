# 生物行为风险评分大模型系统

## 概述

这是一个基于Hugging Face Transformers的生物行为风险评分系统，能够分析用户登录时的生物行为特征（鼠标移动、击键模式等），并输出0-100的风险分数。系统可以与传统的风险评估方法结合，提供双标准评分。

## 功能特点

- 🤖 **AI模型驱动**: 基于深度学习的行为分析
- 📊 **双标准评分**: 结合传统风险和生物行为风险
- 🎯 **精确识别**: 区分AI攻击和真人行为
- 🔄 **实时评估**: 毫秒级风险评分响应
- 🛡️ **多层验证**: 根据风险等级自动选择验证方式

## 系统架构

```
生物行为风险评分系统
├── behavior_risk_model.py      # 核心模型和训练代码
├── behavior_risk_api.py        # 独立API服务
├── integrated_app.py           # 集成版应用（推荐）
├── test_behavior_model.py      # 测试脚本
└── requirements_behavior_model.txt  # 依赖包
```

## 快速开始

### 1. 安装依赖

```bash
# 安装Python依赖
pip install -r requirements_behavior_model.txt
```

### 2. 启动系统

#### 方式一：使用启动脚本（推荐）
```bash
# Windows
start_behavior_model.bat

# Linux/Mac
chmod +x start_behavior_model.sh
./start_behavior_model.sh
```

#### 方式二：手动启动
```bash
# 训练模型（首次运行）
python behavior_risk_model.py

# 启动集成应用
python integrated_app.py
```

### 3. 测试系统

```bash
python test_behavior_model.py
```

## API接口

### 1. 健康检查
```http
GET /health
```

### 2. 传统风险评估
```http
POST /api/evaluate-risk
Content-Type: application/json

{
  "login_attempts": 5,
  "failed_attempts": 2,
  "ip_reputation": 0.3,
  "unusual_activity": true,
  "mouse_velocity": 150,
  "keystroke_rhythm": 30,
  "session_duration": 500
}
```

### 3. 生物行为风险评分
```http
POST /api/evaluate-behavior-risk
Content-Type: application/json

{
  "behavior_data": {
    "mouse_movements": [
      {"x": 100, "y": 100, "timestamp": 0},
      {"x": 200, "y": 200, "timestamp": 1000}
    ],
    "keystrokes": [
      {"key": "a", "timestamp": 500},
      {"key": "b", "timestamp": 600}
    ]
  },
  "user_id": "user123",
  "timestamp": "2025-01-01T00:00:00Z"
}
```

### 4. 综合风险评估（双标准）
```http
POST /api/evaluate-comprehensive-risk
Content-Type: application/json

{
  "login_attempts": 3,
  "failed_attempts": 1,
  "ip_reputation": 0.7,
  "unusual_activity": false,
  "mouse_velocity": 80,
  "keystroke_rhythm": 60,
  "session_duration": 2000,
  "behavior_data": {
    "mouse_movements": [...],
    "keystrokes": [...]
  }
}
```

## 响应格式

### 生物行为风险评分响应
```json
{
  "risk_score": 75.5,
  "predicted_class": "高风险",
  "confidence": 85.2,
  "verification_level": "captcha",
  "feature_analysis": {
    "mouse_velocity": 12.5,
    "typing_rhythm": 45.0,
    "session_duration": 1500.0,
    "input_errors": 2
  },
  "model_status": "ai_model",
  "evaluation_type": "behavior_analysis"
}
```

### 综合风险评估响应
```json
{
  "comprehensive_risk_score": 65.3,
  "traditional_risk_score": 45.0,
  "behavior_risk_score": 75.5,
  "verification_level": "graphical",
  "evaluation_type": "comprehensive",
  "model_status": {
    "behavior_model_loaded": true,
    "traditional_algorithm": "active"
  },
  "detailed_analysis": {
    "traditional_analysis": {...},
    "behavior_analysis": {...}
  }
}
```

## 风险等级说明

| 风险分数 | 验证等级 | 说明 |
|---------|---------|------|
| 0-30 | seamless | 无感验证，直接通过 |
| 31-70 | graphical | 图形验证，需要用户交互 |
| 71-100 | captcha | 验证码验证，最高安全级别 |

## 特征分析

### 鼠标行为特征
- **移动速度**: 检测异常快速的鼠标移动
- **移动路径**: 分析移动轨迹的规律性
- **加速度**: 检测非人类的移动模式
- **点击模式**: 分析点击间隔和位置

### 击键行为特征
- **击键节奏**: 分析击键间隔的规律性
- **错误率**: 统计退格键等错误输入
- **输入速度**: 检测异常快速的输入
- **暂停模式**: 分析输入过程中的暂停

## 模型训练

### 数据准备
系统使用两个数据集进行训练：
- `ai_attack_dataset_500.json`: AI攻击行为数据（高风险标签）
- `behavior_data_2025-09-29.json`: 真人行为数据（低风险标签）

### 训练过程
```python
from behavior_risk_model import BehaviorRiskTrainer

trainer = BehaviorRiskTrainer()
trainer.train_model(
    ai_attack_file="ai_attack_dataset_500.json",
    human_behavior_file="behavior_data_2025-09-29.json"
)
```

### 模型配置
- **输入维度**: 13个特征
- **隐藏层**: 128 -> 64 -> 32
- **输出**: 2分类 + 回归分数
- **优化器**: Adam (lr=0.001)
- **训练轮数**: 50 epochs

## 部署建议

### 生产环境
1. 使用GPU加速训练和推理
2. 配置模型缓存和预热
3. 设置监控和日志记录
4. 实现负载均衡

### 性能优化
- 模型量化减少内存占用
- 批量处理提高吞吐量
- 特征缓存减少重复计算
- 异步处理提高响应速度

## 故障排除

### 常见问题

1. **模型加载失败**
   - 检查模型文件是否存在
   - 确认PyTorch版本兼容性
   - 查看错误日志获取详细信息

2. **预测结果异常**
   - 验证输入数据格式
   - 检查特征提取逻辑
   - 确认模型训练质量

3. **性能问题**
   - 使用GPU加速
   - 调整批处理大小
   - 优化特征计算

### 调试模式
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 扩展开发

### 添加新特征
1. 在`BehaviorFeatures`类中添加新字段
2. 在`BehaviorDataProcessor`中实现特征提取
3. 更新模型输入维度
4. 重新训练模型

### 自定义模型
1. 继承`BehaviorRiskModel`类
2. 重写`forward`方法
3. 调整网络结构
4. 实现自定义损失函数

## 许可证

本项目采用MIT许可证，详见LICENSE文件。

## 贡献

欢迎提交Issue和Pull Request来改进这个项目。

## 联系方式

如有问题或建议，请通过以下方式联系：
- 提交GitHub Issue
- 发送邮件至项目维护者

---

**注意**: 这是一个演示系统，生产环境使用前请进行充分的安全测试和性能优化。
