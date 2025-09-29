"""
生物行为风险评分大模型系统
基于Hugging Face Transformers实现，用于分析用户登录行为并输出风险分数
"""

import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModel, 
    TrainingArguments, 
    Trainer,
    AutoConfig
)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import logging
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class BehaviorFeatures:
    """生物行为特征数据类"""
    mouse_velocity: float = 0.0
    mouse_acceleration: float = 0.0
    click_intervals: List[float] = None
    keystroke_intervals: List[float] = None
    typing_rhythm: float = 0.0
    session_duration: float = 0.0
    mouse_path_length: float = 0.0
    mouse_curvature: float = 0.0
    pause_duration: List[float] = None
    input_errors: int = 0
    
    def __post_init__(self):
        if self.click_intervals is None:
            self.click_intervals = []
        if self.keystroke_intervals is None:
            self.keystroke_intervals = []
        if self.pause_duration is None:
            self.pause_duration = []

class BehaviorDataset(Dataset):
    """生物行为数据集类"""
    
    def __init__(self, features: List[BehaviorFeatures], labels: List[int]):
        self.features = features
        self.labels = labels
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        feature = self.features[idx]
        # 将特征转换为张量
        feature_vector = self._extract_feature_vector(feature)
        return {
            'input_ids': torch.tensor(feature_vector, dtype=torch.float32),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }
    
    def _extract_feature_vector(self, feature: BehaviorFeatures) -> List[float]:
        """提取特征向量"""
        vector = [
            feature.mouse_velocity,
            feature.mouse_acceleration,
            feature.typing_rhythm,
            feature.session_duration,
            feature.mouse_path_length,
            feature.mouse_curvature,
            feature.input_errors,
            np.mean(feature.click_intervals) if feature.click_intervals else 0.0,
            np.std(feature.click_intervals) if feature.click_intervals else 0.0,
            np.mean(feature.keystroke_intervals) if feature.keystroke_intervals else 0.0,
            np.std(feature.keystroke_intervals) if feature.keystroke_intervals else 0.0,
            np.mean(feature.pause_duration) if feature.pause_duration else 0.0,
            np.std(feature.pause_duration) if feature.pause_duration else 0.0,
        ]
        return vector

class BehaviorRiskModel(nn.Module):
    """生物行为风险评分模型"""
    
    def __init__(self, input_dim: int = 13, hidden_dim: int = 128, num_classes: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        
        # 特征提取层
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 风险评分层
        self.risk_classifier = nn.Sequential(
            nn.Linear(hidden_dim // 4, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )
        
        # 回归层（用于输出0-100的风险分数）
        self.risk_regressor = nn.Sequential(
            nn.Linear(hidden_dim // 4, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()  # 输出0-1，然后乘以100
        )
    
    def forward(self, input_ids):
        # 特征提取
        features = self.feature_extractor(input_ids)
        
        # 分类输出（用于训练）
        classification_logits = self.risk_classifier(features)
        
        # 回归输出（风险分数）
        risk_score = self.risk_regressor(features) * 100
        
        return {
            'logits': classification_logits,
            'risk_score': risk_score
        }

class BehaviorDataProcessor:
    """生物行为数据处理器"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def extract_features_from_mouse_data(self, mouse_movements: List[Dict]) -> Dict[str, float]:
        """从鼠标移动数据中提取特征"""
        if not mouse_movements or len(mouse_movements) < 2:
            return {
                'velocity': 0.0,
                'acceleration': 0.0,
                'path_length': 0.0,
                'curvature': 0.0
            }
        
        # 计算速度
        velocities = []
        for i in range(1, len(mouse_movements)):
            prev = mouse_movements[i-1]
            curr = mouse_movements[i]
            dt = curr['timestamp'] - prev['timestamp']
            if dt > 0:
                dx = curr['x'] - prev['x']
                dy = curr['y'] - prev['y']
                velocity = np.sqrt(dx*dx + dy*dy) / dt
                velocities.append(velocity)
        
        # 计算加速度
        accelerations = []
        for i in range(1, len(velocities)):
            dt = mouse_movements[i+1]['timestamp'] - mouse_movements[i]['timestamp']
            if dt > 0:
                acceleration = abs(velocities[i] - velocities[i-1]) / dt
                accelerations.append(acceleration)
        
        # 计算路径长度
        path_length = 0.0
        for i in range(1, len(mouse_movements)):
            prev = mouse_movements[i-1]
            curr = mouse_movements[i]
            dx = curr['x'] - prev['x']
            dy = curr['y'] - prev['y']
            path_length += np.sqrt(dx*dx + dy*dy)
        
        # 计算曲率（路径的弯曲程度）
        curvature = 0.0
        if len(mouse_movements) >= 3:
            for i in range(1, len(mouse_movements)-1):
                p1 = mouse_movements[i-1]
                p2 = mouse_movements[i]
                p3 = mouse_movements[i+1]
                
                # 计算角度变化
                v1 = np.array([p2['x'] - p1['x'], p2['y'] - p1['y']])
                v2 = np.array([p3['x'] - p2['x'], p3['y'] - p2['y']])
                
                if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
                    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                    cos_angle = np.clip(cos_angle, -1, 1)
                    angle = np.arccos(cos_angle)
                    curvature += angle
        
        return {
            'velocity': np.mean(velocities) if velocities else 0.0,
            'acceleration': np.mean(accelerations) if accelerations else 0.0,
            'path_length': path_length,
            'curvature': curvature / max(1, len(mouse_movements)-2)
        }
    
    def extract_features_from_keystroke_data(self, keystrokes: List[Dict]) -> Dict[str, float]:
        """从击键数据中提取特征"""
        if not keystrokes or len(keystrokes) < 2:
            return {
                'intervals': [],
                'rhythm': 0.0,
                'errors': 0
            }
        
        intervals = []
        errors = 0
        
        for i in range(1, len(keystrokes)):
            prev = keystrokes[i-1]
            curr = keystrokes[i]
            interval = curr['timestamp'] - prev['timestamp']
            intervals.append(interval)
            
            # 检测错误（如退格键）
            if curr.get('key') == 'Backspace':
                errors += 1
        
        # 计算击键节奏（每分钟击键数）
        if intervals:
            total_time = sum(intervals)
            rhythm = (len(keystrokes) - 1) / (total_time / 1000) * 60 if total_time > 0 else 0
        else:
            rhythm = 0.0
        
        return {
            'intervals': intervals,
            'rhythm': rhythm,
            'errors': errors
        }
    
    def process_behavior_data(self, behavior_data: Dict) -> BehaviorFeatures:
        """处理完整的生物行为数据"""
        mouse_data = behavior_data.get('mouse_movements', [])
        keystroke_data = behavior_data.get('keystrokes', [])
        
        # 提取鼠标特征
        mouse_features = self.extract_features_from_mouse_data(mouse_data)
        
        # 提取击键特征
        keystroke_features = self.extract_features_from_keystroke_data(keystroke_data)
        
        # 计算会话持续时间
        session_duration = 0.0
        if mouse_data:
            session_duration = mouse_data[-1]['timestamp'] - mouse_data[0]['timestamp']
        elif keystroke_data:
            session_duration = keystroke_data[-1]['timestamp'] - keystroke_data[0]['timestamp']
        
        # 计算点击间隔
        click_intervals = []
        clicks = [m for m in mouse_data if m.get('type') == 'click']
        for i in range(1, len(clicks)):
            interval = clicks[i]['timestamp'] - clicks[i-1]['timestamp']
            click_intervals.append(interval)
        
        # 计算暂停时间
        pause_duration = []
        all_events = sorted(mouse_data + keystroke_data, key=lambda x: x['timestamp'])
        for i in range(1, len(all_events)):
            pause = all_events[i]['timestamp'] - all_events[i-1]['timestamp']
            if pause > 1000:  # 超过1秒的暂停
                pause_duration.append(pause)
        
        return BehaviorFeatures(
            mouse_velocity=mouse_features['velocity'],
            mouse_acceleration=mouse_features['acceleration'],
            click_intervals=click_intervals,
            keystroke_intervals=keystroke_features['intervals'],
            typing_rhythm=keystroke_features['rhythm'],
            session_duration=session_duration,
            mouse_path_length=mouse_features['path_length'],
            mouse_curvature=mouse_features['curvature'],
            pause_duration=pause_duration,
            input_errors=keystroke_features['errors']
        )
    
    def load_training_data(self, ai_attack_file: str, human_behavior_file: str) -> Tuple[List[BehaviorFeatures], List[int]]:
        """加载训练数据"""
        logger.info("开始加载训练数据...")
        
        features = []
        labels = []
        
        # 加载AI攻击数据（标签为1，表示高风险）
        try:
            with open(ai_attack_file, 'r', encoding='utf-8') as f:
                ai_data = json.load(f)
            
            attack_records = ai_data.get('attack_records', [])
            logger.info(f"加载了 {len(attack_records)} 条AI攻击记录")
            
            for record in attack_records[:100]:  # 限制数量以加快训练
                behavior_data = record.get('behavior_data', {})
                feature = self.process_behavior_data(behavior_data)
                features.append(feature)
                labels.append(1)  # AI攻击标记为高风险
                
        except Exception as e:
            logger.error(f"加载AI攻击数据失败: {e}")
        
        # 加载真人行为数据（标签为0，表示低风险）
        try:
            with open(human_behavior_file, 'r', encoding='utf-8') as f:
                human_data = json.load(f)
            
            sessions = human_data.get('sessions', [])
            logger.info(f"加载了 {len(sessions)} 条真人行为记录")
            
            for session in sessions[:100]:  # 限制数量以加快训练
                # 转换数据格式以匹配AI攻击数据格式
                behavior_data = {
                    'mouse_movements': session.get('mouseMovements', []),
                    'keystrokes': session.get('keystrokes', [])
                }
                feature = self.process_behavior_data(behavior_data)
                features.append(feature)
                labels.append(0)  # 真人行为标记为低风险
                
        except Exception as e:
            logger.error(f"加载真人行为数据失败: {e}")
        
        logger.info(f"总共加载了 {len(features)} 条训练样本")
        return features, labels

class BehaviorRiskTrainer:
    """生物行为风险模型训练器"""
    
    def __init__(self, model_path: str = "./behavior_risk_model"):
        self.model_path = model_path
        self.model = None
        self.processor = BehaviorDataProcessor()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"使用设备: {self.device}")
    
    def train_model(self, ai_attack_file: str, human_behavior_file: str):
        """训练模型"""
        logger.info("开始训练生物行为风险评分模型...")
        
        # 加载数据
        features, labels = self.processor.load_training_data(ai_attack_file, human_behavior_file)
        
        if len(features) == 0:
            logger.error("没有加载到训练数据")
            return
        
        # 创建数据集
        dataset = BehaviorDataset(features, labels)
        
        # 分割训练集和验证集
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
        
        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
        
        # 创建模型
        self.model = BehaviorRiskModel().to(self.device)
        
        # 定义损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        
        # 训练循环
        num_epochs = 50
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0.0
            
            for batch in train_loader:
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(input_ids)
                loss = criterion(outputs['logits'], labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # 验证阶段
            self.model.eval()
            val_loss = 0.0
            val_predictions = []
            val_labels = []
            
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(self.device)
                    labels = batch['labels'].to(self.device)
                    
                    outputs = self.model(input_ids)
                    loss = criterion(outputs['logits'], labels)
                    val_loss += loss.item()
                    
                    predictions = torch.argmax(outputs['logits'], dim=1)
                    val_predictions.extend(predictions.cpu().numpy())
                    val_labels.extend(labels.cpu().numpy())
            
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            
            # 计算准确率
            accuracy = accuracy_score(val_labels, val_predictions)
            
            logger.info(f"Epoch {epoch+1}/{num_epochs}: "
                       f"Train Loss: {train_loss:.4f}, "
                       f"Val Loss: {val_loss:.4f}, "
                       f"Val Accuracy: {accuracy:.4f}")
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_model()
        
        logger.info("模型训练完成")
    
    def save_model(self):
        """保存模型"""
        if self.model is not None:
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'model_config': {
                    'input_dim': 13,
                    'hidden_dim': 128,
                    'num_classes': 2
                }
            }, f"{self.model_path}.pth")
            logger.info(f"模型已保存到 {self.model_path}.pth")
    
    def load_model(self):
        """加载模型"""
        try:
            checkpoint = torch.load(f"{self.model_path}.pth", map_location=self.device)
            config = checkpoint['model_config']
            
            self.model = BehaviorRiskModel(
                input_dim=config['input_dim'],
                hidden_dim=config['hidden_dim'],
                num_classes=config['num_classes']
            ).to(self.device)
            
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            
            logger.info("模型加载成功")
            return True
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            return False
    
    def predict_risk_score(self, behavior_data: Dict) -> Dict[str, Any]:
        """预测风险分数"""
        if self.model is None:
            if not self.load_model():
                return {"error": "模型未加载"}
        
        try:
            # 处理输入数据
            feature = self.processor.process_behavior_data(behavior_data)
            
            # 创建数据集
            dataset = BehaviorDataset([feature], [0])  # 标签不重要，只是用于数据格式
            dataloader = DataLoader(dataset, batch_size=1, shuffle=False)
            
            # 预测
            self.model.eval()
            with torch.no_grad():
                for batch in dataloader:
                    input_ids = batch['input_ids'].to(self.device)
                    outputs = self.model(input_ids)
                    
                    risk_score = outputs['risk_score'].item()
                    logits = outputs['logits']
                    probabilities = torch.softmax(logits, dim=1)
                    
                    # 获取预测类别和置信度
                    predicted_class = torch.argmax(logits, dim=1).item()
                    confidence = torch.max(probabilities, dim=1)[0].item()
                    
                    return {
                        "risk_score": round(risk_score, 2),
                        "predicted_class": "高风险" if predicted_class == 1 else "低风险",
                        "confidence": round(confidence * 100, 2),
                        "verification_level": self._get_verification_level(risk_score),
                        "feature_analysis": {
                            "mouse_velocity": round(feature.mouse_velocity, 2),
                            "typing_rhythm": round(feature.typing_rhythm, 2),
                            "session_duration": round(feature.session_duration, 2),
                            "input_errors": feature.input_errors
                        }
                    }
        except Exception as e:
            logger.error(f"预测失败: {e}")
            return {"error": f"预测失败: {str(e)}"}
    
    def _get_verification_level(self, risk_score: float) -> str:
        """根据风险分数确定验证等级"""
        if risk_score <= 30:
            return "seamless"  # 无感验证
        elif risk_score <= 70:
            return "graphical"  # 图形验证
        else:
            return "captcha"  # 验证码验证

# 使用示例
if __name__ == "__main__":
    # 创建训练器
    trainer = BehaviorRiskTrainer()
    
    # 训练模型
    trainer.train_model(
        ai_attack_file="ai_attack_dataset_500.json",
        human_behavior_file="behavior_data_2025-09-29.json"
    )
    
    # 测试预测
    test_behavior_data = {
        "mouse_movements": [
            {"x": 100, "y": 100, "timestamp": 0},
            {"x": 200, "y": 200, "timestamp": 1000},
            {"x": 300, "y": 300, "timestamp": 2000}
        ],
        "keystrokes": [
            {"key": "a", "timestamp": 500},
            {"key": "b", "timestamp": 600},
            {"key": "c", "timestamp": 700}
        ]
    }
    
    result = trainer.predict_risk_score(test_behavior_data)
    print("预测结果:", json.dumps(result, ensure_ascii=False, indent=2))
