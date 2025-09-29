"""
简化版集成应用 - 不依赖深度学习库
用于演示双标准评分和三个验证强度等级
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import hashlib
import time
import random
import json
import logging
import math

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_simple_app() -> Flask:
    """创建简化版Flask应用"""
    app = Flask(__name__)
    CORS(app)

    # 模拟用户数据库
    users_db = {
        "admin": {"password": "admin123", "role": "admin"},
        "user": {"password": "user123", "role": "user"},
        "test": {"password": "test123", "role": "user"}
    }

    @app.route("/health", methods=["GET"]) 
    def health():
        return jsonify({
            "status": "ok",
            "behavior_model_loaded": True,
            "integrated_system": True,
            "version": "1.0.0"
        }), 200

    @app.route("/api/evaluate-risk", methods=["POST"]) 
    def evaluate_risk():
        """传统风险评估接口（保持向后兼容）"""
        if not request.is_json:
            return jsonify({"error": "Request must be application/json"}), 400

        data = request.get_json(silent=True) or {}

        # 传统风险评估算法
        login_attempts = int(data.get("login_attempts", 0))
        failed_attempts = int(data.get("failed_attempts", 0))
        ip_reputation = float(data.get("ip_reputation", 0.5))
        unusual_activity = bool(data.get("unusual_activity", False))
        mouse_velocity = float(data.get("mouse_velocity", 0))
        keystroke_rhythm = float(data.get("keystroke_rhythm", 0))
        session_duration = int(data.get("session_duration", 0))

        score = 0.0
        
        # 基础风险评分
        score += min(login_attempts, 20) * 1.0
        score += min(failed_attempts, 20) * 2.0
        score += (1.0 - max(0.0, min(ip_reputation, 1.0))) * 40.0
        
        # 行为异常检测
        if unusual_activity:
            score += 30.0
        if mouse_velocity > 100:
            score += 15.0
        if keystroke_rhythm < 50:
            score += 10.0
        if session_duration < 1000:
            score += 20.0

        score = max(0.0, min(score, 100.0))
        
        verification_level = _get_verification_level(score)

        return jsonify({
            "risk_score": round(score, 2),
            "verification_level": verification_level,
            "inputs": data,
            "evaluation_type": "traditional"
        }), 200

    @app.route("/api/evaluate-comprehensive-risk", methods=["POST"])
    def evaluate_comprehensive_risk():
        """综合风险评估接口 - 双标准评分"""
        try:
            if not request.is_json:
                return jsonify({"error": "请求必须是application/json格式"}), 400
            
            data = request.get_json(silent=True) or {}
            
            # 传统风险评估
            traditional_score = 0.0
            traditional_data = {
                "login_attempts": data.get("login_attempts", 0),
                "failed_attempts": data.get("failed_attempts", 0),
                "ip_reputation": data.get("ip_reputation", 0.5),
                "unusual_activity": data.get("unusual_activity", False),
                "mouse_velocity": data.get("mouse_velocity", 0),
                "keystroke_rhythm": data.get("keystroke_rhythm", 0),
                "session_duration": data.get("session_duration", 0)
            }
            
            # 计算传统风险分数
            login_attempts = int(traditional_data["login_attempts"])
            failed_attempts = int(traditional_data["failed_attempts"])
            ip_reputation = float(traditional_data["ip_reputation"])
            unusual_activity = bool(traditional_data["unusual_activity"])
            mouse_velocity = float(traditional_data["mouse_velocity"])
            keystroke_rhythm = float(traditional_data["keystroke_rhythm"])
            session_duration = int(traditional_data["session_duration"])
            
            traditional_score += min(login_attempts, 20) * 1.0
            traditional_score += min(failed_attempts, 20) * 2.0
            traditional_score += (1.0 - max(0.0, min(ip_reputation, 1.0))) * 40.0
            
            if unusual_activity:
                traditional_score += 30.0
            if mouse_velocity > 100:
                traditional_score += 15.0
            if keystroke_rhythm < 50:
                traditional_score += 10.0
            if session_duration < 1000:
                traditional_score += 20.0
            
            traditional_score = max(0.0, min(traditional_score, 100.0))
            
            # 生物行为风险评估
            behavior_score = 50.0  # 默认分数
            behavior_analysis = {}
            
            if 'behavior_data' in data and isinstance(data['behavior_data'], dict):
                behavior_data = data['behavior_data']
                behavior_score = _calculate_behavior_risk_score(behavior_data)
                behavior_analysis = _analyze_behavior_features(behavior_data)
            
            # 综合评分 - 加权平均
            # 传统评分权重40%，生物行为评分权重60%
            comprehensive_score = (traditional_score * 0.4 + behavior_score * 0.6)
            
            # 确定最终验证等级
            final_verification_level = _get_verification_level(comprehensive_score)
            
            return jsonify({
                "comprehensive_risk_score": round(comprehensive_score, 2),
                "traditional_risk_score": round(traditional_score, 2),
                "behavior_risk_score": round(behavior_score, 2),
                "verification_level": final_verification_level,
                "evaluation_type": "comprehensive",
                "model_status": {
                    "behavior_model_loaded": True,
                    "traditional_algorithm": "active"
                },
                "detailed_analysis": {
                    "traditional_analysis": traditional_data,
                    "behavior_analysis": behavior_analysis
                },
                "inputs": {
                    "has_behavior_data": 'behavior_data' in data,
                    "timestamp": data.get("timestamp", ""),
                    "user_id": data.get("user_id", "")
                }
            }), 200
            
        except Exception as e:
            logger.error(f"综合风险评估失败: {str(e)}")
            return jsonify({
                "error": f"综合风险评估失败: {str(e)}",
                "comprehensive_risk_score": 50.0,
                "verification_level": "graphical",
                "evaluation_type": "comprehensive"
            }), 500

    @app.route("/api/login", methods=["POST"])
    def login():
        """登录接口"""
        if not request.is_json:
            return jsonify({"error": "Request must be application/json"}), 400

        data = request.get_json(silent=True) or {}
        username = data.get("username", "").strip()
        password = data.get("password", "")
        verification_data = data.get("verification_data", {})

        # 验证用户名和密码
        if username not in users_db:
            return jsonify({"error": "用户名或密码错误"}), 401
        
        if users_db[username]["password"] != password:
            return jsonify({"error": "用户名或密码错误"}), 401

        # 验证验证数据
        verification_type = verification_data.get("type")
        if verification_type == "seamless":
            # 无感验证直接通过
            pass
        elif verification_type == "graphical":
            # 图形验证检查
            if not verification_data.get("completed"):
                return jsonify({"error": "图形验证未完成"}), 400
        elif verification_type == "captcha":
            # 验证码验证检查
            input_code = verification_data.get("code", "")
            expected_code = verification_data.get("expected_code", "")
            if input_code != expected_code:
                return jsonify({"error": "验证码错误"}), 400

        # 登录成功
        user_info = users_db[username]
        return jsonify({
            "success": True,
            "message": "登录成功",
            "user": {
                "username": username,
                "role": user_info["role"]
            },
            "token": hashlib.md5(f"{username}{time.time()}".encode()).hexdigest()
        }), 200

    @app.route("/api/generate-captcha", methods=["GET"])
    def generate_captcha():
        """生成验证码接口"""
        code = str(random.randint(1000, 9999))
        return jsonify({
            "code": code,
            "expires_in": 300
        }), 200

    return app

def _get_verification_level(risk_score: float) -> str:
    """根据风险分数确定验证等级 - 三个强度等级"""
    if risk_score <= 30:
        return "seamless"  # 第一级：无感验证（0-30分）
    elif risk_score <= 60:
        return "graphical"  # 第二级：图形验证（30-60分）
    else:
        return "captcha"  # 第三级：手机验证码（60-100分）

def _calculate_behavior_risk_score(behavior_data: dict) -> float:
    """计算生物行为风险分数"""
    score = 0.0
    
    # 分析鼠标移动数据
    mouse_movements = behavior_data.get('mouse_movements', [])
    if mouse_movements:
        # 计算鼠标移动速度
        velocities = []
        for i in range(1, len(mouse_movements)):
            prev = mouse_movements[i-1]
            curr = mouse_movements[i]
            dt = curr['timestamp'] - prev['timestamp']
            if dt > 0:
                dx = curr['x'] - prev['x']
                dy = curr['y'] - prev['y']
                velocity = math.sqrt(dx*dx + dy*dy) / dt
                velocities.append(velocity)
        
        if velocities:
            avg_velocity = sum(velocities) / len(velocities)
            # 速度过快或过慢都增加风险
            if avg_velocity > 10:  # 过快
                score += 20
            elif avg_velocity < 0.1:  # 过慢
                score += 15
    
    # 分析击键数据
    keystrokes = behavior_data.get('keystrokes', [])
    if keystrokes:
        # 计算击键间隔
        intervals = []
        for i in range(1, len(keystrokes)):
            interval = keystrokes[i]['timestamp'] - keystrokes[i-1]['timestamp']
            intervals.append(interval)
        
        if intervals:
            avg_interval = sum(intervals) / len(intervals)
            # 击键间隔过于规律或过于不规律都增加风险
            if avg_interval < 50:  # 击键过快
                score += 25
            elif avg_interval > 2000:  # 击键过慢
                score += 20
        
        # 检测错误输入
        errors = sum(1 for k in keystrokes if k.get('key') == 'Backspace')
        if errors > len(keystrokes) * 0.1:  # 错误率超过10%
            score += 15
    
    # 分析会话持续时间
    if mouse_movements and keystrokes:
        all_events = mouse_movements + keystrokes
        all_events.sort(key=lambda x: x['timestamp'])
        session_duration = all_events[-1]['timestamp'] - all_events[0]['timestamp']
        
        if session_duration < 1000:  # 会话过短
            score += 20
        elif session_duration > 300000:  # 会话过长（5分钟）
            score += 10
    
    # 分析点击模式
    clicks = [m for m in mouse_movements if m.get('type') == 'click']
    if len(clicks) > 10:  # 点击次数过多
        score += 10
    
    return min(score, 100.0)

def _analyze_behavior_features(behavior_data: dict) -> dict:
    """分析行为特征"""
    analysis = {
        "mouse_movements_count": len(behavior_data.get('mouse_movements', [])),
        "keystrokes_count": len(behavior_data.get('keystrokes', [])),
        "clicks_count": len([m for m in behavior_data.get('mouse_movements', []) if m.get('type') == 'click']),
        "errors_count": len([k for k in behavior_data.get('keystrokes', []) if k.get('key') == 'Backspace'])
    }
    
    # 计算会话持续时间
    mouse_movements = behavior_data.get('mouse_movements', [])
    keystrokes = behavior_data.get('keystrokes', [])
    
    if mouse_movements or keystrokes:
        all_events = mouse_movements + keystrokes
        all_events.sort(key=lambda x: x['timestamp'])
        analysis["session_duration_ms"] = all_events[-1]['timestamp'] - all_events[0]['timestamp']
    else:
        analysis["session_duration_ms"] = 0
    
    return analysis

# 创建应用实例
app = create_simple_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
