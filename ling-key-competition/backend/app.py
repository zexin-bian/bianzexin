from flask import Flask, jsonify, request
from flask_cors import CORS
import hashlib
import time
import random


def create_app() -> Flask:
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
        return jsonify({"status": "ok"}), 200

    @app.route("/api/evaluate-risk", methods=["POST"]) 
    def evaluate_risk():
        if not request.is_json:
            return jsonify({"error": "Request must be application/json"}), 400

        data = request.get_json(silent=True) or {}

        # 风险评估算法
        login_attempts = int(data.get("login_attempts", 0))
        failed_attempts = int(data.get("failed_attempts", 0))
        ip_reputation = float(data.get("ip_reputation", 0.5))  # 0 (bad) - 1 (good)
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
        if mouse_velocity > 100:  # 鼠标移动过快
            score += 15.0
        if keystroke_rhythm < 50:  # 击键节奏异常
            score += 10.0
        if session_duration < 1000:  # 会话时间过短
            score += 20.0

        score = max(0.0, min(score, 100.0))
        
        # 确定验证等级
        if score <= 30:
            verification_level = "seamless"  # 无感验证
        elif score <= 70:
            verification_level = "graphical"  # 图形验证
        else:
            verification_level = "captcha"  # 验证码验证

        return jsonify({
            "risk_score": round(score, 2),
            "verification_level": verification_level,
            "inputs": data,
        }), 200

    @app.route("/api/login", methods=["POST"])
    def login():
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
        # 生成4位数字验证码
        code = str(random.randint(1000, 9999))
        return jsonify({
            "code": code,
            "expires_in": 300  # 5分钟过期
        }), 200

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)


