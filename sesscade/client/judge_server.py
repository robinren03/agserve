from flask import Flask, request, jsonify
import torch

# 假设 serial_judger.py 文件在同一目录下
from serial_judger import SerialJudger

# 初始化 Flask 应用
app = Flask(__name__)

# 初始化模型
device = "cuda" if torch.cuda.is_available() else "cpu"
judger = SerialJudger(
        qhj_path="<q-judge model path>",
        rqj_path="<r-judge model path>",
        rrp_path="<r-predictor model path>",
        bert_path="bert-base-uncased",
        device="cuda"
)

# 定义 QHJ 模型的 API 路由
@app.route('/qhj', methods=['POST'])
def qhj_predict():
    data = request.json
    prompt = data['prompt']
    result = judger.qhj(prompt)
    return jsonify({'result': result})

# 定义 RRP 模型的 API 路由
@app.route('/rrp', methods=['POST'])
def rrp_predict():
    data = request.json
    prompt = data['prompt']
    token_per_round = data['token_per_round']
    result, gpu_resource = judger.rrp(prompt, token_per_round)
    return jsonify({'result': result, 'gpu_resource': gpu_resource})

# 定义 RQJ 模型的 API 路由
@app.route('/rqj', methods=['POST'])
def rqj_predict():
    data = request.json
    prompt = data['prompt']
    model_info = data['model_info']
    question = data['question']
    result = judger.rqj(prompt, model_info, question)
    return jsonify({'result': result})

# 运行 Flask 应用
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=3000)
