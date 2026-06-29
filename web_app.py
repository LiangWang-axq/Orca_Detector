# -*- coding: utf-8 -*-
"""
水下目标声音分类识别系统 Web 控制台 - Flask 后端
提供 REST API + Web 界面
"""
import os
import sys
import json
import pickle
import subprocess
import threading
import time
import datetime
import uuid
import numpy as np

from flask import Flask, render_template, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

# Setup paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, 'results', 'uploads')
MAX_UPLOAD_BYTES = 32 * 1024 * 1024
os.makedirs(UPLOAD_DIR, exist_ok=True)
sys.path.insert(0, os.path.join(BASE_DIR, 'orca_detector'))
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_BYTES


def resolve_weight_profile(model_name, weight_profile=None):
    """Map a preset profile to the actual trained artifacts."""
    import orca_params

    profiles = getattr(orca_params, 'TRAINING_PROFILES', {})
    default_profile = getattr(orca_params, 'DEFAULT_WEIGHT_PRESET', 'fish_only')

    if weight_profile is None:
        selected_profile = default_profile
    else:
        selected_profile = weight_profile

    if selected_profile in profiles:
        profile = profiles[selected_profile]
        return {
            'weight_profile': selected_profile,
            'weight_label': profile.get('label', selected_profile),
            'weight_description': profile.get('description', ''),
            'weight_path': os.path.join(BASE_DIR, 'results', model_name, f'weights.best.{selected_profile}.hdf5'),
            'label_encoder_path': os.path.join(BASE_DIR, 'results', f'label_encoder_latest.{selected_profile}.p'),
            'report_path': None,
            'confusion_matrix_path': None,
        }

    presets = getattr(orca_params, 'INFERENCE_PROFILES', {})
    if selected_profile not in presets:
        raise ValueError('不支持的实验范围')

    preset = presets[selected_profile]
    return {
        'weight_profile': selected_profile,
        'weight_label': preset.get('label', selected_profile),
        'weight_description': preset.get('description', ''),
        'weight_path': preset.get('weights_path', os.path.join(BASE_DIR, 'results', model_name, 'weights.best.hdf5')),
        'label_encoder_path': preset.get('label_encoder_path', os.path.join(BASE_DIR, 'results', 'label_encoder_latest.p')),
        'report_path': preset.get('report_path'),
        'confusion_matrix_path': preset.get('confusion_matrix_path'),
    }


def resolve_training_profile(weight_profile=None):
    import orca_params

    profiles = getattr(orca_params, 'TRAINING_PROFILES', {})
    default_profile = getattr(orca_params, 'DEFAULT_WEIGHT_PRESET', 'fish_only')
    selected_profile = weight_profile or default_profile
    if selected_profile not in profiles:
        raise ValueError('不支持的训练方案')

    profile = profiles[selected_profile]
    return {
        'weight_profile': selected_profile,
        'weight_label': profile.get('label', selected_profile),
        'weight_description': profile.get('description', ''),
        'weight_path': profile.get('weights_path'),
        'label_encoder_path': profile.get('label_encoder_path'),
    }


def build_train_command(python_exe, model_name, weight_profile):
    return [
        python_exe,
        'orca_detector/orca.py',
        'train',
        '--model-name',
        model_name,
        '--weight-profile',
        weight_profile,
    ]


@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({'error': '音频文件过大，请上传不超过 32MB 的 wav 文件'}), 413

# Training state
training_state = {
    'running': False,
    'progress': 0,
    'epoch': 0,
    'max_epochs': 0,
    'model_name': '',
    'logs': [],
    'history': {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []},
    'complete': False,
    'error': None
}

# ---- Data APIs ----

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/data/summary')
def data_summary():
    """获取数据集概览"""
    from database_parser import label_files
    from orca_params import TARGET_LABELS_PATH
    from target_metadata import TargetMetadata
    import soundfile as sf
    
    samples = label_files()
    metadata = TargetMetadata(TARGET_LABELS_PATH)
    labels_info = []
    total_files = 0
    total_duration = 0
    
    for label, files in sorted(samples.items(), key=lambda x: len(x[1]), reverse=True):
        duration = 0
        for f in files:
            try:
                info = sf.info(f)
                duration += info.duration
            except:
                pass
        total_files += len(files)
        total_duration += duration
        label_meta = metadata.resolve(label)
        
        labels_info.append({
            'name': label,
            'display_name': label_meta['display_name'],
            'count': len(files),
            'duration': round(duration, 1),
            'target_type': label_meta['target_type'],
            'target_type_name': label_meta['target_type_name'],
            'enabled': label_meta['enabled']
        })
    
    return jsonify({
        'total_classes': len(samples),
        'total_files': total_files,
        'total_duration_min': round(total_duration / 60, 1),
        'labels': labels_info
    })


@app.route('/api/data/features')
def data_features():
    """检查特征文件状态"""
    from orca_params import DatasetType, DATA_PATH
    
    features_status = {}
    for dtype in DatasetType:
        fpath = os.path.join(DATA_PATH, dtype.name + '.features')
        features_status[dtype.name] = {
            'exists': os.path.exists(fpath),
            'size_mb': round(os.path.getsize(fpath) / 1024 / 1024, 1) if os.path.exists(fpath) else 0
        }
    
    return jsonify(features_status)


@app.route('/api/models')
def list_models():
    """列出已训练的模型"""
    import orca_params

    models = []
    results_dir = os.path.join(BASE_DIR, 'results')
    default_profile = getattr(orca_params, 'DEFAULT_WEIGHT_PRESET', 'fish_only')
    profile_names = list(getattr(orca_params, 'WEIGHT_PROFILE_NAMES', [default_profile]))
    
    for model_name in ['logreg', 'vggish']:
        candidate_paths = [
            os.path.join(results_dir, model_name, f'weights.best.{profile}.hdf5')
            for profile in profile_names
        ]
        candidate_paths.append(os.path.join(results_dir, model_name, 'weights.best.hdf5'))
        weight_path = next((path for path in candidate_paths if os.path.exists(path)), None)
        if weight_path:
            size_mb = round(os.path.getsize(weight_path) / 1024 / 1024, 1)
            
            report_files = []
            model_results_dir = os.path.join(results_dir, model_name)
            if os.path.isdir(model_results_dir):
                report_files = [
                    os.path.join(model_results_dir, f)
                    for f in os.listdir(model_results_dir)
                    if f.startswith('classification_report_') and f.endswith('.json')
                ]
            latest_accuracy = None
            if report_files:
                latest_report = sorted(report_files)[-1]
                with open(latest_report, 'r', encoding='utf-8') as f:
                    report = json.load(f)
                    # Handle various sklearn classification_report formats
                    acc = report.get('accuracy', 0)
                    if isinstance(acc, dict):
                        acc = acc.get('precision', acc.get('f1-score', 0))
                    if isinstance(acc, (int, float)):
                        latest_accuracy = round(acc * 100, 1)
            
            models.append({
                'name': model_name,
                'weight_size_mb': size_mb,
                'accuracy': latest_accuracy
            })
    
    return jsonify(models)


# ---- Feature Extraction API ----

@app.route('/api/features', methods=['POST'])
def extract_features():
    """启动特征提取"""
    global training_state
    
    if training_state['running']:
        return jsonify({'error': '已有任务在运行'}), 400
    
    def run_extraction():
        training_state['running'] = True
        training_state['logs'] = ['开始特征提取...']
        try:
            import subprocess
            python_exe = os.path.join(os.environ.get('CONDA_ENV_PATH', 
                r'D:\anaconda3\envs\orca_detector'), 'python.exe')
            
            env = os.environ.copy()
            env['PATH'] = r'D:\anaconda3\envs\orca_detector\Library\bin;' + env.get('PATH', '')
            
            result = subprocess.run(
                [python_exe, 'orca_detector/orca.py', 'features'],
                cwd=BASE_DIR,
                capture_output=True,
                text=True,
                env=env,
                timeout=600
            )
            training_state['logs'].append(result.stdout[-500:] if result.stdout else '完成')
            training_state['logs'].append(result.stderr[-500:] if result.stderr else '')
            training_state['complete'] = True
        except Exception as e:
            training_state['error'] = str(e)
            training_state['logs'].append(f'错误: {e}')
        finally:
            training_state['running'] = False
    
    threading.Thread(target=run_extraction, daemon=True).start()
    return jsonify({'status': 'started'})


# ---- Training API ----

@app.route('/api/train', methods=['POST'])
def start_training():
    """启动模型训练"""
    global training_state
    
    if training_state['running']:
        return jsonify({'error': '已有任务在运行'}), 400
    
    data = request.get_json() or {}
    model_name = data.get('model_name', 'vggish')
    epochs = data.get('epochs', None)
    batch_size = data.get('batch_size', None)
    weight_profile = data.get('weight_profile')

    try:
        training_info = resolve_training_profile(weight_profile)
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    
    training_state.update({
        'running': True,
        'progress': 0,
        'epoch': 0,
        'max_epochs': epochs or 100,
        'model_name': model_name,
        'weight_profile': training_info['weight_profile'],
        'weight_label': training_info['weight_label'],
        'weight_description': training_info['weight_description'],
        'logs': [f'开始训练 {model_name.upper()} 模型 · {training_info["weight_label"]}...'],
        'history': {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []},
        'complete': False,
        'error': None
    })
    
    def run_training():
        try:
            import tensorflow as tf
            from orca_params import DATA_PATH, OUTPUT_PATH, DatasetType
            from database_parser import load_features, create_label_encoding, encode_labels
            
            python_exe = os.path.join(os.environ.get('CONDA_ENV_PATH', 
                r'D:\anaconda3\envs\orca_detector'), 'python.exe')
            
            env = os.environ.copy()
            env['PATH'] = r'D:\anaconda3\envs\orca_detector\Library\bin;' + env.get('PATH', '')
            env['TF_CPP_MIN_LOG_LEVEL'] = '2'
            
            # Run training as subprocess to avoid GIL issues
            cmd = build_train_command(
                python_exe,
                model_name,
                training_state['weight_profile'],
            )
            
            process = subprocess.Popen(
                cmd,
                cwd=BASE_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                bufsize=1
            )
            
            for line in process.stdout:
                line = line.strip()
                if not line:
                    continue
                training_state['logs'].append(line[-200:])
                
                # Parse batch-level progress: " 38/142 [=======>..." or "38/142 [===..."
                import re
                batch_match = re.match(r'\s*(\d+)/(\d+)\s+\[', line)
                if batch_match:
                    try:
                        batch_cur = int(batch_match.group(1))
                        batch_total = int(batch_match.group(2))
                        # Progress = fraction within current epoch + previous epochs
                        epoch_fraction = (training_state['epoch'] - 1 + batch_cur / batch_total) / training_state['max_epochs']
                        training_state['progress'] = min(int(epoch_fraction * 100), 99)
                    except:
                        pass
                
                # Parse epoch header: "Epoch 5/100"
                epoch_match = re.match(r'Epoch\s+(\d+)/(\d+)', line)
                if epoch_match:
                    try:
                        training_state['epoch'] = int(epoch_match.group(1))
                        training_state['max_epochs'] = int(epoch_match.group(2))
                    except:
                        pass
                
                # Parse metrics at epoch end
                if 'val_loss:' in line and 'val_accuracy:' in line:
                    try:
                        import re
                        loss_match = re.search(r'loss:\s*([\d.]+)', line)
                        val_loss_match = re.search(r'val_loss:\s*([\d.]+)', line)
                        acc_match = re.search(r'accuracy:\s*([\d.]+)', line)
                        val_acc_match = re.search(r'val_accuracy:\s*([\d.]+)', line)
                        
                        if loss_match and val_loss_match and acc_match and val_acc_match:
                            training_state['history']['loss'].append(float(loss_match.group(1)))
                            training_state['history']['val_loss'].append(float(val_loss_match.group(1)))
                            training_state['history']['accuracy'].append(float(acc_match.group(1)))
                            training_state['history']['val_accuracy'].append(float(val_acc_match.group(1)))
                    except:
                        pass
            
            process.wait()
            training_state['complete'] = True
            training_state['logs'].append('✅ 训练完成!')
            
        except Exception as e:
            training_state['error'] = str(e)
            training_state['logs'].append(f'❌ 错误: {e}')
        finally:
            training_state['running'] = False
            training_state['progress'] = 100
    
    threading.Thread(target=run_training, daemon=True).start()
    return jsonify({'status': 'started'})


@app.route('/api/train/status')
def train_status():
    """获取训练状态"""
    return jsonify(training_state)


# ---- Inference API ----

@app.route('/api/infer', methods=['POST'])
def run_inference():
    """运行模型推理"""
    data = request.get_json() or {}
    model_name = data.get('model_name', 'vggish')
    weight_profile = data.get('weight_profile')

    try:
        import orca_params
        allowed_model_names = set(getattr(orca_params,
                                          'MODEL_NAMES',
                                          {'vggish', 'logreg'}))
    except ImportError:
        allowed_model_names = {'vggish', 'logreg'}

    if model_name not in allowed_model_names:
        return jsonify({'error': '不支持的模型类型'}), 400

    try:
        weight_info = resolve_weight_profile(model_name, weight_profile)
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    
    try:
        python_exe = os.path.join(os.environ.get('CONDA_ENV_PATH', 
            r'D:\anaconda3\envs\orca_detector'), 'python.exe')
        
        env = os.environ.copy()
        env['PATH'] = r'D:\anaconda3\envs\orca_detector\Library\bin;' + env.get('PATH', '')
        env['TF_CPP_MIN_LOG_LEVEL'] = '3'
        
        weight_path = weight_info['weight_path']
        
        results_dir = os.path.join(BASE_DIR, 'results')
        before_reports = set()
        if os.path.isdir(results_dir):
            before_reports = {
                f for f in os.listdir(results_dir)
                if f.startswith('classification_report_') and f.endswith('.json')
            }

        result = subprocess.run(
            [python_exe, 'orca_detector/orca.py', 'infer', 
             '--model-name', model_name,
             '--label-encoder-path', weight_info['label_encoder_path'],
             '--weights-path', weight_path,
             '--weight-profile', weight_info['weight_profile']],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            env=env,
            timeout=120
        )
        
        output = (result.stdout or '') + (('\n' + result.stderr) if result.stderr else '')
        if result.returncode != 0:
            return jsonify({
                'error': '模型测试失败，请检查权重和标签编码器是否匹配',
                'details': output[-3000:],
                'model_name': model_name,
                'weight_path': weight_path,
                'label_encoder_path': weight_info['label_encoder_path'],
            }), 500

        report_data = {
            'accuracy': 0,
            'model_name': model_name,
            'report': output[-3000:],
            'weight_profile': weight_info['weight_profile'],
            'weight_label': weight_info['weight_label'],
            'weight_description': weight_info['weight_description'],
            'weight_path': weight_path,
            'label_encoder_path': weight_info['label_encoder_path'],
        }

        report_path = weight_info.get('report_path')
        if report_path and os.path.exists(report_path):
            with open(report_path, 'r', encoding='utf-8') as f:
                report = json.load(f)
            report_data['structured'] = report
            acc = report.get('accuracy', 0)
            if isinstance(acc, dict):
                acc = acc.get('precision', list(acc.values())[0] if acc else 0)
                if isinstance(acc, (int, float)):
                    report_data['accuracy'] = round(acc * 100, 1)
        elif os.path.exists(weight_info['label_encoder_path']):
            after_reports = set()
            if os.path.isdir(results_dir):
                after_reports = {
                    f for f in os.listdir(results_dir)
                    if f.startswith('classification_report_') and f.endswith('.json')
                }
            new_report_files = sorted(after_reports - before_reports)
            if new_report_files:
                with open(os.path.join(results_dir, new_report_files[-1]), 'r', encoding='utf-8') as f:
                    report = json.load(f)
                report_data['structured'] = report
                acc = report.get('accuracy', 0)
                if isinstance(acc, dict):
                    acc = acc.get('precision', list(acc.values())[0] if acc else 0)
                if isinstance(acc, (int, float)):
                    report_data['accuracy'] = round(acc * 100, 1)
        
        return jsonify(report_data)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict-file', methods=['POST'])
def predict_file_upload():
    """上传单个 wav 音频文件并返回模型预测结果"""
    if (request.content_length is not None
            and request.content_length > MAX_UPLOAD_BYTES):
        return jsonify({'error': '音频文件过大，请上传不超过 32MB 的 wav 文件'}), 413

    if 'audio_file' not in request.files:
        return jsonify({'error': '请上传 wav 音频文件'}), 400

    audio_file = request.files['audio_file']
    if audio_file.filename == '':
        return jsonify({'error': '请选择 wav 音频文件'}), 400

    original_filename = os.path.basename(audio_file.filename)
    if not original_filename.lower().endswith('.wav'):
        return jsonify({'error': '当前仅支持 wav 音频文件'}), 400

    model_name = request.form.get('model_name', 'vggish')
    weight_profile = request.form.get('weight_profile')
    try:
        import orca_params
        allowed_model_names = set(getattr(orca_params,
                                          'MODEL_NAMES',
                                          {'vggish', 'logreg'}))
        output_path = getattr(orca_params,
                              'OUTPUT_PATH',
                              os.path.join(BASE_DIR, 'results'))
    except ImportError:
        allowed_model_names = {'vggish', 'logreg'}
        output_path = os.path.join(BASE_DIR, 'results')

    if model_name not in allowed_model_names:
        return jsonify({'error': '不支持的模型类型'}), 400

    try:
        weight_info = resolve_weight_profile(model_name, weight_profile)
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400

    raw_top_k = request.form.get('top_k', '3')
    try:
        top_k = int(raw_top_k)
        if top_k < 1:
            raise ValueError
    except (TypeError, ValueError):
        return jsonify({'error': 'Top-K 必须是大于等于 1 的整数'}), 400

    safe_filename = secure_filename(original_filename)
    safe_stem, _ = os.path.splitext(safe_filename)
    if not safe_stem:
        safe_stem = 'audio'

    upload_filename = f'{uuid.uuid4().hex}_{safe_stem}.wav'

    weights_path = weight_info['weight_path']
    label_encoder_path = weight_info['label_encoder_path']
    if (not os.path.isfile(weights_path)
            or not os.path.isfile(label_encoder_path)):
        return jsonify({'error': '请先训练模型并确认权重文件存在'}), 400

    try:
        import soundfile as sf
        sf.info(audio_file.stream)
        audio_file.stream.seek(0)
    except Exception:
        return jsonify({'error': '无法读取 wav 音频文件，请确认文件格式正确'}), 400

    upload_path = None
    try:
        upload_path = os.path.join(UPLOAD_DIR, upload_filename)
        from inference import predict_audio_file

        try:
            audio_file.save(upload_path)
        except Exception:
            return jsonify({'error': '音频文件保存失败，请重试'}), 500

        result = predict_audio_file(model_name,
                                    upload_path,
                                    label_encoder_path,
                                    weights_path,
                                    top_k=top_k)
        result['filename'] = original_filename
        result['weight_profile'] = weight_info['weight_profile']
        result['weight_label'] = weight_info['weight_label']
        result['weight_description'] = weight_info['weight_description']
        result['weight_path'] = weights_path
        return jsonify(result)
    except ValueError as e:
        message = str(e)
        if 'not found' in message.lower() or 'no such file' in message.lower():
            return jsonify({'error': '请先训练模型并确认权重文件存在'}), 400
        return jsonify({'error': message}), 400
    except FileNotFoundError:
        return jsonify({'error': '请先训练模型并确认权重文件存在'}), 400
    except Exception:
        return jsonify({'error': '预测失败，请稍后重试'}), 500
    finally:
        if upload_path and os.path.exists(upload_path):
            try:
                os.remove(upload_path)
            except OSError:
                pass


@app.route('/api/confusion-matrix')
def confusion_matrix():
    """获取最新混淆矩阵"""
    import orca_params

    results_dir = os.path.join(BASE_DIR, 'results')
    matrix_files = sorted([f for f in os.listdir(results_dir) 
                         if f.startswith('confusion_matrix_') and f.endswith('.csv')])
    
    if not matrix_files:
        return jsonify({'error': 'No confusion matrix found'}), 404
    
    import pandas as pd
    df = pd.read_csv(os.path.join(results_dir, matrix_files[-1]), index_col=0)
    
    # Get labels
    default_profile = getattr(orca_params, 'DEFAULT_WEIGHT_PRESET', 'fish_only')
    profile_encoder_path = os.path.join(
        results_dir, f'label_encoder_latest.{default_profile}.p')
    legacy_encoder_path = os.path.join(results_dir, 'label_encoder_latest.p')
    encoder_path = (
        profile_encoder_path
        if os.path.exists(profile_encoder_path)
        else legacy_encoder_path
    )
    labels = []
    if os.path.exists(encoder_path):
        with open(encoder_path, 'rb') as f:
            encoder = pickle.load(f)
            labels = list(encoder.classes_)
    
    return jsonify({
        'matrix': df.values.tolist(),
        'labels': labels,
        'filename': matrix_files[-1]
    })


@app.route('/api/latest-results')
def latest_results():
    """获取近期训练记录（按模型+profile+运行时间组织）"""
    import re
    results_dir = os.path.join(BASE_DIR, 'results')
    runs = []

    for model_name in ['vggish', 'logreg']:
        model_dir = os.path.join(results_dir, model_name)
        if not os.path.isdir(model_dir):
            continue
        for profile in sorted(os.listdir(model_dir)):
            profile_dir = os.path.join(model_dir, profile)
            if not os.path.isdir(profile_dir):
                continue
            for run_id in sorted(os.listdir(profile_dir), reverse=True)[:10]:
                run_dir = os.path.join(profile_dir, run_id)
                if not os.path.isdir(run_dir):
                    continue

                # Parse accuracy/loss from config JSON filename
                config_files = [f for f in os.listdir(run_dir)
                                if f.startswith('config_') and f.endswith('.json')]
                val_acc = None
                val_loss = None
                if config_files:
                    m = re.search(r'val_loss_([\d]+\.[\d]+)_val_acc_([\d]+\.[\d]+)', config_files[0])
                    if m:
                        val_loss = round(float(m.group(1)), 4)
                        val_acc = round(float(m.group(2)) * 100, 1)

                runs.append({
                    'model': model_name,
                    'profile': profile,
                    'run_id': run_id,
                    'val_accuracy': val_acc,
                    'val_loss': val_loss,
                    'date': run_id[:10],
                })

    runs.sort(key=lambda x: x['run_id'], reverse=True)
    return jsonify(runs[:30])


# ---- Static Files ----

@app.route('/results/<path:filename>')
def serve_results(filename):
    return send_from_directory(os.path.join(BASE_DIR, 'results'), filename)


@app.route('/api/images/<model_type>')
def serve_plot(model_type):
    """返回最新的训练曲线图"""
    results_dir = os.path.join(BASE_DIR, 'results', model_type)
    if not os.path.exists(results_dir):
        return jsonify({'error': 'No results'}), 404
    
    # Find latest run directory
    run_dirs = sorted([d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d))], reverse=True)
    if not run_dirs:
        return jsonify({'error': 'No runs'}), 404
    
    run_dir = os.path.join(results_dir, run_dirs[0])
    plots = {}
    for f in os.listdir(run_dir):
        if f.endswith('.png'):
            plots['loss' if 'loss' in f else 'accuracy'] = f'/results/{model_type}/{run_dirs[0]}/{f}'
    
    # Also serve static files from run directories
    return jsonify(plots)


if __name__ == '__main__':
    print('水下目标声音分类识别系统 Web 控制台')
    print('URL: http://127.0.0.1:5000')
    print(f'Project: {BASE_DIR}')
    
    app.run(host='127.0.0.1', port=5000, debug=False, threaded=True)
