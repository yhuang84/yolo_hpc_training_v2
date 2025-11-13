# 自动重新提交失败问题 - 修复方案

## 问题诊断

从你的日志看：
```
TERM_RUNLIMIT: job killed after reaching LSF run time limit.
Run time : 6915 sec.  # 约 115 分钟
```

但配置是 `time_limit: "1:00"` (60分钟)，却没有看到自动提交下一个任务的日志。

### 根本原因

**daemon 线程在进程被杀死时会立即终止**，来不及提交下一个任务。

原代码：
```python
timer_thread = threading.Thread(target=submit_at_time, daemon=True)  # ← 问题在这里
```

---

## 修复方案

### 核心改进

1. **添加信号处理**：捕获 SIGTERM 信号（LSF 杀进程前发送的信号）
2. **使用非 daemon 线程**：确保定时器线程能完成执行
3. **添加 atexit 处理器**：作为最后的保障
4. **线程安全**：防止重复提交

### 关键代码改动

#### 1. 添加全局变量和锁
```python
import signal
import atexit

next_job_submitted = False
submit_lock = threading.Lock()
```

#### 2. 线程安全的提交函数
```python
def submit_next_job(script_dir, config):
    global next_job_submitted
    
    with submit_lock:
        if next_job_submitted:
            return None
        
        # ... 提交逻辑 ...
        
        if result.returncode == 0:
            next_job_submitted = True
            return job_id
```

#### 3. 紧急提交处理器
```python
def emergency_submit_handler(script_dir, config):
    """当进程被杀死前调用"""
    global next_job_submitted
    
    if not next_job_submitted:
        print("\n⚠️  EMERGENCY SUBMIT - Process being terminated!")
        job_id = submit_next_job(script_dir, config)
```

#### 4. 信号处理器
```python
def signal_handler(signum, frame, script_dir, config):
    """处理 SIGTERM/SIGINT 信号"""
    print(f"\n⚠️  Received signal {signum}")
    emergency_submit_handler(script_dir, config)
    sys.exit(0)
```

#### 5. 注册所有处理器
```python
def start_resubmit_timer(time_limit_seconds, resubmit_before, script_dir, config):
    # 注册信号处理器
    signal.signal(signal.SIGTERM, lambda s, f: signal_handler(s, f, script_dir, config))
    signal.signal(signal.SIGINT, lambda s, f: signal_handler(s, f, script_dir, config))
    
    # 注册 atexit 处理器（最后的保障）
    atexit.register(emergency_submit_handler, script_dir, config)
    
    # 使用非 daemon 线程
    timer_thread = threading.Thread(target=submit_at_time, daemon=False)  # ← 改为 False
    timer_thread.start()
```

---

## 修复后的工作流程

### 正常流程（定时提交）
1. 训练开始，启动定时器线程
2. 在时间限制前 N 秒（如 120 秒），定时器触发
3. 提交下一个任务
4. 标记 `next_job_submitted = True`
5. LSF 杀死当前任务
6. 新任务自动启动

### 异常流程（紧急提交）
1. LSF 提前发送 SIGTERM 信号
2. 信号处理器捕获信号
3. 立即调用紧急提交
4. 提交下一个任务（如果还没提交）
5. 进程退出

### 最后保障（atexit）
1. 如果信号处理器失败
2. atexit 处理器在进程退出前执行
3. 最后一次尝试提交任务

---

## 使用新版本

### 1. 替换 train_model.py

```bash
# 在 HPC 上
cd /gpfs_common/share03/scaiproject/yihan_project/yolo_hpc_training_v2

# 备份旧版本
mv train_model.py train_model.py.old

# 上传新版本（从你的本地）
# scp train_model_fixed.py yhuang84@login.hpc.ncsu.edu:/gpfs_common/share03/scaiproject/yihan_project/yolo_hpc_training_v2/train_model.py
```

### 2. 修改 config.yaml（重要！）

**问题**：你的配置中 `resubmit_before_end: 120` (2分钟) 太短了！

从日志看，每个 epoch 需要约 50 秒，如果在最后 2 分钟提交，可能来不及完成当前 epoch。

**建议**：
```yaml
resubmit_before_end: 300  # 改为 5 分钟
```

或者更激进：
```yaml
resubmit_before_end: 600  # 改为 10 分钟
```

### 3. 测试新版本

```bash
# 提交一个短任务测试
# 修改 config.yaml 临时设置：
# time_limit: "0:10"  # 10分钟
# resubmit_before_end: 120  # 2分钟

bash start_training.sh

# 观察日志，应该在 8 分钟时看到：
# ⏰ SCHEDULED SUBMIT TIME REACHED
# ✅ Next job submitted: <新任务ID>
```

---

## 验证修复是否成功

### 在日志中应该看到：

#### 启动时
```
⏰ Auto-resubmit enabled
   Will submit next job at 3300s (55.0 min)
   Resubmit before end: 300s
   Emergency handlers registered
```

#### 定时提交时（正常情况）
```
⏰ SCHEDULED SUBMIT TIME REACHED
   Submitting continuation job now...
✅ Next job submitted: 426791
   Current job will be killed by LSF in ~300s
```

#### 或紧急提交时（异常情况）
```
⚠️  Received signal 15 (SIGTERM)
⚠️  EMERGENCY SUBMIT - Process being terminated!
✅ Emergency job submitted: 426791
```

---

## 额外建议

### 1. 增加日志详细度

在提交时添加更多调试信息：

```python
def submit_next_job(script_dir, config):
    print(f"\n{'='*90}")
    print(f"📤 SUBMITTING NEXT JOB")
    print(f"{'='*90}")
    print(f"Current Job ID: {os.environ.get('LSB_JOBID', 'unknown')}")
    print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Config: {config.get('job_name')}")
    # ... rest of code ...
```

### 2. 检查 LSF 队列限制

你的任务实际运行了 115 分钟，可能是因为：
- 队列配置允许更长时间
- 或者有其他问题

检查队列设置：
```bash
bqueues short_gpu
```

### 3. 使用更保守的时间设置

```yaml
time_limit: "0:50"  # 50分钟（预留缓冲）
resubmit_before_end: 600  # 提前10分钟提交
```

这样即使有时间估算误差，也能确保任务正确提交。

---

## 总结

**主要修复**：
1. ✅ daemon=False（非守护线程）
2. ✅ 添加信号处理器（SIGTERM/SIGINT）
3. ✅ 添加 atexit 处理器
4. ✅ 线程安全的提交（防止重复）

**配置建议**：
1. ✅ `resubmit_before_end: 300` 或更大
2. ✅ 使用比队列限制短的 `time_limit`
3. ✅ 测试后再用于长时间训练

**立即行动**：
1. 下载 `train_model_fixed.py`
2. 替换你的 `train_model.py`
3. 修改 `config.yaml` 增加 `resubmit_before_end`
4. 重新提交测试

这样应该能解决自动重新提交失败的问题！
