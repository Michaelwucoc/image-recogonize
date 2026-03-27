const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const intervalInput = document.getElementById("intervalInput");
const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const localResults = document.getElementById("localResults");
const poseResults = document.getElementById("poseResults");
const localClassifyResults = document.getElementById("localClassifyResults");
const apiResults = document.getElementById("apiResults");

const ctx = overlay.getContext("2d");

let stream = null;
let detectModel = null;
let poseModel = null;
let classifyModel = null;
let rafId = null;
let apiTimer = null;
let poseTimer = null;
let classifyTimer = null;
let isRunning = false;
let apiLogLines = [];
let latestDetections = [];
let latestPoses = [];
let tfBackendInitPromise = null;

const POSE_CONNECTIONS = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16]
];

function resizeCanvasToVideo() {
  overlay.width = video.videoWidth || 1280;
  overlay.height = video.videoHeight || 720;
}

function drawOverlay() {
  ctx.clearRect(0, 0, overlay.width, overlay.height);

  // 物体框
  ctx.lineWidth = 2;
  ctx.font = "14px sans-serif";
  ctx.strokeStyle = "#22d3ee";
  ctx.fillStyle = "#22d3ee";

  latestDetections.forEach((pred) => {
    const [x, y, w, h] = pred.bbox;
    ctx.strokeRect(x, y, w, h);
    const label = `${pred.class} ${(pred.score * 100).toFixed(1)}%`;
    ctx.fillText(label, x, y > 16 ? y - 6 : y + 14);
  });

  // 人体骨骼
  latestPoses.forEach((pose) => {
    const keypoints = Array.isArray(pose.keypoints) ? pose.keypoints : [];

    ctx.strokeStyle = "#f97316";
    ctx.fillStyle = "#fb923c";
    ctx.lineWidth = 2;

    POSE_CONNECTIONS.forEach(([startIdx, endIdx]) => {
      const a = keypoints[startIdx];
      const b = keypoints[endIdx];
      if (!a || !b) return;
      const scoreA = typeof a.score === "number" ? a.score : 0;
      const scoreB = typeof b.score === "number" ? b.score : 0;
      if (scoreA < 0.3 || scoreB < 0.3) return;

      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    });

    keypoints.forEach((kp) => {
      const score = typeof kp.score === "number" ? kp.score : 0;
      if (score < 0.3) return;
      ctx.beginPath();
      ctx.arc(kp.x, kp.y, 3, 0, Math.PI * 2);
      ctx.fill();
    });
  });
}

function renderLocalResults(predictions) {
  if (!predictions.length) {
    localResults.innerHTML = "<li>未检测到明显物品</li>";
    return;
  }

  localResults.innerHTML = predictions
    .map(
      (pred) => `<li>${pred.class} - 置信度 ${(pred.score * 100).toFixed(1)}%</li>`
    )
    .join("");
}

async function detectLoop() {
  if (!isRunning || !detectModel) return;

  try {
    const predictions = await detectModel.detect(video);
    latestDetections = predictions;
    drawOverlay();
    renderLocalResults(predictions);
  } catch (err) {
    latestDetections = [];
    drawOverlay();
    renderLocalResults([]);
    appendApiLog(`本地画框检测异常: ${err instanceof Error ? err.message : String(err)}`);
  }

  rafId = requestAnimationFrame(detectLoop);
}

function captureFrameAsDataUrl() {
  const tempCanvas = document.createElement("canvas");
  tempCanvas.width = video.videoWidth;
  tempCanvas.height = video.videoHeight;
  const tempCtx = tempCanvas.getContext("2d");
  tempCtx.drawImage(video, 0, 0, tempCanvas.width, tempCanvas.height);
  return tempCanvas.toDataURL("image/jpeg", 0.75);
}

function extractArkText(raw) {
  if (!raw || typeof raw !== "object") return "";
  if (!Array.isArray(raw.output)) return "";

  const texts = [];
  for (const item of raw.output) {
    if (!item || !Array.isArray(item.content)) continue;
    for (const c of item.content) {
      if (c && c.type === "output_text" && typeof c.text === "string") {
        texts.push(c.text.trim());
      }
    }
  }
  return texts.join("\n").trim();
}

function extractJsonFromText(text) {
  if (!text || typeof text !== "string") return null;
  // 优先直接解析（结构化输出返回纯 JSON）
  try {
    return JSON.parse(text);
  } catch {}

  // 回退：剥离 markdown 代码块后解析（兼容不支持 json_schema 的模型）
  try {
    const cleaned = text.replace(/```json/gi, "").replace(/```/g, "").trim();
    const start = cleaned.indexOf("{");
    const end = cleaned.lastIndexOf("}");
    if (start === -1 || end === -1 || end <= start) return null;
    return JSON.parse(cleaned.slice(start, end + 1));
  } catch {}
  return null;
}

function logPersonActionFromApiText(text) {
  const parsed = extractJsonFromText(text);
  if (!parsed || typeof parsed !== "object") {
    appendApiLog(`识别结果: ${text}`);
    return;
  }

  const objects = Array.isArray(parsed.objects)
    ? parsed.objects.filter((item) => typeof item === "string" && item.trim())
    : [];
  const action = parsed.person_action || {};
  const summary =
    typeof action.summary === "string" && action.summary.trim()
      ? action.summary.trim()
      : "未提供人物动作推测";
  const confidence =
    typeof action.confidence === "number" && Number.isFinite(action.confidence)
      ? `${(Math.max(0, Math.min(1, action.confidence)) * 100).toFixed(0)}%`
      : "未知";
  const reason =
    typeof action.reason === "string" && action.reason.trim() ? action.reason.trim() : "无";

  appendApiLog(`人物行为推测: ${summary} (置信度 ${confidence})`);
  appendApiLog(`推测依据: ${reason}`);
  appendApiLog(`识别物品: ${objects.length ? objects.join("、") : "无明显物品"}`);
}

function renderClassifyResults(predictions) {
  if (!predictions || !predictions.length) {
    localClassifyResults.innerHTML = "<li>暂无分类结果</li>";
    return;
  }
  localClassifyResults.innerHTML = predictions
    .map(
      (pred) =>
        `<li>${pred.className} - 置信度 ${(pred.probability * 100).toFixed(1)}%</li>`
    )
    .join("");
}

function renderPoseResults(poses) {
  if (!poses || !poses.length) {
    poseResults.innerHTML = "<li>未检测到人物骨骼</li>";
    return;
  }

  const rows = poses.map((pose, idx) => {
    const keypoints = Array.isArray(pose.keypoints) ? pose.keypoints : [];
    const validCount = keypoints.filter((kp) => (kp.score || 0) >= 0.3).length;
    return `<li>人物 ${idx + 1}: 关键点 ${validCount}/17</li>`;
  });
  poseResults.innerHTML = rows.join("");
}

async function runPoseDetection() {
  if (!isRunning || !poseModel || video.readyState < 2) return;
  try {
    const poses = await poseModel.estimatePoses(video, {
      flipHorizontal: false,
      maxPoses: 2
    });
    latestPoses = poses;
    drawOverlay();
    renderPoseResults(poses);
  } catch (err) {
    latestPoses = [];
    drawOverlay();
    poseResults.innerHTML = `<li>骨骼检测异常: ${
      err instanceof Error ? err.message : String(err)
    }</li>`;
  }
}

async function runLocalClassification() {
  if (!isRunning || !classifyModel || video.readyState < 2) return;
  try {
    const predictions = await classifyModel.classify(video, 5);
    renderClassifyResults(predictions);
  } catch (err) {
    localClassifyResults.innerHTML = `<li>分类异常: ${
      err instanceof Error ? err.message : String(err)
    }</li>`;
  }
}

function appendApiLog(line) {
  const now = new Date();
  const ts = now.toLocaleTimeString("zh-CN", { hour12: false });
  apiLogLines.push(`[${ts}] ${line}`);
  if (apiLogLines.length > 120) {
    apiLogLines = apiLogLines.slice(-120);
  }
  apiResults.textContent = apiLogLines.join("\n");
  apiResults.scrollTop = apiResults.scrollHeight;
}

async function ensureTfBackendReady() {
  if (tfBackendInitPromise) return tfBackendInitPromise;

  tfBackendInitPromise = (async () => {
    if (!window.tf) {
      throw new Error("TensorFlow.js 未加载，请刷新页面后重试。");
    }

    const candidates = ["webgl", "cpu"];
    let selected = "";

    for (const backend of candidates) {
      try {
        const ok = await window.tf.setBackend(backend);
        if (ok) {
          selected = backend;
          break;
        }
      } catch (_err) {
        // 尝试下一个后端。
      }
    }

    await window.tf.ready();
    selected = selected || window.tf.getBackend() || "unknown";
    appendApiLog(`TensorFlow 后端已就绪: ${selected}`);
    return selected;
  })();

  return tfBackendInitPromise;
}

async function callBackupApi() {
  if (!isRunning || video.readyState < 2) return;

  try {
    const started = performance.now();
    appendApiLog("开始调用 API...");
    const imageDataUrl = captureFrameAsDataUrl();
    const res = await fetch("/api/vision", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ imageDataUrl })
    });
    const data = await res.json();

    if (!res.ok || !data.ok) {
      appendApiLog(`调用失败: ${data?.error || "未知错误"}`);
      appendApiLog(JSON.stringify(data?.details || {}, null, 2));
      return;
    }

    const cost = Math.round(performance.now() - started);
    const text = data.text || extractArkText(data.raw);
    appendApiLog(`调用成功 (${cost}ms)`);
    if (text) {
      logPersonActionFromApiText(text);
    } else {
      appendApiLog(`原始响应: ${JSON.stringify(data.raw)}`);
    }
  } catch (err) {
    appendApiLog(`调用异常: ${err instanceof Error ? err.message : String(err)}`);
  }
}

function startBackupPolling() {
  clearInterval(apiTimer);
  const seconds = Math.max(3, Math.min(60, Number(intervalInput.value) || 10));
  intervalInput.value = String(seconds);
  apiTimer = setInterval(callBackupApi, seconds * 1000);
}

function stopAll() {
  isRunning = false;
  if (rafId) cancelAnimationFrame(rafId);
  if (apiTimer) clearInterval(apiTimer);
  if (poseTimer) clearInterval(poseTimer);
  if (classifyTimer) clearInterval(classifyTimer);
  rafId = null;
  apiTimer = null;
  poseTimer = null;
  classifyTimer = null;
  latestDetections = [];
  latestPoses = [];

  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }

  video.srcObject = null;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  localResults.innerHTML = "<li>已停止</li>";
  poseResults.innerHTML = "<li>已停止</li>";
  localClassifyResults.innerHTML = "<li>已停止</li>";
  appendApiLog("已停止");

  startBtn.disabled = false;
  stopBtn.disabled = true;
}

async function start() {
  if (isRunning) return;

  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("当前浏览器不支持摄像头接口（getUserMedia）。");
    }

    startBtn.disabled = true;
    localResults.innerHTML = "<li>加载本地模型中...</li>";
    poseResults.innerHTML = "<li>加载人体骨骼模型中...</li>";
    localClassifyResults.innerHTML = "<li>加载本地分类模型中...</li>";
    apiLogLines = [];
    appendApiLog("启动流程开始");
    await ensureTfBackendReady();

    if (!detectModel) {
      if (!window.cocoSsd || typeof window.cocoSsd.load !== "function") {
        throw new Error("本地识别模型加载失败（coco-ssd 未就绪）。请刷新页面重试。");
      }
      detectModel = await window.cocoSsd.load();
      appendApiLog("本地画框模型已加载");
    }

    if (!classifyModel) {
      if (!window.mobilenet || typeof window.mobilenet.load !== "function") {
        throw new Error("本地分类模型加载失败（mobilenet 未就绪）。请刷新页面重试。");
      }
      classifyModel = await window.mobilenet.load({ version: 2, alpha: 1.0 });
      appendApiLog("本地分类模型已加载");
    }

    if (!poseModel) {
      if (!window.poseDetection) {
        throw new Error("人体骨骼模型加载失败（pose-detection 未就绪）。请刷新页面重试。");
      }
      poseModel = await window.poseDetection.createDetector(
        window.poseDetection.SupportedModels.MoveNet,
        {
          modelType: window.poseDetection.movenet.modelType.SINGLEPOSE_LIGHTNING
        }
      );
      appendApiLog("人体骨骼模型已加载");
    }

    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } },
      audio: false
    });
    video.srcObject = stream;
    appendApiLog("已获取摄像头权限");

    await new Promise((resolve) => {
      video.onloadedmetadata = () => resolve();
    });

    resizeCanvasToVideo();
    isRunning = true;
    detectLoop();
    runPoseDetection();
    poseTimer = setInterval(runPoseDetection, 220);
    runLocalClassification();
    classifyTimer = setInterval(runLocalClassification, 1500);
    startBackupPolling();

    // 启动后先调用一次备用 API，避免等待首个周期。
    callBackupApi();

    stopBtn.disabled = false;
    appendApiLog("启动完成");
  } catch (err) {
    startBtn.disabled = false;
    stopBtn.disabled = true;
    localResults.innerHTML = "<li>启动失败，请检查摄像头权限。</li>";
    poseResults.innerHTML = "<li>启动失败</li>";
    localClassifyResults.innerHTML = "<li>启动失败</li>";
    appendApiLog(`启动失败: ${err instanceof Error ? err.message : String(err)}`);
  }
}

startBtn.addEventListener("click", start);
stopBtn.addEventListener("click", stopAll);
intervalInput.addEventListener("change", () => {
  if (isRunning) startBackupPolling();
});

window.addEventListener("beforeunload", () => stopAll());
