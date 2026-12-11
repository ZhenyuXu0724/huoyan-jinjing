"use strict";

const $ = id => document.getElementById(id);
const video = $("video");
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const modelSelect = $("model");
const deviceSelect = $("device");
const classLabels = ["目录外零件", "长螺钉 M4×25", "粗螺钉 M5×10", "细螺钉 M4×10", "六角螺母 M4", "平垫圈 M5"];
const boxLabels = ["目录外", "长螺钉", "粗螺钉", "细螺钉", "螺母", "垫圈"];
const colors = ["#fa504d", "#f0ac37", "#21b3e6", "#16c88a", "#cf9bf7", "#f8d65b"];
const state = {
  models: {}, environment: {}, camera: null, opening: false, busy: false, job: null,
  view: "camera", frame: null, result: null, failure: false, frameNumber: 0, records: [],
};

const countInputs = classLabels.slice(1).map((name, i) => {
  const row = $("rows").insertRow();
  row.insertCell().textContent = name;
  const input = document.createElement("input");
  Object.assign(input, {type: "number", min: "0", step: "1", value: "2"});
  input.setAttribute("aria-label", name + "预期数量");
  input.dataset.classId = String(i + 1);
  row.insertCell().append(input);
  row.insertCell();
  row.insertCell();
  return input;
});

function notice(message, error = false) {
  $("notice").textContent = message;
  $("notice").dataset.error = String(error);
}

function expected() {
  return countInputs.map(input => input.valueAsNumber);
}

function validCounts(counts) {
  return counts.every(n => Number.isSafeInteger(n) && n >= 0);
}

function classDecision(result, counts) {
  if (!validCounts(counts)) return {status: "INVALID_COUNTS", label: null, score: null};
  if (!result) return {status: "WAITING", label: null, score: null};
  if (result.kind === "image") {
    const supported = counts.every((n, i) => n === result.fixed_expected[i]);
    return supported
      ? {status: "OK", label: result.decision, score: result.score}
      : {status: "UNSUPPORTED_COUNTS", label: null, score: null};
  }
  const exact = result.counts[0] === 0 && counts.every((n, i) => n === result.counts[i + 1]);
  return {status: "OK", label: exact ? "PASS" : "FAIL", score: null};
}

function drawFrame() {
  if (!state.frame) return;
  const image = state.frame.canvas;
  if (canvas.width !== image.width) canvas.width = image.width;
  if (canvas.height !== image.height) canvas.height = image.height;
  ctx.drawImage(image, 0, 0);
  if (state.result?.kind !== "objects") return;
  const viewer = $("viewer");
  const scale = Math.max(canvas.width / viewer.clientWidth, canvas.height / viewer.clientHeight);
  const fontSize = Math.max(16, 12 * scale);
  const padding = Math.max(4, 3 * scale);
  const labelHeight = fontSize + padding * 2;
  ctx.font = `${fontSize}px "Microsoft YaHei", sans-serif`;
  ctx.textBaseline = "middle";
  ctx.lineWidth = Math.max(2, 1.5 * scale);
  const ordered = [...state.result.objects].sort((a, b) => (a.class_id === 0) - (b.class_id === 0));
  for (const {class_id: id, bbox: [x, y, x2, y2], score} of ordered) {
    ctx.strokeStyle = colors[id];
    ctx.strokeRect(x, y, x2 - x, y2 - y);
    const text = `${boxLabels[id]}  ${score.toFixed(2)}`;
    const width = ctx.measureText(text).width + 2 * padding;
    const left = Math.max(0, Math.min(x, canvas.width - width));
    const top = Math.max(0, y - labelHeight);
    ctx.fillStyle = id === 0 ? "#a5231d" : "#142b26";
    ctx.fillRect(left, top, width, labelHeight);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, left + padding, top + labelHeight / 2);
  }
}

function renderDecision() {
  const counts = expected();
  const verdict = classDecision(state.result, counts);
  const badge = $("decision");
  const messages = {
    WAITING: state.failure ? "检测失败" : "待检测",
    INVALID_COUNTS: "请输入非负整数",
    UNSUPPORTED_COUNTS: "预期数量不支持",
  };
  badge.textContent = verdict.label ?? messages[verdict.status];
  badge.dataset.state = verdict.label ?? (state.failure ? "ERROR" : verdict.status);
  const observed = state.result?.counts;
  for (const [i, row] of Array.from($("rows").rows).entries()) {
    row.cells[2].textContent = observed?.[i + 1] ?? "—";
    const delta = observed && validCounts(counts) ? observed[i + 1] - counts[i] : null;
    row.cells[3].textContent = delta === null ? "—" : delta === 0 ? "相符" : delta > 0 ? `多 ${delta}` : `少 ${-delta}`;
    row.cells[3].classList.toggle("change", delta !== null && delta !== 0);
  }
  $("unknown").textContent = observed?.[0] ? `已检出 ${observed[0]} 件，须拒收` : observed?.[0] === 0 ? "0 件" : "—";
  $("unknown-warning").classList.toggle("warning", observed?.[0] > 0);
  if (state.models[modelSelect.value]?.kind === "objects") {
    $("score").textContent = "框上显示 YOLO 原始检测分数。";
  } else if (verdict.score !== null) {
    $("score").textContent = `整图 FAIL 分数 ${verdict.score.toFixed(4)}（未校准）。模型支持每种目标件各 2 个。`;
  } else {
    $("score").textContent = "整图分类模型支持每种目标件各 2 个，输出 PASS 或 FAIL。";
  }
}

function renderView() {
  const showResult = state.view === "result" && !!state.frame;
  video.hidden = !state.camera;
  canvas.hidden = !showResult;
  $("empty-view").hidden = showResult || !!state.camera;
  if (showResult) drawFrame();
  $("view-camera").setAttribute("aria-pressed", String(state.view === "camera"));
  $("view-result").setAttribute("aria-pressed", String(state.view === "result"));
  $("frame-info").textContent = state.frame
    ? `${state.frame.name} · ${state.frame.canvas.width} × ${state.frame.canvas.height}`
    : "等待采集";
  $("camera-state").textContent = state.camera
    ? `${state.camera.label} · ${video.videoWidth || "…"} × ${video.videoHeight || "…"}`
    : "摄像头关闭";
}

function controls() {
  const ready = state.models[modelSelect.value]?.ready;
  const occupied = state.busy || state.opening || !!state.job;
  const valid = validCounts(expected());
  $("open").disabled = occupied;
  $("close").disabled = !state.camera && !state.opening;
  deviceSelect.disabled = occupied;
  $("resolution").disabled = occupied;
  $("upload").disabled = occupied;
  modelSelect.disabled = (state.busy && !state.job) || state.job?.type === "measure";
  $("capture").disabled = occupied || !state.camera || !ready || !valid;
  $("live").disabled = occupied || !state.camera || !ready || !valid;
  $("rerun").disabled = occupied || !state.frame || !ready || !valid;
  $("stop").disabled = !state.job;
  $("benchmark").disabled = occupied || !ready || !state.camera || !valid;
  $("photo").disabled = !state.frame;
  $("result-image").disabled = !state.result;
  $("save").disabled = !state.result;
  $("csv").disabled = !state.result?.counts || !valid;
  $("latency").disabled = !state.records.length;
  $("latency-summary").disabled = !state.records.some(r => r.source === "camera_new_frame");
  $("view-camera").disabled = !state.camera;
  $("view-result").disabled = !state.frame;
  for (const input of countInputs) input.disabled = state.job?.type === "measure";
}

async function listCameras(selected) {
  if (!navigator.mediaDevices) return;
  const devices = (await navigator.mediaDevices.enumerateDevices())
    .filter(d => d.kind === "videoinput" && d.deviceId);
  deviceSelect.replaceChildren(new Option("默认摄像头", ""));
  for (const [i, device] of devices.entries()) {
    deviceSelect.add(new Option(device.label || `摄像头 ${i + 1}`, device.deviceId));
  }
  const preferred = selected || devices.find(d => /camo/i.test(d.label))?.deviceId;
  if (devices.some(d => d.deviceId === preferred)) deviceSelect.value = preferred;
}

let cameraRequest = 0;
function closeCamera() {
  cameraRequest++;
  stopLoop();
  const old = state.camera;
  state.camera = null;
  old?.stream.getTracks().forEach(track => track.stop());
  video.srcObject = null;
  state.view = state.frame ? "result" : "camera";
  renderView();
  controls();
}

async function openCamera() {
  closeCamera();
  const request = cameraRequest;
  state.opening = true;
  controls();
  try {
    if (!navigator.mediaDevices?.getUserMedia || !video.requestVideoFrameCallback) {
      throw Error("请在最新版 Chrome 或 Edge 打开本机检查台。");
    }
    const [width, height] = $("resolution").value.split("x").map(Number);
    const constraints = {width: {ideal: width}, height: {ideal: height}, frameRate: {ideal: 30}};
    if (deviceSelect.value) constraints.deviceId = {exact: deviceSelect.value};
    const stream = await navigator.mediaDevices.getUserMedia({video: constraints, audio: false});
    if (request !== cameraRequest) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    const track = stream.getVideoTracks()[0];
    state.camera = {stream, label: track.label || "摄像头", presented: -1};
    track.addEventListener("ended", () => {
      if (state.camera?.stream !== stream) return;
      closeCamera();
      notice("摄像头已断开，请重新选择设备后打开。", true);
    }, {once: true});
    state.view = "camera";
    video.srcObject = stream;
    renderView();
    await video.play();
    if (request !== cameraRequest) return;
    await listCameras(track.getSettings().deviceId);
    notice("摄像头已打开。调整画面后点击拍照检测或连续检测。");
  } catch (error) {
    if (request === cameraRequest) {
      closeCamera();
      notice(`摄像头打开失败。请检查浏览器相机权限及 Camo Studio 取景。${error.message}`, true);
    }
  } finally {
    state.opening = false;
    renderView();
    controls();
  }
}

function nextFrame() {
  const camera = state.camera;
  if (!camera) return Promise.reject(Error("请先打开摄像头。"));
  return new Promise((resolve, reject) => {
    let handle;
    const timeout = setTimeout(() => {
      video.cancelVideoFrameCallback(handle);
      reject(Error("未收到新画面，请检查摄像头连接并保持检查台在前台。"));
    }, 3500);
    function receive(_now, metadata) {
      if (state.camera !== camera) {
        clearTimeout(timeout);
        reject(Error("摄像头已关闭或切换。"));
        return;
      }
      if (metadata.presentedFrames <= camera.presented || !video.videoWidth) {
        handle = video.requestVideoFrameCallback(receive);
        return;
      }
      clearTimeout(timeout);
      const start = performance.now();
      camera.presented = metadata.presentedFrames;
      const image = document.createElement("canvas");
      image.width = video.videoWidth;
      image.height = video.videoHeight;
      image.getContext("2d").drawImage(video, 0, 0);
      const time = new Date().toISOString();
      const id = `${time}-${++state.frameNumber}`;
      resolve({canvas: image, blob: null, id, name: "新摄像头帧", source: "camera", start,
        time, camera: camera.label, presentedFrames: camera.presented});
    }
    handle = video.requestVideoFrameCallback(receive);
  });
}

function canvasBlob(image, type = "image/jpeg") {
  return new Promise((resolve, reject) => {
    image.toBlob(blob => blob ? resolve(blob) : reject(Error("画面编码失败。")), type, 0.95);
  });
}

async function analyze(source, job = null) {
  if (state.busy) return false;
  const model = modelSelect.value;
  const modelInfo = state.models[model];
  if (!modelInfo?.ready) {
    notice(modelInfo?.error || "模型未就绪。", true);
    return false;
  }
  const fresh = source === "camera_new_frame";
  let frame = fresh ? null : state.frame;
  const expectedAtStart = expected();
  const invoked = performance.now();
  const cameraName = state.camera?.label || "";
  let result = null;
  let status = "INPUT_ERROR";
  let errorText = "";
  state.busy = true;
  state.failure = false;
  controls();
  if (!job || job.type === "measure") notice("正在检测…");
  try {
    if (fresh) frame = await nextFrame();
    if (!frame) throw Error("请先拍照或打开本地照片。");
    frame.blob ??= await canvasBlob(frame.canvas);
    const response = await fetch("/predict?model=" + encodeURIComponent(model), {
      method: "POST", body: frame.blob, signal: AbortSignal.timeout(model === "stage3-20261202" ? 120_000 : 25_000),
    });
    const payload = await response.json();
    if (!response.ok) {
      status = payload.status || "INFERENCE_ERROR";
      throw Error(payload.error || "模型未返回预测。");
    }
    if (payload.kind === "objects" && (payload.width !== frame.canvas.width || payload.height !== frame.canvas.height)) {
      status = "INPUT_ERROR";
      throw Error("图片方向或尺寸与检测结果不一致，请用相机重新拍摄或转换成普通 JPEG。");
    }
    result = payload;
    status = modelSelect.value === model ? classDecision(result, expectedAtStart).status : "DISPLAY_SKIPPED";
    if (modelSelect.value === model) {
      state.frame = frame;
      state.result = result;
      if (!job || job.completed === 0) state.view = "result";
      renderView();
      renderDecision();
    }
  } catch (error) {
    errorText = error.message;
    if (!frame) status = "CAPTURE_ERROR";
    if (modelSelect.value === model) {
      state.frame = frame || state.frame;
      state.result = null;
      state.failure = true;
      if (frame) state.view = "result";
      renderView();
      renderDecision();
      notice(errorText, true);
    }
  } finally {
    const elapsed = +(performance.now() - (fresh && frame ? frame.start : invoked)).toFixed(2);
    const chosen = classDecision(result, expectedAtStart);
    state.records.push({
      time: frame?.time || new Date().toISOString(), frame_id: frame?.id || "",
      source: fresh && !frame ? "camera_error" : source,
      model, version: modelInfo.version, camera: frame?.camera || (fresh ? cameraName : ""),
      presented_frame: frame?.presentedFrames ?? "",
      width: frame?.canvas.width ?? "", height: frame?.canvas.height ?? "",
      processing_ms: result?.processing_ms ?? "", end_to_end_ms: status === "OK" ? elapsed : "",
      status, decision: status === "OK" ? chosen.label : null, error: errorText,
    });
    if (result && modelSelect.value === model) {
      $("timing").textContent = `${fresh ? "新帧" : "照片"} ${elapsed.toFixed(0)} ms · 模型处理 ${result.processing_ms} ms`;
      if (!job) notice(`${modelInfo.label} 检测完成。`);
    } else if (modelSelect.value === model) {
      $("timing").textContent = "本次采集或检测未完成。";
    }
    state.busy = false;
    renderHistory();
    controls();
  }
  return !!frame;
}

function stopLoop() {
  state.job = null;
  controls();
}

async function runLoop(type) {
  if (state.busy || !state.camera || state.job) return;
  if (type === "measure" && state.models[modelSelect.value]?.kind === "image" && expected().some(n => n !== 2)) {
    notice("用 HOG 或 ResNet18 测量时，请把五类目标的预期数量设为各 2 件。", true);
    return;
  }
  const job = {type, completed: 0};
  state.job = job;
  controls();
  while (state.job === job && state.camera) {
    const acquired = await analyze("camera_new_frame", job);
    if (!acquired || state.job !== job) break;
    job.completed++;
    if (type === "measure") {
      notice(`已采集 ${job.completed} / 20 个新帧。`);
      if (job.completed === 20) break;
    } else if (state.failure) {
      break;
    } else {
      notice("连续检测运行中。");
    }
  }
  if (state.job === job) stopLoop();
}

function delaySummaries() {
  const groups = new Map();
  for (const row of state.records) {
    if (row.source !== "camera_new_frame") continue;
    const {model, version, camera, width, height} = row;
    const key = JSON.stringify([model, version, camera, width, height]);
    if (!groups.has(key)) groups.set(key, {model, version, camera, width, height, tried: 0, times: []});
    const group = groups.get(key);
    group.tried++;
    if (row.status === "OK") group.times.push(row.end_to_end_ms);
  }
  return Array.from(groups.values(), ({times, ...group}) => {
    times.sort((a, b) => a - b);
    const n = times.length;
    return {...group, valid: n,
      median_ms: n ? +((times[Math.floor((n - 1) / 2)] + times[Math.floor(n / 2)]) / 2).toFixed(2) : null,
      p95_ms: n ? times[Math.ceil(n * .95) - 1] : null};
  });
}

function renderHistory() {
  $("history").replaceChildren(...delaySummaries().map(item => {
    const line = document.createElement("p");
    line.textContent = `${state.models[item.model]?.label} · ${item.width} × ${item.height} · ${item.valid}/${item.tried} 有效新帧`;
    if (item.valid) line.textContent += ` · 中位数 ${item.median_ms} ms / P95 ${item.p95_ms} ms`;
    return line;
  }));
}

function download(name, data, type) {
  const url = URL.createObjectURL(data instanceof Blob ? data : new Blob([data], {type}));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportCSV(file, columns, rows) {
  const line = fields => fields.map(value => '"' + String(value ?? "").replaceAll('"', '""') + '"').join(",");
  download(file, "\uFEFF" + [line(columns), ...rows.map(row => line(columns.map(c => row[c])))].join("\r\n"),
    "text/csv;charset=utf-8");
}

async function openFile(event) {
  const file = event.target.files[0];
  event.target.value = "";
  if (!file || state.busy) return;
  state.opening = true;
  controls();
  try {
    if (file.size > 32 * 1024 * 1024) throw Error("请选择不超过 32 MiB 的照片。");
    const bitmap = await createImageBitmap(file);
    const image = document.createElement("canvas");
    image.width = bitmap.width;
    image.height = bitmap.height;
    image.getContext("2d").drawImage(bitmap, 0, 0);
    bitmap.close();
    state.frame = {canvas: image, blob: file, name: file.name, id: file.name, source: "file",
      time: new Date().toISOString()};
    state.result = null;
    state.failure = false;
    state.view = "result";
    renderView();
    renderDecision();
    state.opening = false;
    await analyze("file");
  } catch (error) {
    notice("打开照片失败。" + error.message, true);
  } finally {
    state.opening = false;
    controls();
  }
}

$("open").onclick = openCamera;
$("close").onclick = () => { closeCamera(); notice("摄像头已关闭。"); };
deviceSelect.onchange = () => { if (state.camera) void openCamera(); };
$("resolution").onchange = () => { if (state.camera) void openCamera(); };
$("capture").onclick = () => analyze("camera_new_frame");
$("rerun").onclick = () => analyze("image_reuse");
$("live").onclick = () => runLoop("live");
$("benchmark").onclick = () => runLoop("measure");
$("stop").onclick = () => { stopLoop(); notice("已停止连续采集，正在处理的画面会返回结果。"); };
$("upload").onchange = openFile;
$("rows").oninput = () => { renderDecision(); controls(); };
$("view-camera").onclick = () => { state.view = "camera"; renderView(); };
$("view-result").onclick = () => { state.view = "result"; renderView(); };
modelSelect.onchange = () => {
  state.result = null;
  state.failure = false;
  renderDecision();
  renderView();
  controls();
  if (state.frame && !state.job && state.models[modelSelect.value]?.ready) void analyze("image_reuse");
};
$("photo").onclick = async () => {
  const frame = state.frame;
  if (!frame) return;
  if (frame.source === "file") download(frame.name, frame.blob);
  else download("camera-" + frame.id.replaceAll(":", "-") + ".jpg", frame.blob ?? await canvasBlob(frame.canvas));
};
$("result-image").onclick = async () => {
  drawFrame();
  download("stage2-detections.png", await canvasBlob(canvas, "image/png"));
};
$("save").onclick = () => {
  const current = classDecision(state.result, expected());
  download("stage2-result.json", JSON.stringify({
    frame_id: state.frame.id, source: state.frame.source, expected_counts: expected(),
    ...state.result, status: current.status, decision: current.label, score: current.score,
    environment: state.environment, camera: state.frame.camera ?? null,
  }, null, 2), "application/json");
};
$("csv").onclick = () => {
  const result = state.result;
  const requirements = [0, ...expected()];
  exportCSV("stage2-counts.csv", ["frame_id", "class_id", "class_name", "observed_count", "expected_count", "difference"],
    result.counts.map((n, i) => ({frame_id: state.frame.id, class_id: i, class_name: classLabels[i],
      observed_count: n, expected_count: requirements[i], difference: n - requirements[i]})));
};
$("latency").onclick = () => exportCSV("stage2-live-latency.csv", [
  "time", "frame_id", "source", "model", "version", "camera", "presented_frame", "width", "height",
  "processing_ms", "end_to_end_ms", "status", "decision", "error",
], state.records);
$("latency-summary").onclick = () => exportCSV("stage2-live-summary.csv",
  ["model", "version", "camera", "width", "height", "valid", "tried", "median_ms", "p95_ms"], delaySummaries());
window.addEventListener("pagehide", () => state.camera?.stream.getTracks().forEach(track => track.stop()));
window.addEventListener("resize", () => { if (state.view === "result") drawFrame(); });
navigator.mediaDevices?.addEventListener("devicechange", () => listCameras(deviceSelect.value).catch(() => {}));
listCameras("").catch(() => {});
fetch("/models").then(response => {
  if (!response.ok) throw Error("模型服务未就绪。");
  return response.json();
}).then(({models, environment, reference_counts}) => {
  state.models = models;
  state.environment = environment;
  const ready = Object.values(models).filter(model => model.ready).length;
  $("model-health").textContent = `${ready}/${Object.keys(models).length} 模型就绪 · 本机 CPU`;
  const missing = Object.values(models).filter(model => !model.ready);
  if (missing.length) notice(missing.map(model => `${model.label}：${model.error || "未就绪"}`).join("。"), true);
  modelSelect.replaceChildren(...Object.entries(models).map(([id, model]) => {
    const option = new Option(model.label, id);
    option.disabled = !model.ready;
    return option;
  }));
  if (models.baseline3?.ready) modelSelect.value = "baseline3";
  if (models["stage3-20261202"]) {
    document.querySelector(".course").textContent = "GROUP 05 / STAGE 3";
    document.title = "最新模型 · 现场检查台";
  }
  if (!models[modelSelect.value]?.ready) modelSelect.value = Object.keys(models).find(key => models[key].ready) || "";
  countInputs.forEach((input, i) => { input.value = reference_counts[String(i + 1)]; });
  renderDecision();
  controls();
}).catch(error => notice("模型服务连接失败。" + error.message, true));
renderDecision();
renderView();
controls();
