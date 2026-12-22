/**
 * Executive Biometric Access Control — Real-Time SSE & WebRTC Controller
 *
 * Key upgrades:
 *  - Native Server-Sent Events (EventSource `/api/stream`) for zero-lag real-time
 *    telemetry, live 15-second per-person cooldown countdowns, and immediate
 *    server-disconnect detection.
 *  - Instant dark "WEBCAM IS OFF" screen on CTRL+C / server stop or camera
 *    power-off, with automatic reconnection when the server returns.
 *  - One-click Camera Power Toggle (`POST /api/camera/toggle` or WebRTC stop).
 *  - Pixel-accurate WebRTC 60 FPS EMA bounding-box overlay (`object-fit: contain`).
 *  - Guided 1-click 3-angle auto-enrollment modal + 3-photo upload fallback.
 */

(() => {
  const EMA_ALPHA = 0.32;
  const DEVICE_POLL_MS = 260;

  // DOM References (verified against templates/index.html)
  const viewport = document.getElementById("viewport");
  const hostStreamImg = document.getElementById("hostStreamImg");
  const deviceVideo = document.getElementById("deviceVideo");
  const overlayCanvas = document.getElementById("overlayCanvas");
  const viewportPill = document.getElementById("viewportPill");
  const viewportPillText = document.getElementById("viewportPillText");
  const viewportNotice = document.getElementById("viewportNotice");
  const offlineOverlay = document.getElementById("offlineOverlay");
  const offlineTitle = document.getElementById("offlineTitle");
  const offlineSubtitle = document.getElementById("offlineSubtitle");

  const btnSourceHost = document.getElementById("btnSourceHost");
  const btnSourceDevice = document.getElementById("btnSourceDevice");
  const btnCameraPower = document.getElementById("btnCameraPower");

  const camDot = document.getElementById("camDot");
  const camLabel = document.getElementById("camLabel");
  const fpsBadge = document.getElementById("fpsBadge");

  const telemetryCard = document.getElementById("telemetryCard");
  const gateBadge = document.getElementById("gateBadge");
  const verdictTitle = document.getElementById("verdictTitle");
  const verdictIdentity = document.getElementById("verdictIdentity");
  const cooldownBadge = document.getElementById("cooldownBadge");
  const cooldownText = document.getElementById("cooldownText");
  const livenessValue = document.getElementById("livenessValue");
  const livenessBar = document.getElementById("livenessBar");
  const similarityValue = document.getElementById("similarityValue");
  const similarityBar = document.getElementById("similarityBar");
  const telemetryDetail = document.getElementById("telemetryDetail");

  const usersList = document.getElementById("usersList");
  const userCountBadge = document.getElementById("userCountBadge");

  const auditLogBody = document.getElementById("auditLogBody");
  const logSearchInput = document.getElementById("logSearchInput");
  const logCountBadge = document.getElementById("logCountBadge");

  // Enrollment Modal DOM
  const enrollModal = document.getElementById("enrollModal");
  const openEnrollBtn = document.getElementById("openEnrollBtn");
  const closeEnrollBtn = document.getElementById("closeEnrollBtn");
  const guidedNameInput = document.getElementById("guidedName");
  const startAutoEnrollBtn = document.getElementById("startAutoEnrollBtn");
  const countdownBox = document.getElementById("countdownBox");
  const countdownNum = document.getElementById("countdownNum");
  const countdownPrompt = document.getElementById("countdownPrompt");
  const enrollFeedback = document.getElementById("enrollFeedback");
  const uploadForm = document.getElementById("uploadForm");
  const uploadSubmitBtn = document.getElementById("uploadSubmitBtn");

  const poseButtons = {
    front: document.getElementById("poseFront"),
    left: document.getElementById("poseLeft"),
    right: document.getElementById("poseRight"),
  };

  // Runtime State
  let cameraMode = "host"; // "host" | "device"
  let serverConnected = false;
  let hostCameraEnabled = true;
  let deviceCameraEnabled = false;
  let sseSource = null;
  let sseReconnectTimer = null;
  let hostStreamActive = false;

  let deviceStream = null;
  let deviceLoopTimer = null;
  let deviceAnalyzing = false;
  let allRecentLogs = [];
  let lastUsersCount = -1;

  // Client-side EMA box state for WebRTC device mode
  let targetBoxes = [];
  let smoothedBoxes = [];
  let lastBoxTimestamp = 0;
  let latestDeviceState = "idle";
  let sourceFrameSize = { w: 640, h: 480 };
  let rafId = null;

  const captureCanvas = document.createElement("canvas");
  const captureCtx = captureCanvas.getContext("2d");

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function setStateClass(el, state) {
    if (!el) return;
    el.classList.remove("state-granted", "state-denied", "state-warning", "state-idle");
    el.classList.add(`state-${state || "idle"}`);
  }

  function showNotice(msg) {
    if (!msg) {
      viewportNotice.classList.add("hidden");
      viewportNotice.textContent = "";
      return;
    }
    viewportNotice.textContent = msg;
    viewportNotice.classList.remove("hidden");
  }

  function showEnrollFeedback(type, msg) {
    if (!msg) {
      enrollFeedback.classList.add("hidden");
      return;
    }
    enrollFeedback.className = `feedback ${type}`;
    enrollFeedback.textContent = msg;
    enrollFeedback.classList.remove("hidden");
  }

  // ------------------------------------------------------------------------
  // Offline Screen & Camera Power Button Helpers
  // ------------------------------------------------------------------------
  function showOfflineScreen(title, subtitle) {
    offlineTitle.textContent = title || "WEBCAM IS OFF";
    offlineSubtitle.textContent = subtitle || "Camera is currently inactive.";
    offlineOverlay.classList.remove("hidden");
    viewportPill.classList.add("hidden");
  }

  function hideOfflineScreen() {
    offlineOverlay.classList.add("hidden");
    viewportPill.classList.remove("hidden");
  }

  function stopHostImgStream() {
    hostStreamActive = false;
    hostStreamImg.classList.add("hidden");
    hostStreamImg.removeAttribute("src");
  }

  function startHostImgStream() {
    if (hostStreamActive) return;
    hostStreamActive = true;
    hostStreamImg.src = `/video_feed?t=${Date.now()}`;
    hostStreamImg.classList.remove("hidden");
    hideOfflineScreen();
  }

  function updatePowerButtonUI(isOn) {
    if (isOn) {
      btnCameraPower.textContent = "Turn Off Camera";
      btnCameraPower.classList.remove("is-off");
    } else {
      btnCameraPower.textContent = "Start Camera";
      btnCameraPower.classList.add("is-off");
    }
  }

  function handleServerDisconnected() {
    serverConnected = false;
    stopHostImgStream();
    if (cameraMode === "host") {
      showOfflineScreen(
        "WEBCAM IS OFF",
        "Server Disconnected — Reconnecting automatically..."
      );
    }
    setStateClass(viewport, "idle");
    setStateClass(telemetryCard, "idle");
    camDot.className = "dot offline";
    camLabel.textContent = "SERVER DISCONNECTED";
    fpsBadge.textContent = "-- FPS";
    gateBadge.textContent = "OFFLINE";
    verdictTitle.textContent = "WEBCAM IS OFF — Server Disconnected";
    verdictIdentity.textContent = "Waiting for Flask server to come back online...";
    cooldownBadge.classList.add("hidden");
    livenessValue.textContent = "OFFLINE";
    livenessBar.style.width = "0%";
    similarityValue.textContent = "--";
    similarityBar.style.width = "0%";
    telemetryDetail.textContent = "Connection lost (CTRL+C or server stopped). Auto-reconnecting...";
  }

  // If the MJPEG <img> drops unexpectedly, immediately hide any frozen frame
  hostStreamImg.addEventListener("error", () => {
    if (cameraMode === "host" && hostStreamActive) {
      stopHostImgStream();
      showOfflineScreen(
        "WEBCAM IS OFF",
        serverConnected
          ? "Video stream interrupted — reconnecting..."
          : "Server Disconnected — Reconnecting automatically..."
      );
    }
  });

  // ------------------------------------------------------------------------
  // Real-Time Telemetry & Audit Log Rendering
  // ------------------------------------------------------------------------
  function updateTelemetryUI(data) {
    const state = data.state || "idle";
    latestDeviceState = state;
    setStateClass(telemetryCard, state);
    setStateClass(viewport, state);

    const statusText = data.status || "NO FACE DETECTED";
    verdictTitle.textContent = statusText;
    viewportPillText.textContent = statusText;

    if (data.standby) {
      gateBadge.textContent = "STANDBY";
    } else if (!data.camera_enabled && cameraMode === "host") {
      gateBadge.textContent = "CAMERA OFF";
    } else {
      gateBadge.textContent =
        state === "granted" ? "GRANTED" :
        state === "denied"  ? "BLOCKED" :
        state === "warning" ? "SCANNING" : "STANDBY";
    }

    // Verified identity line
    if (data.granted && data.name) {
      verdictIdentity.innerHTML =
        `Verified Employee: <strong>${escapeHtml(data.name)}</strong>` +
        (data.adaptive_saved ? ` <span class="tag adaptive">+Adaptive Learned</span>` : "");
    } else if (data.standby) {
      verdictIdentity.textContent = "Low-CPU proximity standby — move into view to resume";
    } else if (data.name) {
      verdictIdentity.innerHTML = `Closest Candidate: <strong>${escapeHtml(data.name)}</strong> (Below security gate)`;
    } else {
      verdictIdentity.textContent = "Awaiting live single-person verification";
    }

    // Live per-person 15-second cooldown countdown badge
    const cdSec = Number(data.cooldown_remaining_sec || 0);
    if (data.granted && cdSec > 0) {
      cooldownText.textContent = `Door Unlocked — Cooldown: ${cdSec}s`;
      cooldownBadge.classList.remove("hidden");
    } else {
      cooldownBadge.classList.add("hidden");
    }

    // Liveness Confidence Bar
    const liveness = data.liveness || "PENDING";
    const score = data.antispoof_score;
    if (score !== null && score !== undefined) {
      const pct = Math.max(0, Math.min(100, Math.round(Number(score) * 100)));
      livenessValue.textContent = `${liveness} (${pct}%)`;
      livenessBar.style.width = `${pct}%`;
      livenessBar.className = "meter-fill " + (liveness === "REAL" ? "ok" : "bad");
    } else {
      livenessValue.textContent = liveness;
      livenessBar.style.width =
        liveness === "PENDING" || liveness === "STANDBY" || liveness === "OFFLINE"
          ? "0%"
          : "100%";
      livenessBar.className = "meter-fill " + (
        liveness === "REAL" ? "ok" :
        liveness.includes("SPOOF") || liveness.includes("BLOCKED") ? "bad" : "warn"
      );
    }

    // Identity Match Similarity % Bar
    if (data.similarity_pct !== null && data.similarity_pct !== undefined) {
      const sim = Math.max(0, Math.min(100, Number(data.similarity_pct)));
      const distStr =
        data.distance_score !== null && data.distance_score !== undefined
          ? Number(data.distance_score).toFixed(3)
          : "--";
      similarityValue.textContent = `${sim.toFixed(1)}% (cos ${distStr} / <= ${Number(data.threshold).toFixed(2)})`;
      similarityBar.style.width = `${sim}%`;
      similarityBar.className = "meter-fill " + (data.granted ? "ok" : "bad");
    } else {
      similarityValue.textContent = "--";
      similarityBar.style.width = "0%";
      similarityBar.className = "meter-fill";
    }

    telemetryDetail.textContent = data.detail || "Monitoring live biometric feed...";

    // Sync Host Camera status, stream visibility & power button
    if (cameraMode === "host") {
      hostCameraEnabled = Boolean(data.camera_enabled);
      updatePowerButtonUI(hostCameraEnabled);

      if (data.camera_enabled && data.camera_online) {
        camDot.className = "dot live";
        camLabel.textContent = data.standby
          ? `HOST CAM ${data.camera_index} • STANDBY`
          : `HOST CAM ${data.camera_index} • LIVE`;
        fpsBadge.textContent = `${Number(data.fps || 0).toFixed(1)} FPS`;
        startHostImgStream();
      } else {
        stopHostImgStream();
        camDot.className = "dot offline";
        camLabel.textContent = data.camera_enabled ? "HOST CAMERA OFFLINE" : "CAMERA PAUSED";
        fpsBadge.textContent = "0.0 FPS";
        showOfflineScreen(
          "WEBCAM IS OFF",
          data.camera_enabled
            ? "Host webcam unavailable — click 'This Device Camera' or Start Camera."
            : "Camera paused — click 'Start Camera' to resume live scanning."
        );
      }
    } else {
      updatePowerButtonUI(deviceCameraEnabled);
      camDot.className = deviceStream ? "dot live" : "dot offline";
      camLabel.textContent = deviceStream ? "DEVICE CAMERA • LIVE" : "DEVICE CAMERA OFF";
      fpsBadge.textContent = deviceStream ? "30+ FPS (WebRTC)" : "0.0 FPS";
    }

    if (Array.isArray(data.recent_logs)) {
      allRecentLogs = data.recent_logs;
      renderAuditLogs();
    }

    if (
      data.adaptive_saved ||
      (typeof data.registered_users_count === "number" &&
        data.registered_users_count !== lastUsersCount)
    ) {
      lastUsersCount = data.registered_users_count;
      fetchUsers();
    }
  }

  function renderAuditLogs() {
    const query = (logSearchInput.value || "").trim().toLowerCase();
    const filtered = query
      ? allRecentLogs.filter(
          (row) =>
            (row.name || "").toLowerCase().includes(query) ||
            (row.timestamp || "").toLowerCase().includes(query) ||
            (row.status || "").toLowerCase().includes(query)
        )
      : allRecentLogs;

    logCountBadge.textContent = `${filtered.length} ${filtered.length === 1 ? "entry" : "entries"}`;

    if (!filtered.length) {
      auditLogBody.innerHTML = `<tr><td colspan="4" class="empty-state">${
        query ? "No log entries match your filter." : "No access entries logged yet."
      }</td></tr>`;
      return;
    }

    auditLogBody.innerHTML = filtered
      .map(
        (row) => `
      <tr>
        <td>${escapeHtml(row.timestamp)}</td>
        <td><strong>${escapeHtml(row.name)}</strong></td>
        <td>${escapeHtml(row.distance_score)}</td>
        <td><span class="tag ok">${escapeHtml(row.status)}</span></td>
      </tr>`
      )
      .join("");
  }

  logSearchInput.addEventListener("input", renderAuditLogs);

  async function fetchUsers() {
    try {
      const res = await fetch("/api/users", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      const users = data.users || [];
      lastUsersCount = users.length;
      userCountBadge.textContent = `${users.length} ${users.length === 1 ? "employee" : "employees"}`;

      if (!users.length) {
        usersList.innerHTML =
          '<div class="empty-state">No employees enrolled yet. Click <strong>+ Enroll Employee</strong> above.</div>';
        return;
      }

      usersList.innerHTML = users
        .map((u) => {
          const baseTags = (u.base_angles || [])
            .map((a) => `<span class="tag ${u.complete ? "ok" : ""}">${escapeHtml(a)}</span>`)
            .join("");
          const adaptiveTag =
            u.adaptive_count > 0
              ? `<span class="tag adaptive">+${u.adaptive_count} Adaptive</span>`
              : "";
          return `
          <div class="user-row">
            <span class="user-name">${escapeHtml(u.name)}</span>
            <div class="tag-group">${baseTags}${adaptiveTag}</div>
          </div>`;
        })
        .join("");
    } catch {
      usersList.innerHTML = '<div class="empty-state">Failed to load registered employees.</div>';
    }
  }

  // ------------------------------------------------------------------------
  // Real-Time Server-Sent Events (SSE) Connection (/api/stream)
  // ------------------------------------------------------------------------
  function connectSSE() {
    if (sseSource) {
      sseSource.close();
      sseSource = null;
    }
    clearTimeout(sseReconnectTimer);

    const es = new EventSource("/api/stream");
    sseSource = es;

    es.onopen = () => {
      const wasDisconnected = !serverConnected;
      serverConnected = true;
      if (wasDisconnected) {
        fetchUsers();
      }
    };

    es.onmessage = (event) => {
      serverConnected = true;
      try {
        const data = JSON.parse(event.data);
        if (cameraMode === "host") {
          updateTelemetryUI(data);
        } else if (Array.isArray(data.recent_logs)) {
          allRecentLogs = data.recent_logs;
          renderAuditLogs();
        }
      } catch {
        // Ignore malformed heartbeat
      }
    };

    es.onerror = () => {
      handleServerDisconnected();
      if (sseSource) {
        sseSource.close();
        sseSource = null;
      }
      clearTimeout(sseReconnectTimer);
      sseReconnectTimer = setTimeout(connectSSE, 2000);
    };
  }

  // ------------------------------------------------------------------------
  // Host Server Webcam Mode & Power Toggle
  // ------------------------------------------------------------------------
  async function switchToHostMode() {
    stopDeviceCamera();
    cameraMode = "host";
    btnSourceHost.classList.add("active");
    btnSourceDevice.classList.remove("active");
    deviceVideo.classList.add("hidden");
    overlayCanvas.classList.add("hidden");
    showNotice("");

    try {
      await fetch("/api/source_mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "host" }),
      });
      const res = await fetch("/api/status", { cache: "no-store" });
      if (res.ok) {
        const data = await res.json();
        serverConnected = true;
        updateTelemetryUI(data);
      }
    } catch {
      handleServerDisconnected();
    }
  }

  btnCameraPower.addEventListener("click", async () => {
    btnCameraPower.disabled = true;
    try {
      if (cameraMode === "device") {
        if (deviceCameraEnabled) {
          stopDeviceCamera();
          deviceCameraEnabled = false;
          updatePowerButtonUI(false);
          camDot.className = "dot offline";
          camLabel.textContent = "DEVICE CAMERA OFF";
          fpsBadge.textContent = "0.0 FPS";
          showOfflineScreen(
            "WEBCAM IS OFF",
            "Device camera paused — click 'Start Camera' to resume."
          );
        } else {
          await startDeviceCameraStream();
        }
        return;
      }

      const desired = !hostCameraEnabled;
      const res = await fetch("/api/camera/toggle", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: desired }),
      });
      if (!res.ok) return;
      const data = await res.json();
      hostCameraEnabled = Boolean(data.camera_enabled);
      updatePowerButtonUI(hostCameraEnabled);
      if (!hostCameraEnabled) {
        stopHostImgStream();
        showOfflineScreen(
          "WEBCAM IS OFF",
          "Camera paused — click 'Start Camera' to resume live scanning."
        );
      } else if (data.camera_online) {
        startHostImgStream();
      }
    } catch {
      handleServerDisconnected();
    } finally {
      btnCameraPower.disabled = false;
    }
  });

  // ------------------------------------------------------------------------
  // Device Browser Camera Mode (WebRTC getUserMedia -> /api/analyze_frame)
  // ------------------------------------------------------------------------
  function captureDeviceFrameBase64() {
    if (!deviceVideo.videoWidth || !deviceVideo.videoHeight) return null;
    const w = 640;
    const h = Math.round((deviceVideo.videoHeight / deviceVideo.videoWidth) * w) || 480;
    captureCanvas.width = w;
    captureCanvas.height = h;
    captureCtx.drawImage(deviceVideo, 0, 0, w, h);
    sourceFrameSize = { w, h };
    return captureCanvas.toDataURL("image/jpeg", 0.82);
  }

  function getContainedVideoRect(canvasW, canvasH, srcW, srcH) {
    const videoAspect = srcW / Math.max(1, srcH);
    const canvasAspect = canvasW / Math.max(1, canvasH);
    let drawW, drawH, offsetX, offsetY;
    if (canvasAspect > videoAspect) {
      drawH = canvasH;
      drawW = drawH * videoAspect;
      offsetX = (canvasW - drawW) / 2;
      offsetY = 0;
    } else {
      drawW = canvasW;
      drawH = drawW / videoAspect;
      offsetX = 0;
      offsetY = (canvasH - drawH) / 2;
    }
    return { drawW, drawH, offsetX, offsetY };
  }

  function drawDeviceOverlayLoop() {
    if (cameraMode !== "device" || !deviceStream) return;
    const ctx = overlayCanvas.getContext("2d");
    const rect = overlayCanvas.getBoundingClientRect();
    const cw = Math.max(1, Math.round(rect.width));
    const ch = Math.max(1, Math.round(rect.height));
    if (overlayCanvas.width !== cw || overlayCanvas.height !== ch) {
      overlayCanvas.width = cw;
      overlayCanvas.height = ch;
    }

    ctx.clearRect(0, 0, cw, ch);

    const now = performance.now();
    if (now - lastBoxTimestamp > 1400) {
      targetBoxes = [];
      smoothedBoxes = [];
    }

    if (targetBoxes.length > 0) {
      if (smoothedBoxes.length !== targetBoxes.length) {
        smoothedBoxes = targetBoxes.map((b) => [...b]);
      } else {
        for (let i = 0; i < targetBoxes.length; i++) {
          for (let j = 0; j < 4; j++) {
            smoothedBoxes[i][j] =
              EMA_ALPHA * targetBoxes[i][j] + (1 - EMA_ALPHA) * smoothedBoxes[i][j];
          }
        }
      }

      const srcW = sourceFrameSize.w || 640;
      const srcH = sourceFrameSize.h || 480;
      const fit = getContainedVideoRect(cw, ch, srcW, srcH);
      const sx = fit.drawW / srcW;
      const sy = fit.drawH / srcH;

      const strokeColor =
        latestDeviceState === "granted" ? "#10b981" :
        latestDeviceState === "denied"  ? "#ef4444" :
        latestDeviceState === "warning" ? "#f59e0b" : "#94a3b8";

      for (const [bx, by, bw, bh] of smoothedBoxes) {
        const x = fit.offsetX + bx * sx;
        const y = fit.offsetY + by * sy;
        const w = bw * sx;
        const h = bh * sy;
        const corner = Math.max(14, Math.min(30, Math.min(w, h) * 0.22));

        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 1.2;
        ctx.strokeRect(x, y, w, h);

        ctx.lineWidth = 3.2;
        ctx.beginPath();
        ctx.moveTo(x, y + corner); ctx.lineTo(x, y); ctx.lineTo(x + corner, y);
        ctx.moveTo(x + w - corner, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + corner);
        ctx.moveTo(x, y + h - corner); ctx.lineTo(x, y + h); ctx.lineTo(x + corner, y + h);
        ctx.moveTo(x + w - corner, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - corner);
        ctx.stroke();
      }
    }

    rafId = requestAnimationFrame(drawDeviceOverlayLoop);
  }

  async function analyzeOneDeviceFrame() {
    if (cameraMode !== "device" || !deviceStream || deviceAnalyzing) return;
    const dataUrl = captureDeviceFrameBase64();
    if (!dataUrl) return;
    deviceAnalyzing = true;
    try {
      const res = await fetch("/api/analyze_frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrl }),
      });
      if (!res.ok) return;
      const data = await res.json();
      if (data.frame_width && data.frame_height) {
        sourceFrameSize = { w: data.frame_width, h: data.frame_height };
      }
      targetBoxes = Array.isArray(data.boxes) ? data.boxes : [];
      lastBoxTimestamp = performance.now();
      updateTelemetryUI(data);
    } catch {
      handleServerDisconnected();
    } finally {
      deviceAnalyzing = false;
    }
  }

  function stopDeviceCamera() {
    clearInterval(deviceLoopTimer);
    deviceLoopTimer = null;
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (deviceStream) {
      deviceStream.getTracks().forEach((t) => t.stop());
      deviceStream = null;
    }
    deviceVideo.srcObject = null;
    targetBoxes = [];
    smoothedBoxes = [];
  }

  async function startDeviceCameraStream() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showNotice(
        "Browser camera access requires localhost or HTTPS (iOS/Android security rule). " +
        "Use 'Host Webcam' mode over plain HTTP LAN, or open over localhost / HTTPS."
      );
      showOfflineScreen("WEBCAM IS OFF", "Browser camera requires localhost or HTTPS.");
      camDot.className = "dot offline";
      camLabel.textContent = "WEBRTC REQUIRES HTTPS";
      deviceCameraEnabled = false;
      updatePowerButtonUI(false);
      return;
    }

    try {
      deviceStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      deviceVideo.srcObject = deviceStream;
      await deviceVideo.play();
      deviceCameraEnabled = true;
      updatePowerButtonUI(true);
      showNotice("");
      hideOfflineScreen();
      drawDeviceOverlayLoop();
      deviceLoopTimer = setInterval(analyzeOneDeviceFrame, DEVICE_POLL_MS);
    } catch (err) {
      deviceCameraEnabled = false;
      updatePowerButtonUI(false);
      showNotice(`Could not start this device's camera: ${err.message || err}`);
      showOfflineScreen("WEBCAM IS OFF", "Camera permission denied or unavailable.");
      camDot.className = "dot offline";
      camLabel.textContent = "CAMERA PERMISSION DENIED";
    }
  }

  async function switchToDeviceMode() {
    cameraMode = "device";
    btnSourceDevice.classList.add("active");
    btnSourceHost.classList.remove("active");
    stopHostImgStream();
    deviceVideo.classList.remove("hidden");
    overlayCanvas.classList.remove("hidden");

    try {
      await fetch("/api/source_mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "device" }),
      });
    } catch {}

    await startDeviceCameraStream();
  }

  btnSourceHost.addEventListener("click", switchToHostMode);
  btnSourceDevice.addEventListener("click", switchToDeviceMode);

  // ------------------------------------------------------------------------
  // Guided 1-Click 3-Angle Enrollment Modal
  // ------------------------------------------------------------------------
  function resetPoseUI() {
    Object.values(poseButtons).forEach((btn) => {
      btn.classList.remove("active", "done");
      btn.querySelector(".pose-status").textContent = "Pending";
    });
    countdownBox.classList.add("hidden");
    showEnrollFeedback("", "");
  }

  openEnrollBtn.addEventListener("click", () => {
    resetPoseUI();
    enrollModal.classList.remove("hidden");
    guidedNameInput.focus();
  });

  closeEnrollBtn.addEventListener("click", () => {
    enrollModal.classList.add("hidden");
  });

  enrollModal.addEventListener("click", (e) => {
    if (e.target === enrollModal) enrollModal.classList.add("hidden");
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.tab;
      document.getElementById("tabGuided").classList.toggle("hidden", target !== "guided");
      document.getElementById("tabUpload").classList.toggle("hidden", target !== "upload");
      showEnrollFeedback("", "");
    });
  });

  async function captureSingleAngle(name, angle) {
    if (cameraMode === "device") {
      if (!deviceStream) {
        return { ok: false, error: "Device camera is off. Click 'Start Camera' or switch to Host Webcam." };
      }
      const imgData = captureDeviceFrameBase64();
      if (!imgData) {
        return { ok: false, error: "Camera frame not ready yet. Please try again." };
      }
      const res = await fetch("/api/register_frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, angle, image: imgData }),
      });
      return res.json();
    }

    const res = await fetch("/api/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, mode: "capture_angle", angle }),
    });
    return res.json();
  }

  function markCapturedAngles(angles) {
    (angles || []).forEach((a) => {
      if (poseButtons[a]) {
        poseButtons[a].classList.remove("active");
        poseButtons[a].classList.add("done");
        poseButtons[a].querySelector(".pose-status").textContent = "Captured";
      }
    });
  }

  Object.entries(poseButtons).forEach(([angle, btn]) => {
    btn.addEventListener("click", async () => {
      const name = guidedNameInput.value.trim();
      if (!name) {
        showEnrollFeedback("error", "Enter the employee's name first.");
        return;
      }
      btn.disabled = true;
      btn.classList.add("active");
      showEnrollFeedback("info", `Capturing '${angle}' pose and verifying live face...`);
      try {
        const data = await captureSingleAngle(name, angle);
        if (!data.ok) {
          btn.classList.remove("active");
          showEnrollFeedback("error", data.error || `Failed to capture '${angle}' pose.`);
          return;
        }
        markCapturedAngles(data.captured_angles);
        showEnrollFeedback("success", data.message || `Captured '${angle}' angle!`);
        fetchUsers();
      } catch {
        btn.classList.remove("active");
        showEnrollFeedback("error", "Network error while capturing pose.");
      } finally {
        btn.disabled = false;
      }
    });
  });

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  startAutoEnrollBtn.addEventListener("click", async () => {
    const name = guidedNameInput.value.trim();
    if (!name) {
      showEnrollFeedback("error", "Enter the employee's name to begin 3-angle enrollment.");
      return;
    }

    resetPoseUI();
    startAutoEnrollBtn.disabled = true;
    Object.values(poseButtons).forEach((b) => (b.disabled = true));
    countdownBox.classList.remove("hidden");

    const steps = [
      { angle: "front", prompt: "Step 1/3 — Look STRAIGHT at the camera" },
      { angle: "left",  prompt: "Step 2/3 — Turn your head slightly LEFT" },
      { angle: "right", prompt: "Step 3/3 — Turn your head slightly RIGHT" },
    ];

    try {
      for (const step of steps) {
        poseButtons[step.angle].classList.add("active");
        countdownPrompt.textContent = step.prompt;

        for (let count = 2; count >= 1; count--) {
          countdownNum.textContent = String(count);
          await sleep(650);
        }

        countdownNum.textContent = "CAPTURING";
        let result = null;
        for (let attempt = 0; attempt < 3; attempt++) {
          result = await captureSingleAngle(name, step.angle);
          if (result && result.ok) break;
          await sleep(450);
        }

        if (!result || !result.ok) {
          poseButtons[step.angle].classList.remove("active");
          countdownBox.classList.add("hidden");
          showEnrollFeedback(
            "error",
            `Stopped at '${step.angle}': ${(result && result.error) || "Capture failed."}`
          );
          return;
        }

        markCapturedAngles(result.captured_angles);
        showEnrollFeedback("info", result.message || `Captured '${step.angle}'`);
      }

      countdownBox.classList.add("hidden");
      showEnrollFeedback(
        "success",
        `Enrollment complete for '${name}' — CLAHE ArcFace gallery refreshed!`
      );
      fetchUsers();
    } catch {
      countdownBox.classList.add("hidden");
      showEnrollFeedback("error", "Unexpected error during guided auto-enrollment.");
    } finally {
      startAutoEnrollBtn.disabled = false;
      Object.values(poseButtons).forEach((b) => (b.disabled = false));
    }
  });

  if (uploadForm) {
    uploadForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      uploadSubmitBtn.disabled = true;
      showEnrollFeedback("info", "Validating 3 photos and indexing CLAHE ArcFace embeddings...");
      try {
        const formData = new FormData(uploadForm);
        const res = await fetch("/api/register", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          showEnrollFeedback("error", data.error || "Upload enrollment failed.");
          return;
        }
        showEnrollFeedback("success", data.message || "Employee enrolled!");
        uploadForm.reset();
        fetchUsers();
      } catch {
        showEnrollFeedback("error", "Network error while uploading enrollment photos.");
      } finally {
        uploadSubmitBtn.disabled = false;
      }
    });
  }

  // Boot Dashboard immediately via SSE + initial REST sync
  fetchUsers();
  connectSSE();
  switchToHostMode();
})();
