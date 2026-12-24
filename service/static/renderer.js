(() => {
  "use strict";

  // ===========================================================================
  // Configuration & Defaults (synced with GET /api/config)
  // ===========================================================================
  const config = {
    mode: "both",
    screen_width: 800,
    screen_height: 450,
    ground_y: 380,
    player_x: 80,
    player_w: 40,
    player_h_stand: 60,
    player_h_duck: 30,
    initial_speed: 7.0,
    max_speed: 16.0,
    retrain_every: 50,
  };

  // ===========================================================================
  // 3-Biome Palettes (ported faithfully from engine/src/renderer.cpp)
  // ===========================================================================
  const PALETTE_DAY = {
    skyTop: [74, 182, 232, 255],
    skyBottom: [252, 234, 182, 255],
    celestialCore: [255, 242, 148, 255],
    celestialGlow: [255, 220, 120, 75],
    cloud: [255, 252, 242, 210],
    mesa: [210, 142, 110, 255],
    duneFar: [230, 172, 108, 255],
    duneNear: [214, 148, 84, 255],
    groundRim: [92, 58, 36, 255],
    groundTop: [234, 188, 120, 255],
    groundDeep: [192, 136, 78, 255],
    pebble: [148, 98, 54, 255],
    dust: [242, 212, 158, 210],
  };

  const PALETTE_DUSK = {
    skyTop: [56, 30, 94, 255],
    skyBottom: [255, 118, 72, 255],
    celestialCore: [255, 196, 92, 255],
    celestialGlow: [255, 110, 68, 95],
    cloud: [255, 174, 148, 185],
    mesa: [118, 54, 92, 255],
    duneFar: [164, 78, 96, 255],
    duneNear: [132, 58, 78, 255],
    groundRim: [58, 24, 44, 255],
    groundTop: [178, 98, 88, 255],
    groundDeep: [124, 58, 64, 255],
    pebble: [88, 38, 48, 255],
    dust: [238, 156, 132, 205],
  };

  const PALETTE_NIGHT = {
    skyTop: [10, 14, 34, 255],
    skyBottom: [40, 62, 114, 255],
    celestialCore: [232, 244, 255, 255],
    celestialGlow: [130, 195, 255, 65],
    cloud: [84, 110, 164, 135],
    mesa: [20, 30, 58, 255],
    duneFar: [32, 48, 84, 255],
    duneNear: [25, 38, 68, 255],
    groundRim: [15, 22, 40, 255],
    groundTop: [54, 74, 112, 255],
    groundDeep: [36, 50, 80, 255],
    pebble: [24, 34, 58, 255],
    dust: [148, 176, 218, 190],
  };

  const PALETTE_KEYS = Object.keys(PALETTE_DAY);

  function smoothstep01(t) {
    if (t <= 0) return 0;
    if (t >= 1) return 1;
    return t * t * (3 - 2 * t);
  }

  function lerpColor(a, b, t) {
    if (t <= 0) return a;
    if (t >= 1) return b;
    return [
      (a[0] + (b[0] - a[0]) * t) | 0,
      (a[1] + (b[1] - a[1]) * t) | 0,
      (a[2] + (b[2] - a[2]) * t) | 0,
      (a[3] + (b[3] - a[3]) * t) | 0,
    ];
  }

  function rgbaStr(c, alphaScale = 1) {
    const a = Math.max(0, Math.min(1, (c[3] / 255) * alphaScale));
    return `rgba(${c[0]},${c[1]},${c[2]},${a.toFixed(3)})`;
  }

  function blendPalette(a, b, rawT) {
    const t = smoothstep01(rawT);
    const out = {};
    for (let i = 0; i < PALETTE_KEYS.length; i++) {
      const k = PALETTE_KEYS[i];
      out[k] = lerpColor(a[k], b[k], t);
    }
    return out;
  }

  function sampleBiome(score) {
    const safeScore = Math.max(0, score || 0);
    const cycle = (safeScore / 2400.0) % 1.0;
    if (cycle < 0.333) {
      const local = cycle / 0.333;
      return {
        palette: blendPalette(PALETTE_DAY, PALETTE_DUSK, local),
        nightAlpha: 0.0,
        phaseName: local < 0.65 ? "DAY" : "DUSK",
      };
    } else if (cycle < 0.666) {
      const local = (cycle - 0.333) / 0.333;
      return {
        palette: blendPalette(PALETTE_DUSK, PALETTE_NIGHT, local),
        nightAlpha: smoothstep01(local),
        phaseName: local < 0.45 ? "DUSK" : "NIGHT",
      };
    } else {
      const local = (cycle - 0.666) / 0.334;
      return {
        palette: blendPalette(PALETTE_NIGHT, PALETTE_DAY, local),
        nightAlpha: 1.0 - smoothstep01(local),
        phaseName: local < 0.55 ? "NIGHT" : "DAWN",
      };
    }
  }

  // ===========================================================================
  // Crisp Pixel Sprites (/assets/*.png) + Offscreen Cyan Ghost Tinter
  // ===========================================================================
  const SPRITE_MANIFEST = {
    dinoRun1: "/assets/dino_run1.png",
    dinoRun2: "/assets/dino_run2.png",
    dinoJump: "/assets/dino_jump.png",
    dinoHurt: "/assets/dino_hurt.png",
    dinoDuck1: "/assets/dino_duck1.png",
    dinoDuck2: "/assets/dino_duck2.png",
    cactusSmall: "/assets/cactus_small.png",
    cactusLarge: "/assets/cactus_large.png",
    bird1: "/assets/bird1.png",
    bird2: "/assets/bird2.png",
  };

  const sprites = {};
  for (const [key, src] of Object.entries(SPRITE_MANIFEST)) {
    const img = new Image();
    img.src = src;
    sprites[key] = img;
  }

  function isSpriteReady(img) {
    return Boolean(img && img.complete && img.naturalWidth > 0);
  }

  // Reusable tiny offscreen canvas for tinting high-speed cyan afterimage ghost
  const ghostCanvas = document.createElement("canvas");
  ghostCanvas.width = 64;
  ghostCanvas.height = 72;
  const ghostCtx = ghostCanvas.getContext("2d");

  // ===========================================================================
  // DOM References
  // ===========================================================================
  const canvas = document.getElementById("game-canvas");
  const ctx = canvas.getContext("2d");

  const sparklineCanvas = document.getElementById("sparkline-canvas");
  const sparkCtx = sparklineCanvas ? sparklineCanvas.getContext("2d") : null;

  const dom = {
    connectionPill: document.getElementById("connection-pill"),
    connectionLabel: document.getElementById("connection-label"),
    modeSwitcher: document.getElementById("mode-switcher"),
    btnModeAi: document.getElementById("btn-mode-ai"),
    btnModeHuman: document.getElementById("btn-mode-human"),

    aiPanel: document.getElementById("ai-telemetry-panel"),
    humanPanel: document.getElementById("human-controls-panel"),

    genBadge: document.getElementById("gen-badge"),
    modelSource: document.getElementById("model-source"),
    retrainCounter: document.getElementById("retrain-counter"),
    retrainBarWrap: document.getElementById("retrain-bar-wrap"),
    retrainBarFill: document.getElementById("retrain-bar-fill"),
    cooldownTimer: document.getElementById("cooldown-timer"),
    cooldownBarWrap: document.getElementById("cooldown-bar-wrap"),
    cooldownBarFill: document.getElementById("cooldown-bar-fill"),
    btnReloadModel: document.getElementById("btn-reload-model"),
    reloadIcon: document.getElementById("reload-icon"),

    criticValue: document.getElementById("critic-value"),
    probRows: [
      document.getElementById("prob-row-0"),
      document.getElementById("prob-row-1"),
      document.getElementById("prob-row-2"),
    ],
    probBars: [
      document.getElementById("prob-bar-0"),
      document.getElementById("prob-bar-1"),
      document.getElementById("prob-bar-2"),
    ],
    probPcts: [
      document.getElementById("prob-pct-0"),
      document.getElementById("prob-pct-1"),
      document.getElementById("prob-pct-2"),
    ],

    viewersPill: document.getElementById("viewers-pill"),
    uptimePill: document.getElementById("uptime-pill"),
    statRuns: document.getElementById("stat-runs"),
    statHighScore: document.getElementById("stat-high-score"),
    statMeanScore: document.getElementById("stat-mean-score"),
    sparklineRange: document.getElementById("sparkline-range"),

    humanHighScore: document.getElementById("human-high-score"),
    humanRuns: document.getElementById("human-runs"),
    btnHumanRestart: document.getElementById("btn-human-restart"),

    toastContainer: document.getElementById("toast-container"),
  };

  // ===========================================================================
  // Live Application State
  // ===========================================================================
  let activeMode = "ai"; // "ai" | "human"
  let ws = null;
  let wsSessionId = 0;
  let reconnectTimer = null;
  let statsTimer = null;
  let hasReceivedFrame = false;

  const defaultFrame = () => ({
    mode: activeMode,
    y: 0.0,
    vy: 0.0,
    duck: false,
    speed: config.initial_speed,
    score: 0,
    ticks: 0,
    over: false,
    action: 0,
    probs: null,
    v: null,
    gen: 0,
    runs: 0,
    runs_since_retrain: 0,
    retrain_every: config.retrain_every,
    high_score: 0,
    obs: [],
  });

  let currentFrame = defaultFrame();
  let localHighScoreAi = 0;
  let localHighScoreHuman = 0;
  let localHumanRuns = 0;
  let lastOverForHistory = false;

  // Sparkline history (server /api/stats authoritative when present; fallback from live frames)
  let serverRecentScores = [];
  let clientObservedScores = [];
  let lastStatsPayload = null;

  // ===========================================================================
  // Visual FX State (purely cosmetic, driven by server state)
  // ===========================================================================
  const MAX_PARTICLES = 96;
  const particles = Array.from({ length: MAX_PARTICLES }, () => ({
    x: 0,
    y: 0,
    vx: 0,
    vy: 0,
    size: 3,
    life: 0,
    maxLife: 1,
    active: false,
  }));

  const fx = {
    rng: 0x9e3779b9,
    scrollPx: 0,
    cloudPx: 0,
    prevPlayerY: 0,
    prevTicks: -1,
    prevScore: 0,
    prevGameOver: false,
    newHighRecord: false,
    squashX: 1.0,
    squashY: 1.0,
    shakeTimer: 0,
    flashTimer: 0,
    milestoneTimer: 0,
    milestoneScore: 0,
  };

  function fxRandFloat() {
    let x = fx.rng >>> 0;
    x ^= (x << 13) >>> 0;
    x ^= x >>> 17;
    x ^= (x << 5) >>> 0;
    fx.rng = x >>> 0;
    return (fx.rng & 0xffff) / 65535.0;
  }

  function resetFxState() {
    fx.prevPlayerY = 0;
    fx.prevTicks = -1;
    fx.prevScore = 0;
    fx.prevGameOver = false;
    fx.newHighRecord = false;
    fx.squashX = 1.0;
    fx.squashY = 1.0;
    fx.shakeTimer = 0;
    fx.flashTimer = 0;
    fx.milestoneTimer = 0;
    fx.milestoneScore = 0;
    for (let i = 0; i < MAX_PARTICLES; i++) {
      particles[i].active = false;
    }
  }

  function spawnDust(x, y, vx, vy, size, life) {
    for (let i = 0; i < MAX_PARTICLES; i++) {
      const p = particles[i];
      if (!p.active) {
        p.x = x;
        p.y = y;
        p.vx = vx;
        p.vy = vy;
        p.size = size;
        p.life = life;
        p.maxLife = life;
        p.active = true;
        return;
      }
    }
  }

  function updateVisualFx(state) {
    const isGameOver = Boolean(state.over);
    const groundY = config.ground_y;
    const playerX = config.player_x;
    const playerW = config.player_w;
    const score = state.score || 0;
    const ticks = state.ticks || 0;
    const playerY = state.y || 0;
    const speed = state.speed || config.initial_speed;
    const isDucking = Boolean(state.duck);

    // Detect fresh episode reset
    if (fx.prevTicks < 0 || ticks < fx.prevTicks) {
      fx.prevPlayerY = playerY;
      fx.prevScore = score;
      fx.prevGameOver = false;
      fx.newHighRecord = false;
      fx.squashX = 1.0;
      fx.squashY = 1.0;
      fx.shakeTimer = 0;
      fx.flashTimer = 0;
      fx.milestoneTimer = 0;
      for (let i = 0; i < MAX_PARTICLES; i++) {
        particles[i].active = false;
      }
    }

    const currentBest = getEffectiveHighScore(state);
    if (score > 0 && score >= currentBest && score > fx.prevScore) {
      if (activeMode === "ai") {
        if (score > localHighScoreAi) {
          localHighScoreAi = score;
          fx.newHighRecord = true;
        }
      } else {
        if (score > localHighScoreHuman) {
          localHighScoreHuman = score;
          fx.newHighRecord = true;
        }
      }
    }

    // Crash impact trigger
    if (isGameOver && !fx.prevGameOver) {
      fx.shakeTimer = 10;
      fx.flashTimer = 6;
      for (let i = 0; i < 14; i++) {
        const vx = -2.5 + fxRandFloat() * 5.0;
        const vy = -3.8 + fxRandFloat() * 2.5;
        spawnDust(playerX + playerW * 0.5, groundY - playerY - 12.0, vx, vy, 5.0, 22);
      }
    }

    // Advance parallax & dust only when episode is running and ticks advance
    if (!isGameOver && ticks !== fx.prevTicks) {
      fx.scrollPx += speed;
      fx.cloudPx += 0.45 + speed * 0.04;

      // Jump takeoff stretch + puff
      if (fx.prevPlayerY === 0 && playerY > 0) {
        fx.squashX = 0.86;
        fx.squashY = 1.16;
        for (let i = 0; i < 7; i++) {
          const vx = -speed * 0.35 - fxRandFloat() * 2.0;
          const vy = -0.6 - fxRandFloat() * 1.6;
          spawnDust(playerX + 12.0, groundY - 2.0, vx, vy, 4.5, 16);
        }
      }
      // Landing squash + radial sand burst
      else if (fx.prevPlayerY > 0 && playerY === 0) {
        fx.squashX = 1.18;
        fx.squashY = 0.84;
        for (let i = 0; i < 11; i++) {
          const vx = -3.2 + fxRandFloat() * 5.2;
          const vy = -0.8 - fxRandFloat() * 2.1;
          spawnDust(playerX + 18.0, groundY - 2.0, vx, vy, 5.0, 18);
        }
      }

      // Running footstep sand puffs & heavier duck-slide plumes
      if (playerY === 0) {
        const cadence = isDucking ? 2 : 5;
        if (ticks % cadence === 0) {
          const vx = -speed * 0.42 - fxRandFloat() * 1.2;
          const vy = -0.4 - fxRandFloat() * (isDucking ? 1.5 : 0.9);
          const size = isDucking ? 4.8 : 3.4;
          spawnDust(playerX + 6.0, groundY - 2.0, vx, vy, size, 14);
        }
      }

      // Score milestone callout every 500 points
      if (score > 0 && Math.floor(score / 500) > Math.floor(fx.prevScore / 500)) {
        fx.milestoneScore = Math.floor(score / 500) * 500;
        fx.milestoneTimer = 55;
      }
    }

    fx.prevPlayerY = playerY;
    fx.prevTicks = ticks;
    fx.prevScore = score;
    fx.prevGameOver = isGameOver;
  }

  function stepContinuousFx(dtScale) {
    // Spring squash/stretch smoothly back to neutral (1, 1)
    const spring = 1 - Math.pow(1 - 0.24, dtScale);
    fx.squashX += (1.0 - fx.squashX) * spring;
    fx.squashY += (1.0 - fx.squashY) * spring;

    if (fx.shakeTimer > 0) fx.shakeTimer = Math.max(0, fx.shakeTimer - dtScale);
    if (fx.flashTimer > 0) fx.flashTimer = Math.max(0, fx.flashTimer - dtScale);
    if (fx.milestoneTimer > 0) fx.milestoneTimer = Math.max(0, fx.milestoneTimer - dtScale);

    for (let i = 0; i < MAX_PARTICLES; i++) {
      const p = particles[i];
      if (!p.active) continue;
      p.x += p.vx * dtScale;
      p.y += p.vy * dtScale;
      p.vy += 0.08 * dtScale;
      p.life -= dtScale;
      if (p.life <= 0) {
        p.active = false;
      }
    }
  }

  function getEffectiveHighScore(state) {
    const serverHigh = typeof state.high_score === "number" ? state.high_score : 0;
    const localHigh = activeMode === "ai" ? localHighScoreAi : localHighScoreHuman;
    return Math.max(serverHigh, localHigh, state.score || 0);
  }

  // ===========================================================================
  // Canvas Drawing Helpers (faithful to engine/src/renderer.cpp)
  // ===========================================================================
  function roundRectPath(c, x, y, w, h, r) {
    const rad = Math.min(r, w * 0.5, h * 0.5);
    c.beginPath();
    c.moveTo(x + rad, y);
    c.lineTo(x + w - rad, y);
    c.quadraticCurveTo(x + w, y, x + w, y + rad);
    c.lineTo(x + w, y + h - rad);
    c.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    c.lineTo(x + rad, y + h);
    c.quadraticCurveTo(x, y + h, x, y + h - rad);
    c.lineTo(x, y + rad);
    c.quadraticCurveTo(x, y, x + rad, y);
    c.closePath();
  }

  function fillRoundRect(c, x, y, w, h, r, fillStyle) {
    roundRectPath(c, x, y, w, h, r);
    c.fillStyle = fillStyle;
    c.fill();
  }

  function drawCloudCluster(x, y, scale, colStr) {
    ctx.fillStyle = colStr;
    fillRoundRect(ctx, x, y + 8 * scale, 68 * scale, 16 * scale, 8 * scale, colStr);
    ctx.beginPath();
    ctx.arc(x + 20 * scale, y + 10 * scale, 13 * scale, 0, Math.PI * 2);
    ctx.arc(x + 38 * scale, y + 7 * scale, 16 * scale, 0, Math.PI * 2);
    ctx.arc(x + 54 * scale, y + 12 * scale, 11 * scale, 0, Math.PI * 2);
    ctx.fill();
  }

  function drawTriangle(x1, y1, x2, y2, x3, y3) {
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.lineTo(x3, y3);
    ctx.closePath();
    ctx.fill();
  }

  function drawMesaTile(baseX, horizonY, colStr) {
    ctx.fillStyle = colStr;

    // Stepped Monument-Valley canyon mesa
    ctx.fillRect(Math.floor(baseX + 40), Math.floor(horizonY - 68), 110, 68);
    ctx.fillRect(Math.floor(baseX + 62), Math.floor(horizonY - 92), 66, 24);
    drawTriangle(baseX + 40, horizonY - 68, baseX + 4, horizonY, baseX + 40, horizonY);
    drawTriangle(baseX + 150, horizonY - 68, baseX + 150, horizonY, baseX + 192, horizonY);

    // Spire formation
    ctx.fillRect(Math.floor(baseX + 330), Math.floor(horizonY - 54), 76, 54);
    ctx.fillRect(Math.floor(baseX + 356), Math.floor(horizonY - 84), 24, 30);
    drawTriangle(baseX + 330, horizonY - 54, baseX + 298, horizonY, baseX + 330, horizonY);
    drawTriangle(baseX + 406, horizonY - 54, baseX + 406, horizonY, baseX + 440, horizonY);

    // Broad flat tabletop butte
    ctx.fillRect(Math.floor(baseX + 575), Math.floor(horizonY - 60), 145, 60);
    drawTriangle(baseX + 575, horizonY - 60, baseX + 538, horizonY, baseX + 575, horizonY);
    drawTriangle(baseX + 720, horizonY - 60, baseX + 720, horizonY, baseX + 758, horizonY);
  }

  function drawDuneLayer(screenW, groundY, baseY, amplitude, wavelength, scroll, colStr) {
    const step = 8;
    ctx.fillStyle = colStr;
    ctx.beginPath();
    ctx.moveTo(0, groundY + 4);
    for (let x = 0; x <= screenW + step; x += step) {
      const wx = x + scroll;
      const h =
        Math.sin(wx / wavelength) * amplitude +
        Math.cos(wx / (wavelength * 0.53)) * (amplitude * 0.35);
      const yTop = baseY - amplitude * 0.6 - h;
      ctx.lineTo(x, yTop);
    }
    ctx.lineTo(screenW + step, groundY + 4);
    ctx.closePath();
    ctx.fill();
  }

  function drawTintedGhost(img, drawX, drawY, drawW, drawH, alpha) {
    const w = Math.max(1, Math.round(drawW));
    const h = Math.max(1, Math.round(drawH));
    if (ghostCanvas.width < w || ghostCanvas.height < h) {
      ghostCanvas.width = Math.max(ghostCanvas.width, w);
      ghostCanvas.height = Math.max(ghostCanvas.height, h);
    }

    ghostCtx.clearRect(0, 0, w, h);
    ghostCtx.imageSmoothingEnabled = false;
    ghostCtx.globalCompositeOperation = "source-over";
    ghostCtx.drawImage(img, 0, 0, w, h);
    ghostCtx.globalCompositeOperation = "source-atop";
    ghostCtx.fillStyle = "rgb(92, 214, 245)";
    ghostCtx.fillRect(0, 0, w, h);
    ghostCtx.globalCompositeOperation = "source-over";

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(ghostCanvas, 0, 0, w, h, drawX, drawY, drawW, drawH);
    ctx.restore();
  }

  function renderFrame(nowMs) {
    const W = config.screen_width;
    const H = config.screen_height;
    const groundY = config.ground_y;
    const playerX = config.player_x;
    const playerW = config.player_w;
    const initialSpeed = config.initial_speed;
    const maxSpeed = config.max_speed;

    const state = currentFrame;
    const isGameOver = Boolean(state.over);
    const score = state.score || 0;
    const ticks = state.ticks || 0;
    const speed = state.speed || initialSpeed;
    const playerY = state.y || 0;
    const isDucking = Boolean(state.duck);
    const highScore = getEffectiveHighScore(state);

    const { palette: pal, nightAlpha, phaseName } = sampleBiome(score);

    // Subtle camera shake offset on crash
    let camDx = 0;
    let camDy = 0;
    if (fx.shakeTimer > 0) {
      const mag = fx.shakeTimer * 0.65;
      camDx = (fxRandFloat() * 2.0 - 1.0) * mag;
      camDy = (fxRandFloat() * 2.0 - 1.0) * mag;
    }

    // 1. Vertical Desert Sky Gradient
    const skyGrad = ctx.createLinearGradient(0, 0, 0, groundY);
    skyGrad.addColorStop(0, rgbaStr(pal.skyTop));
    skyGrad.addColorStop(1, rgbaStr(pal.skyBottom));
    ctx.fillStyle = skyGrad;
    ctx.fillRect(0, 0, W, groundY + 2);

    // 2. Twinkling Nocturnal Starfield
    if (nightAlpha > 0.02) {
      for (let i = 0; i < 42; i++) {
        let h1 = Math.imul(i + 1, 2654435761) >>> 0;
        h1 = (h1 ^ (h1 >>> 15)) >>> 0;
        let h2 = Math.imul(i + 17, 2246822519) >>> 0;
        h2 = (h2 ^ (h2 >>> 13)) >>> 0;
        const sx = (h1 % Math.max(1, W - 24)) + 12;
        const sy = (h2 % 215) + 16;
        const twinkle = 0.55 + 0.45 * Math.sin(ticks * 0.09 + i * 1.3);
        const alpha = (235 / 255) * nightAlpha * twinkle;
        const sz = i % 6 === 0 ? 3 : 2;
        ctx.fillStyle = `rgba(235,244,255,${alpha.toFixed(3)})`;
        ctx.fillRect(sx, sy, sz, sz);
      }
    }

    // 3. Sun / Crescent Moon + Glow
    const celestialX = W * 0.56;
    const celestialY = 86.0 + (1.0 - Math.abs(nightAlpha * 2.0 - 1.0)) * 52.0;

    ctx.fillStyle = rgbaStr(pal.celestialGlow);
    ctx.beginPath();
    ctx.arc(celestialX, celestialY, 46.0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = rgbaStr(pal.celestialCore);
    ctx.beginPath();
    ctx.arc(celestialX, celestialY, 24.0, 0, Math.PI * 2);
    ctx.fill();

    if (nightAlpha > 0.45) {
      const cutAlpha = smoothstep01((nightAlpha - 0.45) / 0.45);
      const maskColor = [pal.skyTop[0], pal.skyTop[1], pal.skyTop[2], Math.round(240 * cutAlpha)];
      ctx.fillStyle = rgbaStr(maskColor);
      ctx.beginPath();
      ctx.arc(celestialX + 9.0, celestialY - 5.0, 20.0, 0, Math.PI * 2);
      ctx.fill();
    }

    // 4. Parallax Layer 1: Drifting Desert Clouds
    const cloudWrap = W + 220.0;
    const cloudYs = [58.0, 108.0, 74.0, 132.0];
    const cloudScales = [1.0, 0.75, 0.9, 0.68];
    const cloudColor = rgbaStr(pal.cloud);
    for (let i = 0; i < 4; i++) {
      let cx = (i * 260.0 - fx.cloudPx * (0.7 + 0.12 * i)) % cloudWrap;
      if (cx < -140.0) cx += cloudWrap;
      drawCloudCluster(cx + camDx * 0.2, cloudYs[i] + camDy * 0.2, cloudScales[i], cloudColor);
    }

    // 5. Parallax Layer 2: Distant Monument-Valley Mesas (0.16x speed)
    const mesaColor = rgbaStr(pal.mesa);
    const mesaOffset = (fx.scrollPx * 0.16) % 800.0;
    drawMesaTile(-mesaOffset + camDx * 0.4, groundY + camDy * 0.4, mesaColor);
    drawMesaTile(-mesaOffset + 800.0 + camDx * 0.4, groundY + camDy * 0.4, mesaColor);

    // 6. Parallax Layers 3 & 4: Rolling Far & Near Sand Dunes
    drawDuneLayer(W, groundY, groundY - 26.0 + camDy * 0.6, 18.0, 135.0, fx.scrollPx * 0.3, rgbaStr(pal.duneFar));
    drawDuneLayer(W, groundY, groundY - 10.0 + camDy * 0.8, 12.0, 88.0, fx.scrollPx * 0.52, rgbaStr(pal.duneNear));

    // 7. Foreground Desert Floor & Scrolling Geological Strata (1.0x speed)
    const gy = Math.floor(groundY + camDy);
    ctx.fillStyle = rgbaStr(pal.groundTop);
    ctx.fillRect(0, gy, W, H - gy);
    ctx.fillStyle = rgbaStr(pal.groundDeep);
    ctx.fillRect(0, gy + 24, W, H - (gy + 24));
    ctx.fillStyle = rgbaStr(pal.groundRim);
    ctx.fillRect(0, gy, W, 3);

    // Scrolling desert pebbles & track dashes
    const trackScroll = Math.floor(fx.scrollPx);
    const pebbleWrap = W + 40;
    ctx.fillStyle = rgbaStr(pal.pebble);
    for (let i = 0; i < 26; i++) {
      let px = (i * 73 - trackScroll) % pebbleWrap;
      if (px < -20) px += pebbleWrap;
      const py = gy + 8 + ((i * 19) % 44);
      const pw = 3 + (i % 4) * 2;
      ctx.fillRect(px, py, pw, 2);
    }

    // 8. High-Speed Wind Streaks (speed > 10.5)
    if (speed > 10.5) {
      const intensity = smoothstep01((speed - 10.5) / Math.max(0.1, maxSpeed - 10.5));
      const windAlpha = (95 / 255) * intensity;
      const windWrap = W + 120;
      const windScroll = Math.floor(fx.scrollPx * 1.65);
      ctx.fillStyle = `rgba(255,255,255,${windAlpha.toFixed(3)})`;
      for (let i = 0; i < 6; i++) {
        let wx = (i * 181 - windScroll) % windWrap;
        if (wx < -100) wx += windWrap;
        const wy = 80 + ((i * 47) % 250);
        ctx.fillRect(wx, wy, 42 + (i % 3) * 22, 1);
      }
    }

    // 9. Contact Shadows on the Ground Plane
    const obstacles = Array.isArray(state.obs) ? state.obs : [];
    {
      const altFactor = 1.0 / (1.0 + playerY / 75.0);
      const baseRx = (isDucking ? 24.0 : 18.0) * altFactor;
      const baseRy = 4.5 * altFactor;
      const shadowA = (85 / 255) * altFactor;

      ctx.fillStyle = `rgba(15,18,28,${shadowA.toFixed(3)})`;
      ctx.beginPath();
      ctx.ellipse(
        playerX + playerW * 0.5 + camDx,
        groundY + 3.0 + camDy,
        Math.max(1, baseRx),
        Math.max(1, baseRy),
        0,
        0,
        Math.PI * 2
      );
      ctx.fill();

      for (let i = 0; i < obstacles.length; i++) {
        const obs = obstacles[i];
        const ox = obs[0];
        const oy = obs[1];
        const ow = obs[2];
        const obsAlt = 1.0 / (1.0 + oy / 70.0);
        ctx.fillStyle = `rgba(15,18,28,${((78 / 255) * obsAlt).toFixed(3)})`;
        ctx.beginPath();
        ctx.ellipse(
          ox + ow * 0.5 + camDx,
          groundY + 3.0 + camDy,
          Math.max(1, ow * 0.46 * obsAlt),
          Math.max(1, 4.0 * obsAlt),
          0,
          0,
          Math.PI * 2
        );
        ctx.fill();
      }
    }

    const animFrame = Math.floor(ticks / 5) % 2;

    // 10. Draw Active Obstacles (crisp pixel sprites with colored fallback)
    ctx.imageSmoothingEnabled = false;
    for (let i = 0; i < obstacles.length; i++) {
      const obs = obstacles[i];
      const ox = obs[0];
      const oy = obs[1];
      const ow = obs[2];
      const oh = obs[3];
      const screenObsX = ox + camDx;
      const screenObsY = groundY - oy - oh + camDy;

      let obsImg = null;
      let fallbackColor = "#9f1239";
      if (oy > 0) {
        obsImg = animFrame === 0 ? sprites.bird1 : sprites.bird2;
        fallbackColor = "#be185d";
      } else if (ow > 30) {
        obsImg = sprites.cactusLarge;
        fallbackColor = "#15803d";
      } else {
        obsImg = sprites.cactusSmall;
        fallbackColor = "#16a34a";
      }

      if (isSpriteReady(obsImg)) {
        ctx.drawImage(obsImg, screenObsX, screenObsY, ow, oh);
      } else {
        ctx.fillStyle = fallbackColor;
        ctx.fillRect(Math.round(screenObsX), Math.round(screenObsY), Math.round(ow), Math.round(oh));
      }
    }

    // 11. Draw Dino with Squash & Stretch + High-Speed Motion Afterimage
    {
      const baseH = isDucking ? config.player_h_duck : config.player_h_stand;
      const baseW = isDucking ? 50.0 : playerW;

      let dinoImg = null;
      if (isGameOver && isSpriteReady(sprites.dinoHurt)) {
        dinoImg = sprites.dinoHurt;
      } else if (playerY > 0) {
        dinoImg = isSpriteReady(sprites.dinoJump) ? sprites.dinoJump : sprites.dinoRun1;
      } else if (isDucking) {
        dinoImg = animFrame === 0 ? sprites.dinoDuck1 : sprites.dinoDuck2;
      } else {
        dinoImg = animFrame === 0 ? sprites.dinoRun1 : sprites.dinoRun2;
      }

      const drawW = baseW * fx.squashX;
      const drawH = baseH * fx.squashY;
      const feetY = groundY - playerY + camDy;
      const drawX = playerX + (playerW - drawW) * 0.5 + camDx;
      const drawY = feetY - drawH;

      if (isSpriteReady(dinoImg)) {
        if (!isGameOver && speed > 13.0) {
          const ghostT = smoothstep01((speed - 13.0) / Math.max(0.1, maxSpeed - 13.0));
          drawTintedGhost(dinoImg, drawX - 11.0, drawY, drawW, drawH, (85 / 255) * ghostT);
        }
        ctx.imageSmoothingEnabled = false;
        ctx.drawImage(dinoImg, drawX, drawY, drawW, drawH);
      } else {
        ctx.fillStyle = isGameOver ? "#dc2626" : "#1d4ed8";
        ctx.fillRect(Math.round(drawX), Math.round(drawY), Math.round(drawW), Math.round(drawH));
      }
    }

    // 12. Foreground Sand & Dust Particles
    for (let i = 0; i < MAX_PARTICLES; i++) {
      const p = particles[i];
      if (!p.active) continue;
      const lifeRatio = Math.max(0, p.life / p.maxLife);
      const r = p.size * (0.45 + 0.55 * lifeRatio);
      ctx.fillStyle = rgbaStr(pal.dust, lifeRatio);
      ctx.beginPath();
      ctx.arc(p.x + camDx, p.y + camDy, r, 0, Math.PI * 2);
      ctx.fill();
    }

    // Milestone floating banner (+500!, +1000!, ...)
    if (fx.milestoneTimer > 0) {
      const progress = 1.0 - fx.milestoneTimer / 55.0;
      const floatY = groundY - 105.0 - progress * 28.0;
      const alpha = Math.max(0, 1.0 - progress);
      const txt = `+${fx.milestoneScore}!`;
      ctx.save();
      ctx.font = "700 20px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textBaseline = "top";
      ctx.fillStyle = `rgba(15,20,32,${alpha.toFixed(3)})`;
      ctx.fillText(txt, playerX + 2, floatY + 2);
      ctx.fillStyle = `rgba(255,220,92,${alpha.toFixed(3)})`;
      ctx.fillText(txt, playerX, floatY);
      ctx.restore();
    }

    // Crash red flash overlay
    if (fx.flashTimer > 0) {
      const fa = Math.min(1, (fx.flashTimer * 18) / 255);
      ctx.fillStyle = `rgba(255,92,82,${fa.toFixed(3)})`;
      ctx.fillRect(0, 0, W, H);
    }

    // 13. Sleek Translucent On-Canvas Arcade HUD Cards
    drawCanvasHud(W, state, speed, initialSpeed, maxSpeed, score, highScore, phaseName);

    // 14. Polished Game Over Overlay Card
    if (isGameOver) {
      drawGameOverOverlay(W, H, score, highScore, nowMs);
    } else if (!hasReceivedFrame) {
      drawWaitingOverlay(W, H, nowMs);
    }
  }

  function drawCanvasHud(W, state, speed, initialSpeed, maxSpeed, score, highScore, phaseName) {
    ctx.save();
    ctx.textBaseline = "top";

    // Top-left Speed & Mode pill (dynamically widens so long run counts never bleed)
    ctx.font = "600 12px ui-monospace, SFMono-Regular, Menlo, monospace";
    let subText;
    let subColor;
    if (activeMode === "ai") {
      const gen = typeof state.gen === "number" ? state.gen : 0;
      const runs = typeof state.runs === "number" ? state.runs : 0;
      subText = `AI AGENT  •  GEN ${gen}  •  RUN #${runs}`;
      subColor = "rgb(116,236,186)";
    } else {
      subText = "HUMAN MODE  •  SPACE / ARROWS";
      subColor = "rgb(125,211,252)";
    }
    const subWidth = ctx.measureText(subText).width;
    const leftW = Math.max(228, Math.ceil(subWidth) + 28);
    const leftH = 68;
    const barW = leftW - 24;
    fillRoundRect(ctx, 13, 11, leftW + 2, leftH + 2, 11, "rgba(255,255,255,0.20)");
    fillRoundRect(ctx, 14, 12, leftW, leftH, 10, "rgba(16,22,36,0.78)");

    const speedMult = (speed / Math.max(0.1, initialSpeed)).toFixed(1);
    ctx.font = "700 14px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "rgb(232,240,250)";
    ctx.fillText(`SPEED  ${speedMult}x`, 26, 20);

    const speedT = smoothstep01((speed - initialSpeed) / Math.max(0.1, maxSpeed - initialSpeed));
    const barCol =
      speedT < 0.5
        ? lerpColor([72, 214, 152, 255], [255, 206, 86, 255], speedT * 2.0)
        : lerpColor([255, 206, 86, 255], [255, 94, 88, 255], (speedT - 0.5) * 2.0);

    fillRoundRect(ctx, 26, 40, barW, 8, 4, "rgba(255,255,255,0.14)");
    fillRoundRect(ctx, 26, 40, 20 + (barW - 20) * speedT, 8, 4, rgbaStr(barCol));

    ctx.font = "600 12px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = subColor;
    ctx.fillText(subText, 26, 55);

    // Top-right Biome & High-Score / Score pill
    const rightW = 248;
    const rightH = 54;
    const rightX = W - rightW - 14;
    fillRoundRect(ctx, rightX - 1, 11, rightW + 2, rightH + 2, 11, "rgba(255,255,255,0.20)");
    fillRoundRect(ctx, rightX, 12, rightW, rightH, 10, "rgba(16,22,36,0.78)");

    // Biome phase pill
    const phaseColorMap = {
      DAY: "rgb(255,214,102)",
      DUSK: "rgb(255,154,118)",
      NIGHT: "rgb(147,197,253)",
      DAWN: "rgb(253,186,116)",
    };
    ctx.font = "700 12px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = phaseColorMap[phaseName] || "rgb(255,214,102)";
    ctx.fillText(phaseName, rightX + 14, 20);

    ctx.font = "600 13px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "rgba(176,192,214,0.95)";
    ctx.fillText(`HI ${String(Math.floor(highScore)).padStart(5, "0")}`, rightX + 14, 38);

    const scoreStr = String(Math.floor(score)).padStart(5, "0");
    ctx.font = "700 26px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "#ffffff";
    const scoreW = ctx.measureText(scoreStr).width;
    ctx.fillText(scoreStr, rightX + rightW - scoreW - 14, 24);

    ctx.restore();
  }

  function drawGameOverOverlay(W, H, score, highScore, nowMs) {
    ctx.save();
    ctx.fillStyle = "rgba(10,14,24,0.47)";
    ctx.fillRect(0, 0, W, H);

    const cardW = 376;
    const cardH = 152;
    const cardX = (W - cardW) * 0.5;
    const cardY = (H - cardH) * 0.5 - 14;

    fillRoundRect(ctx, cardX - 2, cardY - 2, cardW + 4, cardH + 4, 16, "rgba(242,95,92,0.88)");
    fillRoundRect(ctx, cardX, cardY, cardW, cardH, 14, "rgba(18,24,40,0.95)");

    ctx.textAlign = "center";
    ctx.textBaseline = "top";

    ctx.font = "800 30px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif";
    ctx.fillStyle = "rgb(255,112,102)";
    ctx.fillText("GAME OVER", W * 0.5, cardY + 22);

    const subTxt = fx.newHighRecord
      ? `NEW BEST SCORE: ${score}!`
      : `SCORE: ${score}   |   BEST: ${highScore}`;
    ctx.font = "700 16px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = fx.newHighRecord ? "rgb(255,220,96)" : "rgb(214,226,242)";
    ctx.fillText(subTxt, W * 0.5, cardY + 68);

    const pulse = 0.55 + 0.45 * Math.sin((nowMs / 1000) * 6.0);
    const retryTxt =
      activeMode === "human" ? "Press SPACE or UP to restart" : "AUTO-RESTARTING...";
    ctx.font = "700 14px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle =
      activeMode === "human"
        ? `rgba(136,218,242,${pulse.toFixed(3)})`
        : `rgba(110,231,183,${pulse.toFixed(3)})`;
    ctx.fillText(retryTxt, W * 0.5, cardY + 108);

    ctx.restore();
  }

  function drawWaitingOverlay(W, H, nowMs) {
    ctx.save();
    const cardW = 300;
    const cardH = 54;
    const cardX = (W - cardW) * 0.5;
    const cardY = (H - cardH) * 0.5 - 12;
    fillRoundRect(ctx, cardX, cardY, cardW, cardH, 12, "rgba(15,23,42,0.82)");
    ctx.strokeStyle = "rgba(148,163,184,0.28)";
    ctx.lineWidth = 1;
    roundRectPath(ctx, cardX, cardY, cardW, cardH, 12);
    ctx.stroke();

    const pulse = 0.6 + 0.4 * Math.sin((nowMs / 1000) * 4.5);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "600 13px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = `rgba(226,232,240,${pulse.toFixed(3)})`;
    ctx.fillText("CONNECTING TO LIVE STREAM...", W * 0.5, cardY + cardH * 0.5);
    ctx.restore();
  }

  // ===========================================================================
  // Telemetry UI & Sparkline Rendering
  // ===========================================================================
  function updateTelemetryFromFrame(frame) {
    if (activeMode === "ai") {
      const gen = typeof frame.gen === "number" ? frame.gen : 0;
      const runs = typeof frame.runs === "number" ? frame.runs : 0;
      const runsSince = typeof frame.runs_since_retrain === "number" ? frame.runs_since_retrain : 0;
      const retrainEvery =
        typeof frame.retrain_every === "number" && frame.retrain_every > 0
          ? frame.retrain_every
          : config.retrain_every;
      const highScore = getEffectiveHighScore(frame);

      if (dom.genBadge) dom.genBadge.textContent = `Gen ${gen}`;
      if (dom.statRuns) dom.statRuns.textContent = runs.toLocaleString();
      if (dom.statHighScore) dom.statHighScore.textContent = highScore.toLocaleString();

      const pct = Math.max(0, Math.min(100, (runsSince / retrainEvery) * 100));
      const runLabel =
        runsSince >= retrainEvery
          ? `${retrainEvery}/${retrainEvery} ✓ (${runsSince})`
          : `${runsSince} / ${retrainEvery} runs`;
      if (dom.retrainCounter) dom.retrainCounter.textContent = runLabel;
      if (dom.retrainBarFill) dom.retrainBarFill.style.width = `${pct.toFixed(1)}%`;
      if (dom.retrainBarWrap) dom.retrainBarWrap.setAttribute("aria-valuenow", String(Math.round(pct)));

      // Actor-Critic probabilities & Critic value V(s)
      const probs = Array.isArray(frame.probs) && frame.probs.length >= 3 ? frame.probs : null;
      const chosenAction = typeof frame.action === "number" ? frame.action : -1;

      for (let i = 0; i < 3; i++) {
        const p = probs ? Math.max(0, Math.min(1, Number(probs[i]) || 0)) : 0;
        const pctStr = probs ? `${Math.round(p * 100)}%` : "—";
        if (dom.probBars[i]) dom.probBars[i].style.width = `${(p * 100).toFixed(1)}%`;
        if (dom.probPcts[i]) dom.probPcts[i].textContent = pctStr;
        if (dom.probRows[i]) {
          dom.probRows[i].classList.toggle("active-action", Boolean(probs) && chosenAction === i);
        }
      }

      if (dom.criticValue) {
        if (typeof frame.v === "number" && Number.isFinite(frame.v)) {
          const sign = frame.v >= 0 ? "+" : "";
          dom.criticValue.textContent = `${sign}${frame.v.toFixed(2)}`;
        } else {
          dom.criticValue.textContent = "—";
        }
      }

      // Record client-side episode score fallback on game-over transition
      if (frame.over && !lastOverForHistory && typeof frame.score === "number") {
        clientObservedScores.push(frame.score);
        if (clientObservedScores.length > 60) {
          clientObservedScores.shift();
        }
        if (serverRecentScores.length === 0) {
          renderSparkline(clientObservedScores);
          updateMeanDisplay(clientObservedScores, null);
        }
      }
      lastOverForHistory = Boolean(frame.over);
    } else {
      // Human mode compact session stats
      const highScore = getEffectiveHighScore(frame);
      if (frame.over && !lastOverForHistory) {
        localHumanRuns += 1;
      }
      lastOverForHistory = Boolean(frame.over);

      const runsToDisplay =
        typeof frame.runs === "number" && frame.runs > 0 ? frame.runs : localHumanRuns;
      if (dom.humanHighScore) dom.humanHighScore.textContent = highScore.toLocaleString();
      if (dom.humanRuns) dom.humanRuns.textContent = runsToDisplay.toLocaleString();
    }
  }

  function updateMeanDisplay(scores, explicitMean) {
    if (!dom.statMeanScore) return;
    if (
      typeof explicitMean === "number" &&
      Number.isFinite(explicitMean) &&
      (scores.length > 0 || explicitMean > 0)
    ) {
      dom.statMeanScore.textContent = Math.round(explicitMean).toLocaleString();
      return;
    }
    if (scores.length > 0) {
      let sum = 0;
      for (let i = 0; i < scores.length; i++) sum += scores[i];
      dom.statMeanScore.textContent = Math.round(sum / scores.length).toLocaleString();
    } else {
      dom.statMeanScore.textContent = "—";
    }
  }

  function formatUptime(sec) {
    if (typeof sec !== "number" || !Number.isFinite(sec) || sec < 0) return "—";
    const s = Math.floor(sec);
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const rem = s % 60;
    if (h > 0) return `${h}h ${m}m`;
    if (m > 0) return `${m}m ${rem}s`;
    return `${rem}s`;
  }

  function applyStatsPayload(data) {
    if (!data || typeof data !== "object") return;
    lastStatsPayload = data;

    const modelSrc =
      data.model_source ?? data.model_path ?? data.checkpoint ?? data.model ?? null;
    if (dom.modelSource && modelSrc) {
      dom.modelSource.textContent = String(modelSrc);
      dom.modelSource.title = String(modelSrc);
    }

    const gen = data.gen ?? data.generation ?? data.model_generation;
    if (typeof gen === "number" && dom.genBadge) {
      dom.genBadge.textContent = `Gen ${gen}`;
    }

    const viewers =
      data.viewers ?? data.ai_viewers ?? data.active_connections ?? data.clients;
    if (dom.viewersPill) {
      if (typeof viewers === "number") {
        dom.viewersPill.textContent = `${viewers} viewer${viewers === 1 ? "" : "s"}`;
      } else {
        dom.viewersPill.textContent = "LIVE";
      }
    }

    const uptime = data.uptime_seconds ?? data.uptime_sec ?? data.uptime;
    if (dom.uptimePill) {
      dom.uptimePill.textContent = `up ${formatUptime(uptime)}`;
    }

    const totalRuns = data.runs ?? data.total_runs;
    if (typeof totalRuns === "number" && dom.statRuns) {
      dom.statRuns.textContent = totalRuns.toLocaleString();
    }

    if (typeof data.runs_since_retrain === "number") {
      const retrainEvery =
        typeof data.retrain_every === "number" && data.retrain_every > 0
          ? data.retrain_every
          : config.retrain_every;
      const pct = Math.max(0, Math.min(100, (data.runs_since_retrain / retrainEvery) * 100));
      const runLabel =
        data.runs_since_retrain >= retrainEvery
          ? `${retrainEvery}/${retrainEvery} ✓ (${data.runs_since_retrain})`
          : `${data.runs_since_retrain} / ${retrainEvery} runs`;
      if (dom.retrainCounter) {
        dom.retrainCounter.textContent = runLabel;
      }
      if (dom.retrainBarFill) dom.retrainBarFill.style.width = `${pct.toFixed(1)}%`;
      if (dom.retrainBarWrap) {
        dom.retrainBarWrap.setAttribute("aria-valuenow", String(Math.round(pct)));
      }
    }

    if (typeof data.cooldown_sec === "number" && typeof data.next_retrain_in_sec === "number") {
      const cd = Math.max(1, data.cooldown_sec);
      const rem = Math.max(0, data.next_retrain_in_sec);
      const cdPct = data.retrain_in_progress
        ? 100
        : Math.max(0, Math.min(100, ((cd - rem) / cd) * 100));
      let cdLabel;
      if (data.retrain_in_progress) {
        cdLabel = "Training in cloud...";
      } else if (rem <= 0) {
        cdLabel = data.webhook_enabled ? "Triggering soon..." : "Ready (local)";
      } else {
        cdLabel = `in ${formatUptime(rem)}`;
      }
      if (dom.cooldownTimer) dom.cooldownTimer.textContent = cdLabel;
      if (dom.cooldownBarFill) dom.cooldownBarFill.style.width = `${cdPct.toFixed(1)}%`;
      if (dom.cooldownBarWrap) {
        dom.cooldownBarWrap.setAttribute("aria-valuenow", String(Math.round(cdPct)));
      }
    }

    const bestScore = data.high_score ?? data.best_score;
    if (typeof bestScore === "number") {
      localHighScoreAi = Math.max(localHighScoreAi, bestScore);
      if (dom.statHighScore) {
        dom.statHighScore.textContent = localHighScoreAi.toLocaleString();
      }
    }

    const recentRaw = data.recent_scores ?? data.scores ?? data.episode_scores;
    if (Array.isArray(recentRaw)) {
      serverRecentScores = recentRaw
        .map((v) => Number(v))
        .filter((v) => Number.isFinite(v));
    }

    const explicitMean =
      data.mean_recent_score ?? data.mean_score ?? data.avg_score ?? null;
    const activeScores =
      serverRecentScores.length > 0 ? serverRecentScores : clientObservedScores;
    updateMeanDisplay(activeScores, explicitMean);
    renderSparkline(activeScores);
  }

  function renderSparkline(scores) {
    if (!sparkCtx || !sparklineCanvas) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = sparklineCanvas.getBoundingClientRect();
    const cssW = Math.max(180, Math.round(rect.width || 280));
    const cssH = Math.max(48, Math.round(rect.height || 64));

    if (sparklineCanvas.width !== cssW * dpr || sparklineCanvas.height !== cssH * dpr) {
      sparklineCanvas.width = cssW * dpr;
      sparklineCanvas.height = cssH * dpr;
    }

    sparkCtx.save();
    sparkCtx.scale(dpr, dpr);
    sparkCtx.clearRect(0, 0, cssW, cssH);

    if (!scores || scores.length === 0) {
      sparkCtx.font = "500 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      sparkCtx.fillStyle = "rgba(148, 163, 184, 0.55)";
      sparkCtx.textAlign = "center";
      sparkCtx.textBaseline = "middle";
      sparkCtx.fillText("Waiting for completed runs...", cssW * 0.5, cssH * 0.5);
      if (dom.sparklineRange) dom.sparklineRange.textContent = "";
      sparkCtx.restore();
      return;
    }

    const padX = 8;
    const padY = 8;
    const plotW = cssW - padX * 2;
    const plotH = cssH - padY * 2;

    let minV = scores[0];
    let maxV = scores[0];
    let sum = 0;
    for (let i = 0; i < scores.length; i++) {
      if (scores[i] < minV) minV = scores[i];
      if (scores[i] > maxV) maxV = scores[i];
      sum += scores[i];
    }
    const meanV = sum / scores.length;
    const span = Math.max(1, maxV - minV);

    if (dom.sparklineRange) {
      dom.sparklineRange.textContent = `${Math.round(minV)}–${Math.round(maxV)}`;
    }

    const getX = (idx) =>
      scores.length === 1 ? padX + plotW * 0.5 : padX + (idx / (scores.length - 1)) * plotW;
    const getY = (val) =>
      scores.length === 1 || maxV === minV
        ? padY + plotH * 0.5
        : padY + plotH - ((val - minV) / span) * plotH;

    // Mean dashed reference line
    const meanY = getY(meanV);
    sparkCtx.strokeStyle = "rgba(148, 163, 184, 0.28)";
    sparkCtx.lineWidth = 1;
    sparkCtx.setLineDash([3, 3]);
    sparkCtx.beginPath();
    sparkCtx.moveTo(padX, meanY);
    sparkCtx.lineTo(cssW - padX, meanY);
    sparkCtx.stroke();
    sparkCtx.setLineDash([]);

    // Area gradient fill
    if (scores.length > 1) {
      const grad = sparkCtx.createLinearGradient(0, padY, 0, cssH - padY);
      grad.addColorStop(0, "rgba(56, 189, 248, 0.34)");
      grad.addColorStop(1, "rgba(56, 189, 248, 0.02)");

      sparkCtx.beginPath();
      sparkCtx.moveTo(getX(0), cssH - padY);
      for (let i = 0; i < scores.length; i++) {
        sparkCtx.lineTo(getX(i), getY(scores[i]));
      }
      sparkCtx.lineTo(getX(scores.length - 1), cssH - padY);
      sparkCtx.closePath();
      sparkCtx.fillStyle = grad;
      sparkCtx.fill();

      // Sparkline stroke
      sparkCtx.beginPath();
      for (let i = 0; i < scores.length; i++) {
        const px = getX(i);
        const py = getY(scores[i]);
        if (i === 0) sparkCtx.moveTo(px, py);
        else sparkCtx.lineTo(px, py);
      }
      sparkCtx.strokeStyle = "#38bdf8";
      sparkCtx.lineWidth = 2;
      sparkCtx.lineJoin = "round";
      sparkCtx.lineCap = "round";
      sparkCtx.stroke();
    }

    // Latest point highlight dot
    const lastIdx = scores.length - 1;
    const lx = getX(lastIdx);
    const ly = getY(scores[lastIdx]);
    sparkCtx.fillStyle = "#34d399";
    sparkCtx.beginPath();
    sparkCtx.arc(lx, ly, 3.2, 0, Math.PI * 2);
    sparkCtx.fill();

    sparkCtx.restore();
  }

  // ===========================================================================
  // Connection Pill & Toast Notifications
  // ===========================================================================
  function setConnectionState(connected) {
    if (!dom.connectionPill || !dom.connectionLabel) return;
    if (connected) {
      dom.connectionPill.classList.remove("status-reconnecting");
      dom.connectionPill.classList.add("status-connected");
      dom.connectionLabel.textContent = "LIVE • CONNECTED";
    } else {
      dom.connectionPill.classList.remove("status-connected");
      dom.connectionPill.classList.add("status-reconnecting");
      dom.connectionLabel.textContent = "RECONNECTING...";
    }
  }

  function showToast(message, variant = "info", durationMs = 3600) {
    if (!dom.toastContainer) return;
    const el = document.createElement("div");
    el.className = `toast toast-${variant}`;

    const dot = document.createElement("span");
    dot.className = "toast-dot";
    const text = document.createElement("span");
    text.textContent = message;

    el.appendChild(dot);
    el.appendChild(text);
    dom.toastContainer.appendChild(el);

    window.setTimeout(() => {
      el.classList.add("toast-exit");
      window.setTimeout(() => el.remove(), 220);
    }, durationMs);
  }

  // ===========================================================================
  // WebSocket Lifecycle (/ws/ai and /ws/human) with Auto-Reconnect
  // ===========================================================================
  function buildWsUrl(path) {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}${path}`;
  }

  function closeCurrentSocket() {
    wsSessionId += 1;
    if (reconnectTimer !== null) {
      window.clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    if (ws) {
      try {
        ws.onopen = null;
        ws.onmessage = null;
        ws.onerror = null;
        ws.onclose = null;
        ws.close();
      } catch (_) {
        // Ignore close errors
      }
      ws = null;
    }
  }

  function connectWebSocket(mode) {
    closeCurrentSocket();
    const mySession = wsSessionId;
    setConnectionState(false);

    const endpoint = mode === "human" ? "/ws/human" : "/ws/ai";
    let socket;
    try {
      socket = new WebSocket(buildWsUrl(endpoint));
    } catch (_) {
      scheduleReconnect(mySession, mode);
      return;
    }

    ws = socket;

    socket.onopen = () => {
      if (mySession !== wsSessionId) return;
      setConnectionState(true);
      lastSentHumanAction = -1;
      if (activeMode === "human") {
        syncHumanInput(true);
      }
    };

    socket.onmessage = (event) => {
      if (mySession !== wsSessionId) return;
      let frame;
      try {
        frame = JSON.parse(event.data);
      } catch (_) {
        return;
      }
      if (!frame || typeof frame !== "object") return;

      hasReceivedFrame = true;
      currentFrame = frame;
      updateVisualFx(frame);
      updateTelemetryFromFrame(frame);
    };

    socket.onerror = () => {
      // onclose handles reconnect
    };

    socket.onclose = () => {
      if (mySession !== wsSessionId) return;
      ws = null;
      setConnectionState(false);
      scheduleReconnect(mySession, mode);
    };
  }

  function scheduleReconnect(sessionId, mode) {
    if (sessionId !== wsSessionId) return;
    if (reconnectTimer !== null) {
      window.clearTimeout(reconnectTimer);
    }
    reconnectTimer = window.setTimeout(() => {
      reconnectTimer = null;
      if (sessionId !== wsSessionId) return;
      connectWebSocket(mode);
    }, 1000);
  }

  function sendWsJson(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify(payload));
      } catch (_) {
        // Ignore transient send errors
      }
    }
  }

  // ===========================================================================
  // Human Input Handling (Keyboard + Canvas Click Restart)
  // ===========================================================================
  const heldKeys = new Set();
  let lastSentHumanAction = -1;

  function computeHumanAction() {
    if (heldKeys.has("ArrowDown") || heldKeys.has("KeyS")) {
      return 2;
    }
    if (heldKeys.has("Space") || heldKeys.has("ArrowUp") || heldKeys.has("KeyW")) {
      return 1;
    }
    return 0;
  }

  function syncHumanInput(force = false) {
    if (activeMode !== "human") return;
    const action = computeHumanAction();
    if (force || action !== lastSentHumanAction) {
      lastSentHumanAction = action;
      sendWsJson({ type: "input", action });
    }
  }

  function sendHumanRestart() {
    if (activeMode !== "human") return;
    sendWsJson({ type: "restart" });
  }

  window.addEventListener("keydown", (e) => {
    if (activeMode !== "human") return;

    const code = e.code;
    if (code === "Space" || code === "ArrowUp" || code === "ArrowDown") {
      e.preventDefault();
    }

    if (
      currentFrame.over &&
      !e.repeat &&
      (code === "Space" || code === "ArrowUp")
    ) {
      sendHumanRestart();
      return;
    }

    if (
      code === "Space" ||
      code === "ArrowUp" ||
      code === "ArrowDown" ||
      code === "KeyW" ||
      code === "KeyS"
    ) {
      if (!heldKeys.has(code)) {
        heldKeys.add(code);
        syncHumanInput(false);
      }
    }
  });

  window.addEventListener("keyup", (e) => {
    if (activeMode !== "human") return;
    const code = e.code;
    if (heldKeys.delete(code)) {
      syncHumanInput(false);
    }
  });

  window.addEventListener("blur", () => {
    if (heldKeys.size > 0) {
      heldKeys.clear();
      syncHumanInput(false);
    }
  });

  canvas.addEventListener("click", () => {
    if (activeMode === "human" && currentFrame.over) {
      sendHumanRestart();
    }
  });

  if (dom.btnHumanRestart) {
    dom.btnHumanRestart.addEventListener("click", () => {
      dom.btnHumanRestart.blur();
      sendHumanRestart();
    });
  }

  // ===========================================================================
  // Mode Switching & Config Application
  // ===========================================================================
  function setActiveMode(mode) {
    if (mode !== "ai" && mode !== "human") return;
    if (config.mode === "ai" && mode === "human") return;
    if (config.mode === "human" && mode === "ai") return;

    activeMode = mode;
    heldKeys.clear();
    lastSentHumanAction = -1;
    hasReceivedFrame = false;
    lastOverForHistory = false;
    currentFrame = defaultFrame();
    resetFxState();

    const isAi = activeMode === "ai";
    if (dom.btnModeAi) {
      dom.btnModeAi.classList.toggle("active", isAi);
      dom.btnModeAi.setAttribute("aria-selected", String(isAi));
      dom.btnModeAi.blur();
    }
    if (dom.btnModeHuman) {
      dom.btnModeHuman.classList.toggle("active", !isAi);
      dom.btnModeHuman.setAttribute("aria-selected", String(!isAi));
      dom.btnModeHuman.blur();
    }

    if (dom.aiPanel) dom.aiPanel.classList.toggle("hidden", !isAi);
    if (dom.humanPanel) dom.humanPanel.classList.toggle("hidden", isAi);
    canvas.classList.toggle("human-interactive", !isAi);

    connectWebSocket(activeMode);

    if (isAi) {
      startStatsPolling();
      renderSparkline(
        serverRecentScores.length > 0 ? serverRecentScores : clientObservedScores
      );
    } else {
      stopStatsPolling();
    }
  }

  function applyServerConfig(serverCfg) {
    if (!serverCfg || typeof serverCfg !== "object") return;
    Object.assign(config, serverCfg);

    if (
      typeof config.screen_width === "number" &&
      typeof config.screen_height === "number" &&
      config.screen_width > 0 &&
      config.screen_height > 0
    ) {
      canvas.width = config.screen_width;
      canvas.height = config.screen_height;
      const frameEl = canvas.parentElement;
      if (frameEl) {
        frameEl.style.aspectRatio = `${config.screen_width} / ${config.screen_height}`;
      }
    }

    if (config.mode === "ai") {
      if (dom.btnModeHuman) {
        dom.btnModeHuman.disabled = true;
        dom.btnModeHuman.classList.add("hidden");
      }
      if (dom.btnModeAi) {
        dom.btnModeAi.disabled = false;
        dom.btnModeAi.classList.remove("hidden");
      }
      setActiveMode("ai");
    } else if (config.mode === "human") {
      if (dom.btnModeAi) {
        dom.btnModeAi.disabled = true;
        dom.btnModeAi.classList.add("hidden");
      }
      if (dom.btnModeHuman) {
        dom.btnModeHuman.disabled = false;
        dom.btnModeHuman.classList.remove("hidden");
      }
      setActiveMode("human");
    } else {
      if (dom.btnModeAi) {
        dom.btnModeAi.disabled = false;
        dom.btnModeAi.classList.remove("hidden");
      }
      if (dom.btnModeHuman) {
        dom.btnModeHuman.disabled = false;
        dom.btnModeHuman.classList.remove("hidden");
      }
      setActiveMode("ai");
    }
  }

  if (dom.btnModeAi) {
    dom.btnModeAi.addEventListener("click", () => {
      if (activeMode !== "ai") setActiveMode("ai");
    });
  }

  if (dom.btnModeHuman) {
    dom.btnModeHuman.addEventListener("click", () => {
      if (activeMode !== "human") setActiveMode("human");
    });
  }

  // ===========================================================================
  // REST Endpoints: GET /api/config, GET /api/stats, POST /api/reload
  // ===========================================================================
  async function fetchConfig() {
    try {
      const res = await fetch("/api/config", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      applyServerConfig(data);
    } catch (_) {
      // Fallback to default "both" config and start in AI mode
      applyServerConfig(config);
    }
  }

  async function fetchStats() {
    if (activeMode !== "ai") return;
    try {
      const res = await fetch("/api/stats", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      applyStatsPayload(data);
    } catch (_) {
      // Ignore transient network errors while polling
    }
  }

  function startStatsPolling() {
    stopStatsPolling();
    fetchStats();
    statsTimer = window.setInterval(fetchStats, 3000);
  }

  function stopStatsPolling() {
    if (statsTimer !== null) {
      window.clearInterval(statsTimer);
      statsTimer = null;
    }
  }

  async function reloadModel() {
    if (!dom.btnReloadModel) return;
    dom.btnReloadModel.disabled = true;
    if (dom.reloadIcon) dom.reloadIcon.classList.add("spin");

    try {
      const res = await fetch("/api/reload", { method: "POST" });
      let data = null;
      try {
        data = await res.json();
      } catch (_) {
        data = null;
      }

      if (!res.ok) {
        const errMsg =
          (data && (data.detail || data.error || data.message)) ||
          `Reload failed (HTTP ${res.status})`;
        showToast(errMsg, "error");
        return;
      }

      const reloaded = data && "reloaded" in data ? Boolean(data.reloaded) : true;
      const gen = data ? data.gen ?? data.generation ?? data.model_generation : null;
      const source = data ? data.model_source ?? data.source ?? data.path : null;

      if (!reloaded) {
        const msg =
          (data && (data.message || data.detail || data.error)) ||
          "No updated .npz checkpoint found to reload.";
        showToast(msg, "error");
      } else {
        const genText = typeof gen === "number" ? `Gen ${gen}` : "latest weights";
        showToast(`Model hot-reloaded (${genText})`, "success");
        if (typeof gen === "number" && dom.genBadge) {
          dom.genBadge.textContent = `Gen ${gen}`;
        }
        if (source && dom.modelSource) {
          dom.modelSource.textContent = String(source);
          dom.modelSource.title = String(source);
        }
        fetchStats();
      }
    } catch (_) {
      showToast("Could not reach /api/reload endpoint.", "error");
    } finally {
      dom.btnReloadModel.disabled = false;
      if (dom.reloadIcon) dom.reloadIcon.classList.remove("spin");
      dom.btnReloadModel.blur();
    }
  }

  if (dom.btnReloadModel) {
    dom.btnReloadModel.addEventListener("click", reloadModel);
  }

  window.addEventListener("resize", () => {
    if (activeMode === "ai") {
      const scores =
        serverRecentScores.length > 0 ? serverRecentScores : clientObservedScores;
      renderSparkline(scores);
    }
  });

  // ===========================================================================
  // 60 FPS Render Loop
  // ===========================================================================
  let lastRafMs = performance.now();

  function frameLoop(nowMs) {
    const dtMs = Math.min(50, Math.max(0, nowMs - lastRafMs));
    lastRafMs = nowMs;
    const dtScale = dtMs / (1000 / 60);

    stepContinuousFx(dtScale);
    renderFrame(nowMs);

    window.requestAnimationFrame(frameLoop);
  }

  // Boot
  renderSparkline([]);
  fetchConfig();
  window.requestAnimationFrame(frameLoop);
})();
