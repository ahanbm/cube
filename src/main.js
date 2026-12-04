import confetti from 'canvas-confetti';
import { CubeState } from './engine/cubeState.js';
import { RubiksRenderer } from './graphics/rubiksRenderer.js';
import { Net2DRenderer } from './graphics/net2dRenderer.js';
import { generateScramble } from './engine/scrambler.js';
import { getSolutionMoves, groupSolutionSteps } from './engine/solver.js';
import { sounds } from './audio/soundEffects.js';
import { COLOR_THEMES, MOVE_DEFS, INVERSE_MOVES } from './engine/constants.js';
import { aiClient } from './engine/aiClient.js';
import { STAGED_4X4_SOLVES } from './data/stagedSolves.js';

// Face order of the Python engine's sticker array (cube_rl/coords.py)
const FACE_ORDER = ['U', 'D', 'L', 'R', 'F', 'B'];
const SOLVER_DOWN = "Can't reach the solver. Start it with:\npython -m cube_rl.serve";

// Typographic primes are what you get when copying algorithms from most websites.
export function parseMoveList(text) {
  const moves = text.replace(/[’′‘`]/g, "'").trim().split(/\s+/).filter(Boolean);
  return { moves, invalid: moves.filter((m) => !MOVE_DEFS[m]) };
}

class RubiksApp {
  constructor() {
    this.cubeState = new CubeState();
    this.currentTheme = 'classic';
    this.currentModifier = ''; // '', "'", or "2"

    // Timer state
    this.timerState = 'idle'; // 'idle' | 'holding' | 'inspecting' | 'running'
    this.timerStartTime = 0;
    this.timerInterval = null;
    this.inspectionCountdown = 15;
    this.inspectionInterval = null;
    this.moveCountInSolve = 0;

    // Solver assistant state
    this.solutionMoves = [];
    this.solutionIndex = 0;
    this.isAutoSolving = false;
    this.autoSolveInterval = null;
    this.solutionSource = 'history'; // 'history' | 'ai'
    this.aiMetadata = null;
    this.isAiSolving = false;

    // 2x2 search solution: { moves, facelets, played }, see searchForSolution()
    this.searchSolution = null;

    this.initRenderers();
    this.initUI();
    this.initKeyBindings();
    this.updateNet();
    this.applyMovesFromUrl();
    this.checkAiStatus();
    this.updateAiHeuristic();
  }

  // ?moves=R+U2+F' opens the cube already in that state, so a scramble printed by
  // the Python engine can be checked against this one by eye or via getFacelets().
  applyMovesFromUrl() {
    const raw = new URLSearchParams(window.location.search).get('moves');
    if (!raw) return;
    const { moves, invalid } = parseMoveList(raw);
    if (invalid.length) {
      this.showMoveInputError(invalid);
      return;
    }
    moves.forEach((m) => this.cubeState.applyMove(m));
    this.renderer.syncMeshPositions();
    this.updateNet();
    this.updateHistoryUI();
    this.updateAiHeuristic();
  }

  showMoveInputError(invalid) {
    document.getElementById('move-input-error').textContent = invalid.length
      ? `Not a 3×3 move: ${invalid.join(', ')}`
      : '';
  }

  playMoves(moves, duration = 60) {
    const prevDuration = this.renderer.animationDuration;
    this.renderer.setAnimationDuration(duration);
    moves.forEach((m, idx) => {
      this.renderer.queueMove(m, () => {
        if (idx === moves.length - 1) this.renderer.setAnimationDuration(prevDuration);
      });
    });
  }

  initRenderers() {
    const container = document.getElementById('canvas-container');
    const netCanvas = document.getElementById('net-canvas');

    // 3D Three.js Renderer
    this.renderer = new RubiksRenderer(container, this.cubeState, {
      theme: this.currentTheme,
      animationDuration: 220,
      onMoveComplete: (move) => this.handleMoveComplete(move)
    });

    // 2D Unfolded Net Renderer
    this.netRenderer = new Net2DRenderer(netCanvas, this.cubeState, () => {
      return this.renderer.getTheme();
    });

    // Clicking a face on the 2D net moves the camera to inspect that face
    this.netRenderer.onFaceClick = (face) => {
      const faceToView = {
        U: 'top',
        D: 'bottom',
        L: 'left',
        R: 'right',
        F: 'front',
        B: 'back'
      };
      if (faceToView[face]) {
        this.renderer.setCameraView(faceToView[face]);
      }
    };
  }

  handleMoveComplete(move) {
    sounds.playClick();
    this.updateNet();
    this.updateHistoryUI();
    this.updateAiHeuristic();

    // Timer stats tracking
    if (this.timerState === 'running') {
      this.moveCountInSolve++;
      document.getElementById('stat-moves').textContent = this.moveCountInSolve;
      const elapsedSec = (performance.now() - this.timerStartTime) / 1000;
      if (elapsedSec > 0) {
        const tps = (this.moveCountInSolve / elapsedSec).toFixed(1);
        document.getElementById('stat-tps').textContent = tps;
      }
    }

    // Check if solved
    if (this.cubeState.isSolved()) {
      if (this.timerState === 'running') {
        this.stopTimer();
      }
      // Trigger victory celebration if move history is not empty
      if (this.cubeState.history.length > 0) {
        this.triggerVictoryCelebration();
      }
    }
  }

  triggerVictoryCelebration() {
    sounds.playSolvedFanfare();
    const toast = document.getElementById('solved-toast');
    toast.classList.add('show');
    setTimeout(() => toast.classList.remove('show'), 3500);

    // Fire festive confetti
    confetti({
      particleCount: 80,
      spread: 70,
      origin: { y: 0.6 }
    });
  }

  updateNet() {
    this.netRenderer.render();
    this.syncSearchSolution();
  }

  updateHistoryUI() {
    const historyList = document.getElementById('history-list');
    const counter = document.getElementById('history-counter');
    const history = this.cubeState.history;

    counter.textContent = `${history.length} move${history.length === 1 ? '' : 's'}`;

    if (history.length === 0) {
      historyList.innerHTML = '<span style="color: var(--text-muted); font-size: 0.75rem; padding: 4px;">Ready to scramble or turn faces</span>';
      return;
    }

    historyList.innerHTML = '';
    // Show last 25 moves
    const recent = history.slice(-25);
    recent.forEach((m, idx) => {
      const span = document.createElement('span');
      span.className = 'history-move' + (idx === recent.length - 1 ? ' latest' : '');
      span.textContent = m;
      historyList.appendChild(span);
    });

    historyList.scrollTop = historyList.scrollHeight;
  }

  initUI() {
    // Cube size toggle (3x3 / 2x2)
    const sizeButtons = document.querySelectorAll('#size-toggle .mod-btn');
    sizeButtons.forEach(btn => {
      btn.addEventListener('click', () => {
        if (this.renderer.isAnimating) return;
        sizeButtons.forEach(b => b.classList.toggle('active', b === btn));
        this.setCubeSize(Number(btn.dataset.size));
      });
    });

    // Notation modifier buttons
    const modButtons = document.querySelectorAll('#modifier-toggle .mod-btn');
    modButtons.forEach(btn => {
      btn.addEventListener('click', () => {
        modButtons.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        this.currentModifier = btn.getAttribute('data-mod');
      });
    });

    // Move notation buttons (U, D, L, R, F, B, M, E, S)
    const moveButtons = document.querySelectorAll('.move-btn');
    moveButtons.forEach(btn => {
      btn.addEventListener('click', () => {
        const base = btn.getAttribute('data-base');
        const move = base + this.currentModifier;
        this.renderer.queueMove(move);
      });
    });

    // Camera view buttons
    const camButtons = document.querySelectorAll('.cam-btn');
    camButtons.forEach(btn => {
      btn.addEventListener('click', () => {
        const view = btn.getAttribute('data-view');
        this.renderer.setCameraView(view);
      });
    });

    // Speed slider
    const speedSlider = document.getElementById('speed-slider');
    speedSlider.addEventListener('input', (e) => {
      const duration = parseInt(e.target.value, 10);
      this.renderer.setAnimationDuration(duration);
    });

    // Scramble button
    document.getElementById('btn-scramble').addEventListener('click', () => {
      this.performScramble();
    });

    // Solve button: on 3x3/4x4 opens history inversion solver; on 2x2 runs/plays search solver
    document.getElementById('btn-solve').addEventListener('click', () => {
      if (this.cubeState.size !== 2) {
        this.openSolverAssistant({ source: 'history' });
      } else if (this.searchSolution && !this.searchSolution.played) {
        this.playSearchSolution();
      } else {
        this.searchForSolution();
      }
    });

    // Solve with AI button: on 3x3 performs DAVI neural solve; on 2x2 runs/plays search solver
    document.getElementById('btn-solve-ai').addEventListener('click', () => {
      if (this.cubeState.size === 2) {
        if (this.searchSolution && !this.searchSolution.played) {
          this.playSearchSolution();
        } else {
          this.searchForSolution();
        }
      } else {
        this.performAiSolve();
      }
    });

    // AI Status pill click -> reconnect or open modal if offline
    const aiStatusPill = document.getElementById('ai-status-pill');
    if (aiStatusPill) {
      aiStatusPill.addEventListener('click', () => {
        if (aiStatusPill.classList.contains('offline')) {
          document.getElementById('ai-offline-modal').classList.add('open');
        } else {
          this.checkAiStatus();
          this.updateAiHeuristic();
        }
      });
    }

    // AI Offline Modal controls
    const aiModal = document.getElementById('ai-offline-modal');
    document.getElementById('btn-close-ai-modal')?.addEventListener('click', () => {
      aiModal.classList.remove('open');
    });
    document.getElementById('btn-ai-dismiss')?.addEventListener('click', () => {
      aiModal.classList.remove('open');
    });
    document.getElementById('btn-ai-reconnect')?.addEventListener('click', async () => {
      const btn = document.getElementById('btn-ai-reconnect');
      btn.textContent = 'Checking...';
      const res = await this.checkAiStatus();
      if (res && res.online) {
        aiModal.classList.remove('open');
        this.updateAiHeuristic();
      }
      btn.textContent = '🔄 Reconnect';
    });
    aiModal?.addEventListener('click', (e) => {
      if (e.target === aiModal) aiModal.classList.remove('open');
    });

    // Reset button
    document.getElementById('btn-reset').addEventListener('click', () => {
      this.resetCube();
    });

    // Undo button
    document.getElementById('btn-undo').addEventListener('click', () => {
      const undone = this.cubeState.undoMove();
      if (undone) {
        this.renderer.syncMeshPositions();
        this.updateNet();
        this.updateHistoryUI();
        sounds.playClick();
      }
    });

    // Clear history
    document.getElementById('btn-clear-history').addEventListener('click', () => {
      this.cubeState.history = [];
      this.updateHistoryUI();
    });

    // Play a pasted move list
    const moveInput = document.getElementById('move-input');
    document.getElementById('move-input-form').addEventListener('submit', (e) => {
      e.preventDefault();
      const { moves, invalid } = parseMoveList(moveInput.value);
      this.showMoveInputError(invalid);
      if (invalid.length || moves.length === 0) return;
      this.closeSolverAssistant();
      this.playMoves(moves);
      moveInput.value = '';
    });

    // Sound toggle
    const soundBtn = document.getElementById('btn-sound');
    soundBtn.addEventListener('click', () => {
      const muted = sounds.toggleMute();
      document.getElementById('sound-icon-on').style.display = muted ? 'none' : 'block';
      document.getElementById('sound-icon-off').style.display = muted ? 'block' : 'none';
    });

    // Theme toggle
    const themeBtn = document.getElementById('btn-theme-toggle');
    const themes = ['classic', 'neon', 'pastel'];
    themeBtn.addEventListener('click', () => {
      const nextIdx = (themes.indexOf(this.currentTheme) + 1) % themes.length;
      this.currentTheme = themes[nextIdx];
      this.renderer.setTheme(this.currentTheme);
      this.updateNet();
    });

    // Keyboard shortcuts modal
    const shortcutsBtn = document.getElementById('btn-shortcuts');
    const shortcutsModal = document.getElementById('shortcuts-modal');
    const closeModalBtn = document.getElementById('btn-close-modal');

    shortcutsBtn.addEventListener('click', () => shortcutsModal.classList.add('open'));
    closeModalBtn.addEventListener('click', () => shortcutsModal.classList.remove('open'));
    shortcutsModal.addEventListener('click', (e) => {
      if (e.target === shortcutsModal) shortcutsModal.classList.remove('open');
    });

    // 4x4 Benchmark Results modal
    const resultsModal = document.getElementById('results-modal');
    const openResults = () => resultsModal?.classList.add('open');
    document.getElementById('btn-results')?.addEventListener('click', openResults);
    document.getElementById('btn-open-results-modal')?.addEventListener('click', openResults);
    document.getElementById('btn-mini-play-solve')?.addEventListener('click', () => {
      if (STAGED_4X4_SOLVES.length > 0) {
        this.loadRecordedSolve(STAGED_4X4_SOLVES[0], { autoPlay: true });
      }
    });
    document.getElementById('btn-close-results-modal')?.addEventListener('click', () => {
      resultsModal?.classList.remove('open');
    });
    resultsModal?.addEventListener('click', (e) => {
      if (e.target === resultsModal) resultsModal.classList.remove('open');
    });
    this.renderRecordedSolves();

    // Timer widget click
    const timerWidget = document.getElementById('timer-widget');
    timerWidget.addEventListener('click', () => {
      this.toggleTimer();
    });

    // Solver Card Controls
    document.getElementById('btn-solver-next').addEventListener('click', () => {
      this.executeNextSolutionStep();
    });

    document.getElementById('btn-solver-prev').addEventListener('click', () => {
      // Prev step
      if (this.solutionIndex > 0) {
        const undone = this.cubeState.undoMove();
        if (undone) {
          this.solutionIndex--;
          this.renderer.syncMeshPositions();
          this.updateNet();
          this.updateHistoryUI();
          this.updateSolverUI();
        }
      }
    });

    document.getElementById('btn-solver-play').addEventListener('click', () => {
      this.toggleAutoSolve();
    });

    document.getElementById('btn-solver-close').addEventListener('click', () => {
      this.closeSolverAssistant();
    });
  }

  performScramble() {
    this.closeSolverAssistant();
    sounds.playWhoosh();
    if (this.cubeState.size === 2) {
      this.playMoves(generateScramble(11, 2));
    } else {
      const depthSelect = document.getElementById('select-scramble-depth');
      const depth = depthSelect ? parseInt(depthSelect.value, 10) : 21;
      this.playMoves(generateScramble(depth, this.cubeState.size));
    }
  }

  setCubeSize(size) {
    if (size === this.cubeState.size) return;
    this.cubeState.setSize(size);
    // 2x2 has no slices; 4x4 uses wide moves instead of M/E/S slices
    document.querySelectorAll('.slice-moves').forEach(el => { el.hidden = size !== 3; });
    document.querySelectorAll('.wide-moves').forEach(el => { el.hidden = size !== 4; });
    document.querySelectorAll('.size-3-only').forEach(el => { el.hidden = size === 2; });
    document.querySelectorAll('.size-4-only').forEach(el => { el.hidden = size !== 4; });
    this.renderer.buildCube();
    this.resetCube();
  }

  resetCube() {
    this.closeSolverAssistant();
    this.renderer.reset();
    this.updateNet();
    this.updateHistoryUI();
    this.resetTimer();
    this.updateAiHeuristic();
  }

  async checkAiStatus() {
    const pill = document.getElementById('ai-status-pill');
    const textEl = document.getElementById('ai-status-text');
    if (!pill || !textEl) return null;

    const res = await aiClient.checkStatus();
    if (res.online) {
      pill.className = 'ai-status-pill online';
      const itK = Math.round((res.data.iterations || 120000) / 1000);
      textEl.textContent = `AI: Online (${itK}k)`;
      pill.title = `Model checkpoint: ${res.data.checkpoint}\nTrained iterations: ${res.data.iterations.toLocaleString()}\nTarget updates: ${res.data.target_updates}\nDevice: ${res.data.device}`;
    } else {
      pill.className = 'ai-status-pill offline';
      textEl.textContent = 'AI: Offline';
      pill.title = 'AI Solver backend is offline. Click to view instructions.';
    }
    return res;
  }

  async updateAiHeuristic() {
    const pill = document.getElementById('live-ai-pill');
    if (!pill) return;

    if (this.cubeState.size !== 3) {
      pill.textContent = `${this.cubeState.size}×${this.cubeState.size}`;
      return;
    }

    if (this.cubeState.isSolved()) {
      pill.textContent = 'V(s): 0.0';
      return;
    }

    try {
      pill.classList.add('updating');
      const res = await aiClient.evaluate(this.cubeState);
      pill.textContent = `V(s): ${res.predicted_cost.toFixed(1)}`;
      setTimeout(() => pill.classList.remove('updating'), 300);
    } catch {
      pill.textContent = 'V(s): --';
      pill.classList.remove('updating');
    }
  }

  faceletString() {
    const facelets = this.cubeState.getFacelets();
    return FACE_ORDER.map(face => facelets[face].join('')).join('');
  }

  setSolveLabel(text, busy = false) {
    const label = document.getElementById('btn-solve-label');
    if (label) label.textContent = text;
    const aiLabel = document.getElementById('btn-solve-ai-label');
    if (this.cubeState.size === 2 && aiLabel) aiLabel.textContent = text === 'Solve' ? 'Solve with AI' : text;
    document.getElementById('btn-solve').disabled = busy;
    document.getElementById('btn-solve-ai').disabled = busy;
  }

  // Ask the Python solver (BWAS with the trained 2x2 net) for a solution
  async searchForSolution() {
    if (this.cubeState.isSolved()) {
      alert('Cube is already solved!');
      return;
    }
    const facelets = this.faceletString();
    this.setSolveLabel('Solving…', true);
    try {
      const res = await fetch('/api/solve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ facelets })
      });
      const data = await res.json().catch(() => ({ error: SOLVER_DOWN }));
      if (!res.ok) throw new Error(data.error || SOLVER_DOWN);
      if (this.faceletString() !== facelets) {
        this.setSolveLabel('Solve'); // the cube was turned while solving
        return;
      }
      this.searchSolution = { moves: data.moves, facelets, played: false };
      const timeStr = data.seconds !== undefined ? `${data.seconds.toFixed(3)} s` : (data.time_ms !== undefined ? `${(data.time_ms / 1000).toFixed(3)} s` : '');
      this.showSearchCard('Solution', `${data.moves.length} moves · ${timeStr}`, data.moves);
      this.setSolveLabel('Play Solution');
    } catch (err) {
      this.showSearchCard('Solver', '', [], err instanceof TypeError ? SOLVER_DOWN : err.message);
      this.setSolveLabel('Solve');
    }
  }

  playSearchSolution() {
    const solution = this.searchSolution;
    const chips = document.getElementById('search-moves').children;
    solution.played = true;
    this.setSolveLabel('Playing…', true);
    solution.moves.forEach((move, i) => {
      this.renderer.queueMove(move, () => {
        if (this.searchSolution !== solution) return;
        solution.facelets = this.faceletString(); // keeps the card while it plays
        chips[i - 1]?.classList.remove('latest');
        chips[i]?.classList.add('latest');
        if (i === solution.moves.length - 1) this.setSolveLabel('Solve');
      });
    });
  }

  showSearchCard(title, time, moves, error = '') {
    document.getElementById('search-title').textContent = title;
    document.getElementById('search-time').textContent = time;
    document.getElementById('search-moves').replaceChildren(...moves.map(move => {
      const chip = document.createElement('span');
      chip.className = 'history-move';
      chip.textContent = move;
      return chip;
    }));
    document.getElementById('search-error').textContent = error;
    document.getElementById('search-card').hidden = false;
  }

  // A solution (or error) only fits the cube it was shown for; any change drops it
  syncSearchSolution() {
    if (this.searchSolution?.facelets === this.faceletString()) return;
    document.getElementById('search-card').hidden = true;
    if (this.searchSolution) {
      this.searchSolution = null;
      this.setSolveLabel('Solve');
    }
  }

  async performAiSolve() {
    if (this.cubeState.isSolved()) {
      alert('Cube is already solved!');
      return;
    }

    if (this.isAiSolving) return;
    this.isAiSolving = true;

    const btnAi = document.getElementById('btn-solve-ai');
    const originalHtml = btnAi.innerHTML;
    btnAi.disabled = true;
    btnAi.innerHTML = `
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" style="width:16px;height:16px;animation:spin 1s linear infinite;">
        <circle cx="12" cy="12" r="10" stroke-opacity="0.25"></circle>
        <path d="M12 2a10 10 0 0 1 10 10"></path>
      </svg>
      Thinking...
    `;

    try {
      const res = await aiClient.solve(this.cubeState, { method: 'auto' });
      if (!res.success) {
        alert('AI search could not find a solution sequence within limits.');
        return;
      }
      this.openSolverAssistant({ source: 'ai', moves: res.moves, metadata: res });
    } catch (err) {
      console.warn('AI Solve failed:', err);
      this.checkAiStatus();
      document.getElementById('ai-offline-modal')?.classList.add('open');
    } finally {
      this.isAiSolving = false;
      btnAi.disabled = false;
      btnAi.innerHTML = originalHtml;
    }
  }

  renderRecordedSolves() {
    const container = document.getElementById('results-solves-list');
    if (!container) return;
    container.innerHTML = '';
    for (const solve of STAGED_4X4_SOLVES) {
      const card = document.createElement('div');
      card.className = 'solve-replay-card';
      card.innerHTML = `
        <div>
          <div class="solve-replay-head">
            <span class="solve-replay-title">${solve.title}</span>
            <span class="solve-replay-badge">${solve.badge}</span>
          </div>
          <div class="solve-replay-summary">${solve.summary}</div>
        </div>
        <div class="solve-replay-actions">
          <button class="solve-replay-btn" type="button">▶ Watch 3D</button>
          <button class="solve-step-btn" type="button" title="Load scrambled cube and step through manually">Step</button>
        </div>
      `;
      card.querySelector('.solve-replay-btn').addEventListener('click', () => {
        this.loadRecordedSolve(solve, { autoPlay: true });
      });
      card.querySelector('.solve-step-btn').addEventListener('click', () => {
        this.loadRecordedSolve(solve, { autoPlay: false });
      });
      container.appendChild(card);
    }
  }

  loadRecordedSolve(solve, { autoPlay = true } = {}) {
    document.getElementById('results-modal')?.classList.remove('open');
    this.closeSolverAssistant();

    // Switch to 4x4 mode if needed and sync the size toggle buttons
    if (this.cubeState.size !== 4) {
      document.querySelectorAll('#size-toggle .mod-btn').forEach((b) => {
        b.classList.toggle('active', Number(b.dataset.size) === 4);
      });
      this.setCubeSize(4);
    } else {
      this.renderer.reset();
    }

    // Apply the exact scramble instantaneously without polluting user move history
    this.cubeState.reset();
    for (const move of solve.scramble) {
      this.cubeState.applyMove(move, false);
    }
    this.renderer.syncMeshPositions();
    this.updateNet();
    this.updateHistoryUI();
    this.resetTimer();

    const allMoves = solve.stages.flatMap((s) => s.moves);
    this.openSolverAssistant({
      source: 'ai',
      moves: allMoves,
      metadata: {
        method_used: solve.method_used,
        expansions: solve.expansions,
        time_ms: solve.time_ms,
        stages: solve.stages,
      },
    });

    if (autoPlay) {
      // Use a brisk default speed for 80+ move 4x4 replays if slider is still at default 220ms
      const speedSlider = document.getElementById('speed-slider');
      if (speedSlider && parseInt(speedSlider.value, 10) >= 200) {
        speedSlider.value = '110';
        this.renderer.setAnimationDuration(110);
      }
      this.toggleAutoSolve();
    }
  }

  jumpToStage(targetIndex) {
    if (this.renderer.isAnimating) return;
    if (this.isAutoSolving) {
      this.toggleAutoSolve();
    }
    const clamped = Math.max(0, Math.min(targetIndex, this.solutionMoves.length));
    while (this.solutionIndex < clamped) {
      this.cubeState.applyMove(this.solutionMoves[this.solutionIndex], true);
      this.solutionIndex++;
    }
    while (this.solutionIndex > clamped) {
      this.solutionIndex--;
      const inv = INVERSE_MOVES[this.solutionMoves[this.solutionIndex]];
      if (inv) {
        this.cubeState.applyMove(inv, false);
        if (this.cubeState.history.length > 0) {
          this.cubeState.history.pop();
        }
      }
    }
    this.renderer.syncMeshPositions();
    this.updateNet();
    this.updateHistoryUI();
    this.updateSolverUI();
  }

  openSolverAssistant(options = {}) {
    if (this.cubeState.isSolved()) {
      alert('Cube is already solved!');
      return;
    }

    const titleEl = document.getElementById('solver-card-title');
    const aiMetaEl = document.getElementById('solver-ai-meta');

    if (options.source === 'ai') {
      this.solutionSource = 'ai';
      this.solutionMoves = options.moves || [];
      this.aiMetadata = options.metadata || null;
      const stages = options.metadata?.stages;
      if (titleEl) titleEl.textContent = stages ? '4×4 Staged AI Solver' : 'AI Neural Solver';
      if (aiMetaEl && options.metadata) {
        aiMetaEl.style.display = 'block';
        const methodEl = document.getElementById('ai-meta-method');
        const costEl = document.getElementById('ai-meta-cost');
        const statsEl = document.getElementById('ai-meta-stats');
        if (methodEl) methodEl.textContent = `Method: ${options.metadata.method_used}`;
        if (stages) {
          const summary = stages.map(s => `${s.name}:${s.moves.length}`).join(' · ');
          if (costEl) costEl.textContent = summary;
        } else if (costEl) {
          costEl.textContent = `V(s) ≈ ${options.metadata.predicted_cost}`;
        }
        if (statsEl) statsEl.textContent = `${options.metadata.expansions} states • ${options.metadata.time_ms} ms`;
      }
    } else {
      this.solutionSource = 'history';
      this.solutionMoves = getSolutionMoves(this.cubeState);
      this.aiMetadata = null;
      if (titleEl) titleEl.textContent = 'History Solver';
      if (aiMetaEl) aiMetaEl.style.display = 'none';
    }

    if (this.solutionMoves.length === 0) {
      alert('Cube is already solved!');
      return;
    }

    this.solutionIndex = 0;
    const stageLabels = {
      centers: 'Stage 1: Centers',
      edges: 'Stage 2: Edges',
      parity: 'Stage 3: Parity',
      finish: 'Stage 4: Finish'
    };
    if (options.source === 'ai' && options.metadata?.stages) {
      this.solutionSteps = options.metadata.stages
        .filter(s => s.moves.length > 0)
        .map(s => ({ key: s.name, name: stageLabels[s.name] || s.name, moves: s.moves }));
    } else {
      this.solutionSteps = groupSolutionSteps(this.solutionMoves);
    }

    // Build clickable stage jump bar when solving a 4x4 staged solution
    const stagesBar = document.getElementById('solver-stages-bar');
    if (stagesBar) {
      if (options.source === 'ai' && options.metadata?.stages) {
        const shortNames = { centers: '1. Ctr', edges: '2. Edg', parity: '3. Par', finish: '4. Fin' };
        stagesBar.innerHTML = '';
        let offset = 0;
        this.solutionSteps.forEach((step) => {
          const startIdx = offset;
          offset += step.moves.length;
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'stage-jump-pill';
          btn.dataset.start = String(startIdx);
          btn.dataset.end = String(offset);
          btn.title = `Jump to ${step.name} (move ${startIdx + 1})`;
          btn.innerHTML = `<span>${shortNames[step.key] || step.name}</span><span class="stage-jump-count">${step.moves.length}</span>`;
          btn.addEventListener('click', () => this.jumpToStage(startIdx));
          stagesBar.appendChild(btn);
        });
        stagesBar.hidden = false;
      } else {
        stagesBar.hidden = true;
        stagesBar.innerHTML = '';
      }
    }

    const solverCard = document.getElementById('solver-card');
    solverCard.classList.add('active');
    this.updateSolverUI();
  }

  closeSolverAssistant() {
    if (this.isAutoSolving) {
      this.toggleAutoSolve();
    }
    const solverCard = document.getElementById('solver-card');
    solverCard.classList.remove('active');
  }

  updateSolverUI() {
    const currentMoveEl = document.getElementById('solver-current-move');
    const stepCountEl = document.getElementById('solver-step-count');
    const progressEl = document.getElementById('solver-progress');
    const phaseEl = document.getElementById('solver-phase-text');

    const total = this.solutionMoves.length;
    stepCountEl.textContent = `${this.solutionIndex} / ${total}`;

    const pct = total > 0 ? (this.solutionIndex / total) * 100 : 0;
    progressEl.style.width = `${pct}%`;

    if (this.solutionIndex < total) {
      currentMoveEl.textContent = `Turn: ${this.solutionMoves[this.solutionIndex]}`;
      // Determine phase
      let accum = 0;
      for (const group of this.solutionSteps) {
        accum += group.moves.length;
        if (this.solutionIndex < accum) {
          phaseEl.textContent = group.name;
          break;
        }
      }
    } else {
      currentMoveEl.textContent = 'Solved!';
      phaseEl.textContent = 'Complete';
      if (this.isAutoSolving) {
        this.toggleAutoSolve();
      }
    }
    // Highlight active / completed stage pills
    const stagesBar = document.getElementById('solver-stages-bar');
    if (stagesBar && !stagesBar.hidden) {
      stagesBar.querySelectorAll('.stage-jump-pill').forEach((pill) => {
        const start = Number(pill.dataset.start);
        const end = Number(pill.dataset.end);
        pill.classList.toggle('done', this.solutionIndex >= end);
        pill.classList.toggle('active', this.solutionIndex >= start && this.solutionIndex < end);
      });
    }
  }

  executeNextSolutionStep(onDone) {
    if (this.solutionIndex >= this.solutionMoves.length) return;

    const move = this.solutionMoves[this.solutionIndex];
    this.renderer.queueMove(move, () => {
      this.solutionIndex++;
      this.updateSolverUI();
      if (onDone) onDone();
    });
  }

  toggleAutoSolve() {
    const playBtn = document.getElementById('btn-solver-play');
    if (this.isAutoSolving) {
      clearTimeout(this.autoSolveInterval);
      this.isAutoSolving = false;
      playBtn.textContent = '▶ Play';
    } else {
      if (this.solutionIndex >= this.solutionMoves.length) {
        this.jumpToStage(0);
      }
      this.isAutoSolving = true;
      playBtn.textContent = '⏸ Pause';

      const stepLoop = () => {
        if (!this.isAutoSolving) return;
        if (this.solutionIndex >= this.solutionMoves.length) {
          this.toggleAutoSolve();
          return;
        }
        this.executeNextSolutionStep(() => {
          if (!this.isAutoSolving) return;
          this.autoSolveInterval = setTimeout(stepLoop, 30);
        });
      };
      stepLoop();
    }
  }

  // Speedcubing Timer Logic
  toggleTimer() {
    if (this.timerState === 'idle') {
      this.startInspection();
    } else if (this.timerState === 'inspecting') {
      this.startTimer();
    } else if (this.timerState === 'running') {
      this.stopTimer();
    }
  }

  startInspection() {
    this.timerState = 'inspecting';
    this.inspectionCountdown = 15;
    const display = document.getElementById('timer-display');
    display.className = 'timer-display inspecting';
    display.textContent = `15s`;

    clearInterval(this.inspectionInterval);
    this.inspectionInterval = setInterval(() => {
      this.inspectionCountdown--;
      if (this.inspectionCountdown <= 0) {
        clearInterval(this.inspectionInterval);
        this.startTimer();
      } else {
        display.textContent = `${this.inspectionCountdown}s`;
      }
    }, 1000);
  }

  startTimer() {
    clearInterval(this.inspectionInterval);
    this.timerState = 'running';
    this.timerStartTime = performance.now();
    this.moveCountInSolve = 0;

    const display = document.getElementById('timer-display');
    display.className = 'timer-display running';

    document.getElementById('stat-moves').textContent = '0';
    document.getElementById('stat-tps').textContent = '0.0';

    clearInterval(this.timerInterval);
    this.timerInterval = setInterval(() => {
      const elapsed = performance.now() - this.timerStartTime;
      display.textContent = this.formatTime(elapsed);
    }, 16);
  }

  stopTimer() {
    clearInterval(this.timerInterval);
    clearInterval(this.inspectionInterval);
    this.timerState = 'idle';

    const display = document.getElementById('timer-display');
    display.className = 'timer-display ready';
  }

  resetTimer() {
    this.stopTimer();
    document.getElementById('timer-display').textContent = '00:00.00';
    document.getElementById('stat-moves').textContent = '0';
    document.getElementById('stat-tps').textContent = '0.0';
  }

  formatTime(ms) {
    const totalSeconds = Math.floor(ms / 1000);
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds % 60;
    const centiseconds = Math.floor((ms % 1000) / 10);

    const m = String(minutes).padStart(2, '0');
    const s = String(seconds).padStart(2, '0');
    const c = String(centiseconds).padStart(2, '0');

    return `${m}:${s}.${c}`;
  }

  initKeyBindings() {
    window.addEventListener('keydown', (e) => {
      // Don't intercept if an input is focused or modal open
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

      // Escape closes modal / solver
      if (e.key === 'Escape') {
        document.getElementById('shortcuts-modal').classList.remove('open');
        document.getElementById('ai-offline-modal')?.classList.remove('open');
        document.getElementById('results-modal')?.classList.remove('open');
        this.closeSolverAssistant();
        return;
      }

      // 'A' key triggers AI Solver
      if (e.key.toLowerCase() === 'a' && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        this.performAiSolve();
        return;
      }

      // Spacebar starts/stops timer
      if (e.code === 'Space') {
        e.preventDefault();
        this.toggleTimer();
        return;
      }

      // Undo: Ctrl+Z or Cmd+Z
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        const undone = this.cubeState.undoMove();
        if (undone) {
          this.renderer.syncMeshPositions();
          this.updateNet();
          this.updateHistoryUI();
          sounds.playClick();
        }
        return;
      }

      // Camera views (Number keys 1-7)
      const numberToView = {
        '1': 'front',
        '2': 'top',
        '3': 'right',
        '4': 'left',
        '5': 'bottom',
        '6': 'back',
        '7': 'isometric'
      };
      if (numberToView[e.key]) {
        this.renderer.setCameraView(numberToView[e.key]);
        return;
      }

      // Singmaster Face Turns
      const key = e.key.toUpperCase();
      const isShift = e.shiftKey;
      const validFaces = this.cubeState.size === 2
        ? ['U', 'D', 'L', 'R', 'F', 'B']
        : ['U', 'D', 'L', 'R', 'F', 'B', 'M', 'E', 'S'];

      if (validFaces.includes(key)) {
        const move = isShift ? key + "'" : key;
        this.renderer.queueMove(move);
        return;
      }

      // Cube rotations X, Y, Z
      if (['X', 'Y', 'Z'].includes(key)) {
        const move = isShift ? key.toLowerCase() + "'" : key.toLowerCase();
        this.renderer.queueMove(move);
        return;
      }
    });
  }
}

// Bootstrap application on DOM ready
window.addEventListener('DOMContentLoaded', () => {
  window.rubiksApp = new RubiksApp();
});
