import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { MOVE_DEFS, COLOR_THEMES } from '../engine/constants.js';

export class RubiksRenderer {
  constructor(container, cubeState, options = {}) {
    this.container = container;
    this.cubeState = cubeState;
    this.currentThemeName = options.theme || 'classic';
    this.animationDuration = options.animationDuration || 240; // ms
    this.onMoveComplete = options.onMoveComplete || null;

    // Move animation state
    this.isAnimating = false;
    this.moveQueue = [];
    this.pivotGroup = new THREE.Group();

    // Direct drag interaction state
    this.raycaster = new THREE.Raycaster();
    this.mouse = new THREE.Vector2();
    this.dragStart = null;
    this.dragMesh = null;
    this.dragNormal = null;
    this.dragCubiePos = null;
    this.moveTriggeredInDrag = false;

    // Camera animation state
    this.targetCameraPos = null;
    this.cameraAnimStart = 0;
    this.cameraStartPos = new THREE.Vector3();

    this.initScene();
    this.buildCube();
    this.initEvents();
    this.animate();
  }

  initScene() {
    this.scene = new THREE.Scene();
    this.scene.background = null; // Transparent, css provides sleek background

    const width = this.container.clientWidth;
    const height = this.container.clientHeight;

    this.camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    this.camera.position.set(4.9, 3.9, 5.9);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance'
    });
    this.renderer.setSize(width, height);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.container.appendChild(this.renderer.domElement);

    // Controls
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 3.5;
    this.controls.maxDistance = 14.0;
    this.controls.target.set(0, 0, 0);

    // Lighting
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.85);
    this.scene.add(ambientLight);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.4);
    keyLight.position.set(6, 9, 7);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.width = 1024;
    keyLight.shadow.mapSize.height = 1024;
    keyLight.shadow.bias = -0.001;
    this.scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xbad7ff, 0.7);
    fillLight.position.set(-6, -3, -5);
    this.scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0xffdfc4, 0.5);
    rimLight.position.set(-5, 7, -6);
    this.scene.add(rimLight);

    // Soft ground shadow disk beneath the cube
    const shadowGeo = new THREE.PlaneGeometry(6, 6);
    const shadowMat = new THREE.MeshBasicMaterial({
      color: 0x000000,
      transparent: true,
      opacity: 0.35,
      depthWrite: false
    });
    // Create radial gradient for soft shadow
    const canvas = document.createElement('canvas');
    canvas.width = 128;
    canvas.height = 128;
    const ctx = canvas.getContext('2d');
    const grad = ctx.createRadialGradient(64, 64, 10, 64, 64, 64);
    grad.addColorStop(0, 'rgba(0, 0, 0, 0.55)');
    grad.addColorStop(0.5, 'rgba(0, 0, 0, 0.25)');
    grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 128, 128);
    const shadowTexture = new THREE.CanvasTexture(canvas);
    shadowMat.map = shadowTexture;
    shadowMat.transparent = true;

    this.shadowMesh = new THREE.Mesh(shadowGeo, shadowMat);
    this.shadowMesh.rotation.x = -Math.PI / 2;
    this.shadowMesh.position.y = -2.2;
    this.scene.add(this.shadowMesh);

    // Container for all cubie meshes
    this.cubeGroup = new THREE.Group();
    this.scene.add(this.cubeGroup);
    this.scene.add(this.pivotGroup);
  }

  buildCube() {
    // Clear existing meshes
    while (this.cubeGroup.children.length > 0) {
      const child = this.cubeGroup.children[0];
      this.cubeGroup.remove(child);
      if (child.geometry) child.geometry.dispose();
    }

    const theme = COLOR_THEMES[this.currentThemeName] || COLOR_THEMES.classic;
    this.cubieMeshes = new Map(); // id -> Group

    // 2x2 cubies sit at -1 and 1, so they are drawn twice as big (4 units across),
    // and the whole cube is scaled by 3/4 to match a 3x3 on screen. The pivot
    // shares the scale so a turning layer keeps it.
    const unit = this.cubeState.size === 2 ? 2 : 1;
    this.cubeGroup.scale.setScalar(unit === 2 ? 0.75 : 1);
    this.pivotGroup.scale.copy(this.cubeGroup.scale);

    // Base cubie geometry with rounded appearance
    const cubieSize = unit - 0.04;
    const bodyGeometry = new THREE.BoxGeometry(cubieSize, cubieSize, cubieSize);
    const bodyMaterial = new THREE.MeshStandardMaterial({
      color: theme.body,
      roughness: 0.45,
      metalness: 0.1
    });

    // Sticker geometry
    const stickerSize = cubieSize - 0.12;
    const stickerOffset = cubieSize / 2 + 0.003;
    const stickerGeo = new THREE.PlaneGeometry(stickerSize, stickerSize);

    this.cubeState.cubies.forEach(cubie => {
      const cubieRoot = new THREE.Group();
      cubieRoot.position.copy(cubie.position);
      cubieRoot.quaternion.copy(cubie.quaternion);
      cubieRoot.userData.cubieId = cubie.id;

      // Inner body mesh
      const bodyMesh = new THREE.Mesh(bodyGeometry, bodyMaterial);
      bodyMesh.castShadow = true;
      bodyMesh.receiveShadow = true;
      cubieRoot.add(bodyMesh);

      // Add stickers for exterior faces
      const initialPos = cubie.initialPos;

      const addSticker = (faceKey, normal, rotation) => {
        const color = theme[faceKey];
        const stickerMat = new THREE.MeshPhysicalMaterial({
          color: color,
          roughness: 0.22,
          metalness: 0.04,
          clearcoat: 0.35,
          clearcoatRoughness: 0.15
        });

        const stickerMesh = new THREE.Mesh(stickerGeo, stickerMat);
        stickerMesh.position.copy(normal).multiplyScalar(stickerOffset);
        if (rotation) {
          stickerMesh.rotation.set(rotation.x, rotation.y, rotation.z);
        }
        stickerMesh.userData = {
          cubieId: cubie.id,
          face: faceKey,
          normal: normal.clone()
        };
        cubieRoot.add(stickerMesh);
      };

      if (initialPos.y === 1) {
        addSticker('U', new THREE.Vector3(0, 1, 0), { x: -Math.PI / 2, y: 0, z: 0 });
      }
      if (initialPos.y === -1) {
        addSticker('D', new THREE.Vector3(0, -1, 0), { x: Math.PI / 2, y: 0, z: 0 });
      }
      if (initialPos.x === -1) {
        addSticker('L', new THREE.Vector3(-1, 0, 0), { x: 0, y: -Math.PI / 2, z: 0 });
      }
      if (initialPos.x === 1) {
        addSticker('R', new THREE.Vector3(1, 0, 0), { x: 0, y: Math.PI / 2, z: 0 });
      }
      if (initialPos.z === 1) {
        addSticker('F', new THREE.Vector3(0, 0, 1), { x: 0, y: 0, z: 0 });
      }
      if (initialPos.z === -1) {
        addSticker('B', new THREE.Vector3(0, 0, -1), { x: 0, y: Math.PI, z: 0 });
      }

      this.cubeGroup.add(cubieRoot);
      this.cubieMeshes.set(cubie.id, cubieRoot);
    });
  }

  setTheme(themeName) {
    if (!COLOR_THEMES[themeName]) return;
    this.currentThemeName = themeName;
    this.buildCube();
  }

  getTheme() {
    return COLOR_THEMES[this.currentThemeName] || COLOR_THEMES.classic;
  }

  setAnimationDuration(durationMs) {
    this.animationDuration = durationMs;
  }

  /**
   * Queue a move notation for animated execution
   */
  queueMove(moveNotation, callback) {
    this.moveQueue.push({ moveNotation, callback });
    this.processQueue();
  }

  processQueue() {
    if (this.isAnimating || this.moveQueue.length === 0) return;

    const { moveNotation, callback } = this.moveQueue.shift();
    const moveDef = MOVE_DEFS[moveNotation];
    if (!moveDef) {
      console.warn(`Unknown move: ${moveNotation}`);
      this.processQueue();
      return;
    }

    if (this.animationDuration <= 10) {
      // Instant execution mode
      this.cubeState.applyMove(moveNotation);
      this.syncMeshPositions();
      if (callback) callback();
      if (this.onMoveComplete) this.onMoveComplete(moveNotation);
      this.processQueue();
      return;
    }

    this.isAnimating = true;

    // Get cubies involved in this move
    const affectedCubies = this.cubeState.getCubiesForMove(moveDef);
    const affectedMeshes = affectedCubies.map(c => this.cubieMeshes.get(c.id));

    // Reset pivot
    this.pivotGroup.position.set(0, 0, 0);
    this.pivotGroup.rotation.set(0, 0, 0);
    this.pivotGroup.quaternion.identity();

    // Attach affected meshes to pivot
    affectedMeshes.forEach(mesh => {
      this.pivotGroup.attach(mesh);
    });

    const axisVec = new THREE.Vector3(
      moveDef.axis === 'x' ? 1 : 0,
      moveDef.axis === 'y' ? 1 : 0,
      moveDef.axis === 'z' ? 1 : 0
    );

    const targetAngle = moveDef.angle;
    const startTime = performance.now();
    const duration = this.animationDuration;

    const animateStep = (now) => {
      const elapsed = now - startTime;
      const progress = Math.min(elapsed / duration, 1);

      // Smooth cubic ease-in-out
      const ease = progress < 0.5
        ? 4 * progress * progress * progress
        : 1 - Math.pow(-2 * progress + 2, 3) / 2;

      const currentAngle = targetAngle * ease;
      this.pivotGroup.quaternion.setFromAxisAngle(axisVec, currentAngle);

      if (progress < 1) {
        requestAnimationFrame(animateStep);
      } else {
        // Animation finished
        this.pivotGroup.quaternion.setFromAxisAngle(axisVec, targetAngle);
        this.pivotGroup.updateMatrixWorld(true);

        // Re-attach meshes back to cubeGroup
        affectedMeshes.forEach(mesh => {
          this.cubeGroup.attach(mesh);
        });

        // Apply mathematical state update
        this.cubeState.applyMove(moveNotation);
        this.syncMeshPositions();

        this.isAnimating = false;
        if (callback) callback();
        if (this.onMoveComplete) this.onMoveComplete(moveNotation);

        // Process next queued move
        this.processQueue();
      }
    };

    requestAnimationFrame(animateStep);
  }

  syncMeshPositions() {
    this.cubeState.cubies.forEach(cubie => {
      const mesh = this.cubieMeshes.get(cubie.id);
      if (mesh) {
        mesh.position.copy(cubie.position);
        mesh.quaternion.copy(cubie.quaternion);
      }
    });
  }

  /**
   * Reset cube to solved state visually and logically
   */
  reset() {
    this.moveQueue = [];
    this.isAnimating = false;
    this.cubeState.reset();
    this.syncMeshPositions();
  }

  /**
   * Smoothly interpolate camera to a preset view
   */
  setCameraView(viewName) {
    const distance = 7.0;
    const views = {
      front: new THREE.Vector3(0, 0, distance),
      back: new THREE.Vector3(0, 0, -distance),
      left: new THREE.Vector3(-distance, 0, 0),
      right: new THREE.Vector3(distance, 0, 0),
      top: new THREE.Vector3(0, distance, 0.001),
      bottom: new THREE.Vector3(0, -distance, 0.001),
      isometric: new THREE.Vector3(4.9, 3.9, 5.9)
    };

    const target = views[viewName.toLowerCase()];
    if (!target) return;

    this.cameraStartPos.copy(this.camera.position);
    this.targetCameraPos = target.clone();
    this.cameraAnimStart = performance.now();
  }

  initEvents() {
    const dom = this.renderer.domElement;

    window.addEventListener('resize', () => this.onResize());

    // Interactive 3D Face Drag Handling
    dom.addEventListener('pointerdown', (e) => this.onPointerDown(e));
    dom.addEventListener('pointermove', (e) => this.onPointerMove(e));
    window.addEventListener('pointerup', () => this.onPointerUp());
    window.addEventListener('pointercancel', () => this.onPointerUp());
  }

  onResize() {
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  onPointerDown(e) {
    if (this.isAnimating || e.button !== 0) return;

    const rect = this.renderer.domElement.getBoundingClientRect();
    this.mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

    this.raycaster.setFromCamera(this.mouse, this.camera);
    const intersects = this.raycaster.intersectObjects(this.cubeGroup.children, true);

    const hit = intersects.find(item => item.object.userData && item.object.userData.normal);
    if (hit) {
      // User clicked directly on a sticker face!
      const stickerMesh = hit.object;
      const cubieId = stickerMesh.userData.cubieId;
      const cubie = this.cubeState.cubies.find(c => c.id === cubieId);

      // Compute world normal of the clicked sticker
      const worldNormal = stickerMesh.userData.normal.clone()
        .applyQuaternion(hit.object.parent.quaternion)
        .round();

      this.dragStart = { x: e.clientX, y: e.clientY };
      this.dragMesh = stickerMesh;
      this.dragNormal = worldNormal;
      this.dragCubiePos = cubie ? cubie.position.clone() : new THREE.Vector3();
      this.moveTriggeredInDrag = false;

      // Temporarily disable orbit controls so dragging turns the face
      this.controls.enabled = false;
    }
  }

  onPointerMove(e) {
    if (!this.dragStart || this.moveTriggeredInDrag || this.isAnimating) return;

    const dx = e.clientX - this.dragStart.x;
    const dy = e.clientY - this.dragStart.y;
    const dist = Math.hypot(dx, dy);

    if (dist < 18) return; // Threshold in pixels to avoid accidental turns

    // Determine move based on face normal and drag vector
    const move = this.computeMoveFromDrag(dx, dy);
    if (move) {
      this.moveTriggeredInDrag = true;
      this.queueMove(move);
    }
  }

  onPointerUp() {
    this.dragStart = null;
    this.dragMesh = null;
    this.dragNormal = null;
    this.dragCubiePos = null;
    this.moveTriggeredInDrag = false;
    this.controls.enabled = true;
  }

  /**
   * Converts 2D screen drag vector into 3D Singmaster face rotation
   */
  computeMoveFromDrag(screenDx, screenDy) {
    if (!this.dragNormal || !this.dragCubiePos) return null;

    // Project screen drag into 3D world direction
    // Obtain camera right and up vectors in world space
    const camRight = new THREE.Vector3(1, 0, 0).applyQuaternion(this.camera.quaternion);
    const camUp = new THREE.Vector3(0, 1, 0).applyQuaternion(this.camera.quaternion);

    // Screen drag vector in world coordinates
    const worldDrag = new THREE.Vector3()
      .addScaledVector(camRight, screenDx)
      .addScaledVector(camUp, -screenDy)
      .normalize();

    // Project world drag onto the plane of the face (reject the face normal component)
    const projectedDrag = worldDrag.clone().sub(
      this.dragNormal.clone().multiplyScalar(worldDrag.dot(this.dragNormal))
    ).normalize();

    const normal = this.dragNormal;
    const pos = this.dragCubiePos;

    // Determine the dominant drag axis on the face plane
    if (Math.abs(normal.y) > 0.8) {
      // Top (y=1) or Bottom (y=-1) Face
      // Tangents: X and Z
      if (Math.abs(projectedDrag.x) > Math.abs(projectedDrag.z)) {
        // Drag along X -> turns Z slices (F, S, B)
        const isPositive = projectedDrag.x > 0;
        const zLayer = Math.round(pos.z);
        if (normal.y > 0) {
          // Top face (+Y)
          if (zLayer === 1) return isPositive ? "F'" : "F";
          if (zLayer === 0) return isPositive ? "S'" : "S";
          if (zLayer === -1) return isPositive ? "B" : "B'";
        } else {
          // Bottom face (-Y)
          if (zLayer === 1) return isPositive ? "F" : "F'";
          if (zLayer === 0) return isPositive ? "S" : "S'";
          if (zLayer === -1) return isPositive ? "B'" : "B";
        }
      } else {
        // Drag along Z -> turns X slices (L, M, R)
        const isPositive = projectedDrag.z > 0;
        const xLayer = Math.round(pos.x);
        if (normal.y > 0) {
          // Top face (+Y)
          if (xLayer === 1) return isPositive ? "R" : "R'";
          if (xLayer === 0) return isPositive ? "M'" : "M";
          if (xLayer === -1) return isPositive ? "L'" : "L";
        } else {
          // Bottom face (-Y)
          if (xLayer === 1) return isPositive ? "R'" : "R";
          if (xLayer === 0) return isPositive ? "M" : "M'";
          if (xLayer === -1) return isPositive ? "L" : "L'";
        }
      }
    } else if (Math.abs(normal.z) > 0.8) {
      // Front (z=1) or Back (z=-1) Face
      // Tangents: X and Y
      if (Math.abs(projectedDrag.x) > Math.abs(projectedDrag.y)) {
        // Drag along X -> turns Y slices (U, E, D)
        const isPositive = projectedDrag.x > 0;
        const yLayer = Math.round(pos.y);
        if (normal.z > 0) {
          // Front face (+Z)
          if (yLayer === 1) return isPositive ? "U'" : "U";
          if (yLayer === 0) return isPositive ? "E" : "E'";
          if (yLayer === -1) return isPositive ? "D" : "D'";
        } else {
          // Back face (-Z)
          if (yLayer === 1) return isPositive ? "U" : "U'";
          if (yLayer === 0) return isPositive ? "E'" : "E";
          if (yLayer === -1) return isPositive ? "D'" : "D";
        }
      } else {
        // Drag along Y -> turns X slices (L, M, R)
        const isPositive = projectedDrag.y > 0;
        const xLayer = Math.round(pos.x);
        if (normal.z > 0) {
          // Front face (+Z)
          if (xLayer === 1) return isPositive ? "R" : "R'";
          if (xLayer === 0) return isPositive ? "M'" : "M";
          if (xLayer === -1) return isPositive ? "L'" : "L";
        } else {
          // Back face (-Z)
          if (xLayer === 1) return isPositive ? "R'" : "R";
          if (xLayer === 0) return isPositive ? "M" : "M'";
          if (xLayer === -1) return isPositive ? "L" : "L'";
        }
      }
    } else if (Math.abs(normal.x) > 0.8) {
      // Left (x=-1) or Right (x=1) Face
      // Tangents: Z and Y
      if (Math.abs(projectedDrag.z) > Math.abs(projectedDrag.y)) {
        // Drag along Z -> turns Y slices (U, E, D)
        const isPositive = projectedDrag.z > 0;
        const yLayer = Math.round(pos.y);
        if (normal.x > 0) {
          // Right face (+X)
          if (yLayer === 1) return isPositive ? "U" : "U'";
          if (yLayer === 0) return isPositive ? "E'" : "E";
          if (yLayer === -1) return isPositive ? "D'" : "D";
        } else {
          // Left face (-X)
          if (yLayer === 1) return isPositive ? "U'" : "U";
          if (yLayer === 0) return isPositive ? "E" : "E'";
          if (yLayer === -1) return isPositive ? "D" : "D'";
        }
      } else {
        // Drag along Y -> turns Z slices (F, S, B)
        const isPositive = projectedDrag.y > 0;
        const zLayer = Math.round(pos.z);
        if (normal.x > 0) {
          // Right face (+X)
          if (zLayer === 1) return isPositive ? "F'" : "F";
          if (zLayer === 0) return isPositive ? "S'" : "S";
          if (zLayer === -1) return isPositive ? "B" : "B'";
        } else {
          // Left face (-X)
          if (zLayer === 1) return isPositive ? "F" : "F'";
          if (zLayer === 0) return isPositive ? "S" : "S'";
          if (zLayer === -1) return isPositive ? "B'" : "B";
        }
      }
    }

    return null;
  }

  animate() {
    requestAnimationFrame(() => this.animate());

    // Update smooth camera transitions if active
    if (this.targetCameraPos) {
      const elapsed = performance.now() - this.cameraAnimStart;
      const progress = Math.min(elapsed / 450, 1);
      const ease = 1 - Math.pow(1 - progress, 3); // ease-out cubic

      this.camera.position.lerpVectors(this.cameraStartPos, this.targetCameraPos, ease);
      this.controls.target.set(0, 0, 0);

      if (progress >= 1) {
        this.targetCameraPos = null;
      }
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
