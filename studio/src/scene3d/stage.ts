// The three.js side of the 3D view: no React. It draws on demand, not continuously.
import {
  Box3,
  BoxGeometry,
  BufferGeometry,
  Color,
  DirectionalLight,
  DoubleSide,
  EdgesGeometry,
  Group,
  HemisphereLight,
  Float32BufferAttribute,
  InstancedMesh,
  LinearSRGBColorSpace,
  LinearToneMapping,
  Line,
  LineBasicMaterial,
  LineSegments,
  Material,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  MeshDepthMaterial,
  MeshLambertMaterial,
  MeshStandardMaterial,
  Object3D,
  OrthographicCamera,
  PlaneGeometry,
  PCFShadowMap,
  PerspectiveCamera,
  Raycaster,
  Scene,
  TextureLoader,
  Vector2,
  Vector3,
  WebGLRenderer,
  WebGLRenderTarget,
} from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

import {
  direction,
  legend,
  pixelLines,
  sunDirection,
  toWorld,
  verticalFovDeg,
  type Info,
  type Vec3,
} from './geometry';
import { between, GroundHeights } from './ground';

export type Mode = 'natural' | 'class' | 'material';
export type View = 'orbit' | 'top' | 'sensor';
/** The class and material of the water's surfaces, as in the truth layers. */
export const WATER = 'water';

/** The names the class or material colours are a key of. */
export function legendNames(info: Info, mode: 'class' | 'material'): string[] {
  const names =
    mode === 'class'
      ? [...info.objects.map((o) => o.semantic_class), info.ground.semantic_class]
      : [...info.objects.map((o) => o.material), info.ground.material];
  return info.water ? [...names, WATER] : names;
}

interface Extras {
  id: string;
  class: string;
  material: string;
  instance_id: number;
  ground?: boolean;
  /** A surface of the scene's water, and the depth under it. */
  water?: boolean;
  depth_m?: number;
  placeholder?: boolean;
}

/** One drawn copy: the mesh (or instanced mesh and index) and what it is. */
interface Copy {
  mesh: Mesh | InstancedMesh;
  index: number;
  extras: Extras;
}

export interface Overlay {
  /** Screen angle of north, degrees clockwise from up. */
  north: number;
  /** Ground metres per CSS pixel at the point looked at. */
  metresPerPixel: number;
}

const SELECT = 0x35c8ff;
const PROBLEM = 0xff5040;
/** Objects that stand in for something that could not be drawn. */
const STAND_IN = 0xff9a1f;
const MAX_STAND_IN_OUTLINES = 500;
/** How far the ground fades out past what is drawn, in its own longer sides. */
const SKIRT = 2;
/**
 * The light that exposure 0 stands for in natural colour, "as simulated": a run's picture shows
 * an apparent reflectance of 0.4 as white unless the scene has much that is brighter, so the two
 * are about equally bright.
 */
const AS_SIMULATED = 1 / 0.4;
/** Of the shadow map's depth offset: texels of slope, and steps of depth. */
const SLOPE_BIAS = 2;
/** Parts of each of its rounded corners. */
const CORNER_STEPS = 12;
/**
 * Draw this behind whatever lies exactly on it: in the simulation an object on the ground wins
 * over the ground. Only the drawing moves, by a few steps of the depth buffer.
 */
function behind<M extends Material>(material: M): M {
  material.polygonOffset = true;
  material.polygonOffsetFactor = 1;
  material.polygonOffsetUnits = 4;
  return material;
}

export class Stage {
  private renderer: WebGLRenderer;
  private scene = new Scene();
  private content = new Group();
  private marks = new Group();
  /** With the details open, what is merely small is outlined too. */
  private selection = new Group();
  private footprint = new Group();
  private surround = new Group();
  /** The drawn ground of a scene on terrain; none on flat ground, whose height is 0. */
  private ground: GroundHeights | undefined;
  /** Where on terrain the last click landed, (east, north, up). */
  private spot: Vec3 | undefined;
  private pins = new Group();
  private stops = 0;
  private sun = new DirectionalLight(0xffffff, 0);
  /** Light from the sky: neutral, full on level surfaces, less on walls, so shapes show. */
  private sky = new HemisphereLight(0xffffff, new Color().setRGB(0.5, 0.5, 0.5), Math.PI);
  private persp = new PerspectiveCamera(40, 1, 0.1, 1000);
  private ortho = new OrthographicCamera(-1, 1, 1, -1, 0.1, 1000);
  private controls: OrbitControls | undefined;
  private copies: Copy[] = [];
  /** Boxes round everything drawn above or below the ground, for the near plane. */
  private solids: Box3[] = [];
  private originals = new Map<Mesh, Material>();
  private info: Info | undefined;
  private mode: Mode = 'natural';
  private selected: string | undefined;
  private frame = 0;
  private generation = 0;
  view: View = 'orbit';
  /** The reader has turned, moved or zoomed the camera: a change of size then leaves it. */
  private moved = false;
  private aspectDrawn = 0;
  /** Times a frame has been drawn (for tests). */
  frames = 0;
  lastFrameMs = 0;

  constructor(
    private canvas: HTMLCanvasElement,
    private events: {
      pick: (id: string | undefined, spot?: Vec3) => void;
      overlay: (o: Overlay) => void;
    },
  ) {
    // Transparent where nothing is drawn: the page's neutral sky shows there.
    this.renderer = new WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: true,
    });
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = PCFShadowMap;
    this.renderer.setClearColor(0x000000, 0);
    // Multiplies linear light by the exposure and nothing else: at 1 a level surface in full
    // sun shows exactly its own colour.
    this.renderer.toneMappingExposure = AS_SIMULATED;
    this.renderer.toneMapping = LinearToneMapping;
    this.scene.add(this.content, this.surround, this.pins);
    this.scene.add(this.marks, this.selection, this.footprint);
    this.scene.add(this.sun, this.sun.target, this.sky);
    let down: [number, number] | undefined;
    canvas.addEventListener('pointerdown', (e) => (down = [e.clientX, e.clientY]));
    canvas.addEventListener('pointerup', (e) => {
      if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) < 4 && e.button === 0) {
        const picked = this.pickAt(e.clientX, e.clientY);
        this.events.pick(picked, picked === 'ground' ? this.spot : undefined);
      }
      down = undefined;
    });
  }

  dispose() {
    this.generation += 1;
    cancelAnimationFrame(this.frame);
    this.controls?.dispose();
    this.clear();
    this.renderer.dispose();
    // Give the context back once the canvas has left the page. React's strict mode disposes
    // and remakes on the same canvas, whose context must then still work.
    queueMicrotask(() => {
      if (!this.canvas.isConnected) this.renderer.forceContextLoss();
    });
  }

  private clear() {
    for (const group of [
      this.content,
      this.surround,
      this.pins,
      this.marks,
      this.selection,
      this.footprint,
    ]) {
      group.traverse((o) => {
        if (o instanceof Mesh || o instanceof Line) {
          o.geometry.dispose();
          const material = o.material as Material & { map?: { dispose(): void } | null };
          material.map?.dispose();
          material.dispose();
          if (o instanceof Mesh) o.customDepthMaterial?.dispose();
        }
        if (o instanceof InstancedMesh) o.dispose();
      });
      group.clear();
    }
    this.originals.forEach((m) => m.dispose());
    this.originals.clear();
    this.copies = [];
  }

  /** Show a model. `keepView` leaves the camera alone (the same scene saved again). */
  async load(data: ArrayBuffer, info: Info, keepView: boolean) {
    const generation = ++this.generation;
    const loader = new GLTFLoader();
    // Its default loader fetches blob: URLs, which the server's content security policy does
    // not allow; images of blob: URLs it does, so textures are loaded as images.
    loader.register((parser) => {
      parser.textureLoader = new TextureLoader();
      return { name: 'ORSS_image_textures' };
    });
    const gltf = await loader.parseAsync(data, '');
    if (generation !== this.generation) return;
    this.clear();
    this.info = info;
    this.content.add(gltf.scene);
    this.content.updateMatrixWorld(true);
    gltf.scene.traverse((object) => {
      if (!(object instanceof Mesh)) return;
      const old = object.material as MeshStandardMaterial;
      const material = new MeshLambertMaterial({
        color: old.color,
        map: old.map,
        side: old.side,
        transparent: old.transparent,
        opacity: old.opacity,
        alphaTest: old.alphaTest,
        flatShading: old.flatShading,
      });
      old.dispose();
      object.material = material;
      this.originals.set(object, material);
      object.castShadow = !material.transparent;
      object.receiveShadow = true;
      // A depth offset that grows with a surface's slope to the sun, so that a low sun draws no
      // stripes on it (nearly all of them are two-sided, and so shadow themselves). Its own for
      // each mesh: three writes the mesh's texture into it.
      object.customDepthMaterial = new MeshDepthMaterial({
        polygonOffset: true,
        polygonOffsetFactor: SLOPE_BIAS,
        polygonOffsetUnits: SLOPE_BIAS,
      });
      let owner: Object3D | null = object;
      while (owner && !owner.userData['id'] && !owner.userData['instances']) owner = owner.parent;
      if (!owner) return;
      const many = owner.userData['instances'] as Extras[] | undefined;
      if (many && object instanceof InstancedMesh) {
        object.computeBoundingSphere();
        many.forEach((extras, index) => this.copies.push({ mesh: object, index, extras }));
      } else this.copies.push({ mesh: object, index: 0, extras: owner.userData as Extras });
    });
    for (const copy of this.copies)
      if (copy.extras.ground) {
        // Flat ground casts none; hills do, as in the simulation.
        copy.mesh.castShadow = !!info.terrain;
        behind(copy.mesh.material as Material);
      } else if (copy.extras.water) {
        // One colour per part of the bottom: a straight shadow in air would not be the one
        // in water.
        copy.mesh.castShadow = false;
        copy.mesh.receiveShadow = false;
      }
    this.ground = info.terrain ? this.groundHeights() : undefined;
    this.light();
    this.drawSurround();
    this.drawPins();
    this.solids = this.solidBoxes();
    this.drawFootprint();
    this.drawMarks();
    this.setMode(this.mode);
    this.setSelected(this.selected);
    if (!keepView) this.setView(info.camera && this.view === 'sensor' ? 'sensor' : 'orbit');
    else this.setView(this.view, true);
  }

  /** The triangles of the drawn ground, in world axes. */
  private groundHeights() {
    const positions: number[] = [];
    const indices: number[] = [];
    this.content.updateMatrixWorld(true);
    for (const { mesh, extras } of this.copies) {
      if (!extras.ground) continue;
      const first = positions.length / 3;
      const points = mesh.geometry.getAttribute('position');
      const at = new Vector3();
      for (let i = 0; i < points.count; i += 1) {
        at.fromBufferAttribute(points, i).applyMatrix4(mesh.matrixWorld);
        positions.push(at.x, at.y, at.z);
      }
      const index = mesh.geometry.getIndex()!;
      for (let i = 0; i < index.count; i += 1) indices.push(first + index.getX(i));
    }
    return new GroundHeights(positions, indices);
  }

  /** The scene's z of the ground at `(east, north)`: 0 on flat ground. */
  up(east: number, north: number): number {
    if (!this.ground) return 0;
    const [x, , z] = toWorld([east, north, 0], this.info!.origin_m);
    return this.ground.height(x, z) + this.info!.origin_m[2];
  }

  /** A point of the ground, `(east, north)`, in world axes. */
  private onGround(east: number, north: number): Vec3 {
    return toWorld([east, north, this.up(east, north)], this.info!.origin_m);
  }

  private bounds() {
    const info = this.info!;
    const low = toWorld(info.bounds_min_m, info.origin_m);
    const high = toWorld(info.bounds_max_m, info.origin_m);
    const box = new Box3().setFromPoints([new Vector3(...low), new Vector3(...high)]);
    // What could not be drawn must still be in the picture, by its pin.
    for (const o of info.objects) {
      if (o.drawn) continue;
      const place = this.onGround(o.center_m[0], o.center_m[1]);
      box.expandByPoint(new Vector3(...place));
    }
    const size = box.getSize(new Vector3());
    const centre = box.getCenter(new Vector3());
    const radius = Math.max(Math.hypot(size.x, size.y, size.z) / 2, 3);
    return { box, size, centre, radius };
  }

  private solidBoxes(): Box3[] {
    const boxes = this.copies
      .filter((c) => !c.extras.ground && !c.extras.water)
      .map(({ mesh, index }) => {
        mesh.geometry.computeBoundingBox();
        const matrix = new Matrix4();
        if (mesh instanceof InstancedMesh) mesh.getMatrixAt(index, matrix);
        return mesh.geometry
          .boundingBox!.clone()
          .applyMatrix4(matrix.premultiply(mesh.matrixWorld));
      });
    for (const pin of this.pins.children)
      if (pin instanceof LineSegments) boxes.push(new Box3().setFromObject(pin));
    return boxes;
  }

  private light() {
    const info = this.info!;
    const sun = info.sun;
    const { centre, radius, size } = this.bounds();
    const towards = sun
      ? new Vector3(...sunDirection(sun.zenith_deg, sun.azimuth_deg))
      : new Vector3(0.2, 1, 0.3).normalize();
    const height = Math.max(towards.y, 0.35);
    // A level surface in full sun comes out in exactly its own colour.
    this.sun.intensity = sun ? (Math.PI * 0.7) / height : Math.PI * 0.3;
    this.sky.intensity = sun ? Math.PI * 0.3 : Math.PI * (1 - 0.3 * towards.y);
    // Shadows of the tallest thing must fall inside the shadow camera.
    const reach = radius * 1.2 + Math.min(size.y / Math.max(towards.y, 0.1), radius * 3);
    this.sun.position.copy(centre).addScaledVector(towards, reach * 2);
    this.sun.target.position.copy(centre);
    this.sun.castShadow = !!sun;
    const shadow = this.sun.shadow;
    const texels = Math.min(4096, this.renderer.capabilities.maxTextureSize);
    shadow.mapSize.set(texels, texels);
    shadow.map?.dispose();
    shadow.map = null;
    Object.assign(shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach });
    shadow.camera.near = 0.1;
    shadow.camera.far = reach * 4;
    shadow.camera.updateProjectionMatrix();
    shadow.normalBias = (2 * reach) / texels;
    shadow.bias = -0.0002;
  }

  /** The ground has no end in the simulation: carry it past what is drawn, fading out. */
  private drawSurround() {
    const info = this.info!;
    const [w, s, e, n] = info.ground.extent_m;
    const reach = SKIRT * Math.max(e - w, n - s);
    // Water with no outline goes on to the horizon at its own level.
    const level = info.water && !info.water.outline ? info.water.level_m : 0;
    // Spokes from the ground's edge outwards, turning round each corner, so that the ground
    // fades with the distance from it and no seam shows where two sides meet.
    const corners = [
      [e, n],
      [w, n],
      [w, s],
      [e, s],
    ] as const;
    const spokes = corners.flatMap(([east, north], corner) =>
      Array.from({ length: CORNER_STEPS + 1 }, (_, i) => {
        const angle = (corner + i / CORNER_STEPS) * (Math.PI / 2);
        return [
          [east, north],
          [east + reach * Math.cos(angle), north + reach * Math.sin(angle)],
        ] as const;
      }),
    );
    // On terrain the surroundings leave the edge of the mesh at its own height, outwards from
    // the middle.
    const edge = info.terrain?.edge_m;
    const [midEast, midNorth] = [(w + e) / 2, (s + n) / 2];
    const rim = edge?.map((p) => {
      const [dx, dy] = [p[0]! - midEast, p[1]! - midNorth];
      const long = Math.hypot(dx, dy) || 1;
      return [
        toWorld(p, info.origin_m),
        toWorld([p[0]! + (reach * dx) / long, p[1]! + (reach * dy) / long, p[2]!], info.origin_m),
      ];
    });
    const points = rim
      ? rim.flat()
      : spokes.flatMap((spoke) =>
          spoke.map(([east, north]) => toWorld([east, north, level], info.origin_m)),
        );
    const index: number[] = [];
    const around = points.length / 2;
    for (let i = 0; i < around; i += 1) {
      const [a, b] = [2 * i, 2 * ((i + 1) % around)];
      index.push(a, a + 1, b + 1, a, b + 1, b);
    }
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new Float32BufferAttribute(points.flat(), 3));
    geometry.setAttribute(
      'normal',
      new Float32BufferAttribute(
        points.flatMap(() => [0, 1, 0]),
        3,
      ),
    );
    geometry.setAttribute(
      'color',
      new Float32BufferAttribute(
        points.flatMap((_, i) => [1, 1, 1, i % 2 ? 0 : 1]),
        4,
      ),
    );
    geometry.setIndex(index);
    const material = new MeshLambertMaterial({
      vertexColors: true,
      transparent: true,
      depthWrite: false,
      side: DoubleSide,
    });
    this.surround.add(new Mesh(geometry, material));
    this.colourSurround();
  }

  private colourSurround() {
    const info = this.info!;
    // Water with no outline covers the ground to the horizon.
    const sea = info.water && !info.water.outline ? info.water.zones[0] : undefined;
    const under = sea ? WATER : info.ground.semantic_class;
    let colour = (sea ? sea.colour : info.ground.colour) ?? '#c000c0';
    if (this.mode === 'class') colour = this.legendOf('class').get(under)!;
    if (this.mode === 'material')
      colour = this.legendOf('material').get(sea ? WATER : info.ground.material)!;
    for (const child of this.surround.children)
      ((child as Mesh).material as MeshLambertMaterial).color.set(colour);
  }

  /** A diamond on a stalk at the place of an object whose size is not known. */
  private pin(east: number, north: number, colour: number) {
    const info = this.info!;
    const height = Math.max(this.bounds().radius * 0.12, 2);
    const half = height / 6;
    const base = this.up(east, north);
    const at = (x: number, y: number, z: number): Vec3 =>
      toWorld([east + x, north + y, base + z], info.origin_m);
    const top = at(0, 0, height + half);
    const bottom = at(0, 0, height - half);
    const sides = [at(half, 0, height), at(0, half, height), at(-half, 0, height)];
    sides.push(at(0, -half, height));
    const segments: Vec3[] = [at(0, 0, 0), bottom];
    sides.forEach((p, i) => segments.push(p, top, p, bottom, p, sides[(i + 1) % 4]!));
    const geometry = new BufferGeometry().setFromPoints(segments.map((p) => new Vector3(...p)));
    const lines = new LineSegments(
      geometry,
      new LineBasicMaterial({ color: colour, depthTest: false, toneMapped: false }),
    );
    lines.renderOrder = 3;
    return { lines, centre: at(0, 0, height), half };
  }

  private drawPins() {
    for (const o of this.info!.objects) {
      if (o.drawn) continue;
      const made = this.pin(o.center_m[0], o.center_m[1], STAND_IN);
      // An invisible target, so that the pin can be clicked.
      const target = new Mesh(
        new BoxGeometry(made.half * 2, made.half * 2, made.half * 2),
        new MeshBasicMaterial({ visible: false }),
      );
      target.position.set(...made.centre);
      target.userData['pin'] = o.id;
      this.pins.add(made.lines, target);
    }
    this.pins.updateMatrixWorld(true);
  }

  private line(points: Vec3[], colour: number, onTop = true) {
    const geometry = new BufferGeometry().setFromPoints(points.map((p) => new Vector3(...p)));
    const line = new Line(
      geometry,
      new LineBasicMaterial({ color: colour, depthTest: !onTop, toneMapped: false }),
    );
    line.renderOrder = 2;
    return line;
  }

  private drawFootprint() {
    const info = this.info!;
    const corners = info.camera?.footprint_m;
    if (!corners) return;
    // On hills the frame and its pixels' edges are laid along the ground, piece by piece.
    const pieces = this.ground ? 64 : 1;
    const along = (a: readonly number[], b: readonly number[], count: number) =>
      between(a, b, count).map(([east, north]) => this.onGround(east, north));
    const sides = corners.flatMap((c, i) => along(c, corners[(i + 1) % 4]!, pieces).slice(0, -1));
    const points = [...sides, this.onGround(corners[0]![0]!, corners[0]![1]!)];
    this.footprint.add(this.line(points, 0xffd000));
    const { columns, rows } = info.camera!;
    const lines = pixelLines(corners, columns, rows);
    const ends = lines.flatMap((from, i) => {
      if (i % 2) return [];
      const laid = along(from, lines[i + 1]!, this.ground ? 24 : 1);
      return laid.slice(1).flatMap((to, j) => [new Vector3(...laid[j]!), new Vector3(...to)]);
    });
    const grid = new LineSegments(
      new BufferGeometry().setFromPoints(ends),
      new LineBasicMaterial({
        color: 0xffd000,
        transparent: true,
        opacity: 0.35,
        depthTest: false,
      }),
    );
    grid.renderOrder = 2;
    this.footprint.add(grid);
  }

  /** The oriented box of one copy, as edges. */
  private outline(copy: Copy, colour: number) {
    const geometry = copy.mesh.geometry;
    geometry.computeBoundingBox();
    const box = geometry.boundingBox!;
    const size = box.getSize(new Vector3());
    const centre = box.getCenter(new Vector3());
    const local = new BoxGeometry(size.x, size.y, size.z).translate(centre.x, centre.y, centre.z);
    const edges = new EdgesGeometry(local);
    local.dispose();
    const matrix = new Matrix4();
    if (copy.mesh instanceof InstancedMesh) copy.mesh.getMatrixAt(copy.index, matrix);
    matrix.premultiply(copy.mesh.matrixWorld);
    edges.applyMatrix4(matrix);
    const lines = new LineSegments(
      edges,
      new LineBasicMaterial({ color: colour, depthTest: false, toneMapped: false }),
    );
    lines.renderOrder = 3;
    return lines;
  }

  private drawMarks() {
    const standIns = this.copies.filter((c) => c.extras.placeholder);
    for (const copy of standIns.slice(0, MAX_STAND_IN_OUTLINES))
      this.marks.add(this.outline(copy, STAND_IN));
    const flagged = this.info!.objects.filter((o) => o.problems.length);
    const bad = new Set(flagged.map((o) => o.id));
    const seen = new Set<string>();
    for (const copy of this.copies) {
      if (!bad.has(copy.extras.id) || seen.has(copy.extras.id)) continue;
      seen.add(copy.extras.id);
      this.marks.add(this.outline(copy, PROBLEM));
    }
  }

  /** Class and material colours are a key, not light: at exposure 0 they are drawn as given. */
  private expose() {
    const base = this.mode === 'natural' ? AS_SIMULATED : 1;
    this.renderer.toneMappingExposure = base * 2 ** this.stops;
  }

  /** Exposure in stops: each one doubles the light. */
  setExposure(stops: number) {
    this.stops = stops;
    this.expose();
    this.render();
  }

  /**
   * The instance id at each pixel of the sensor's image (0: ground or nothing), row 0 at the
   * top: what the view puts where, to hold against the simulator's instance truth.
   */
  instanceMask(): { columns: number; rows: number; ids: Int32Array } {
    const camera = this.info!.camera!;
    const { columns, rows } = camera;
    const saved = new Map<Mesh, Material>();
    const colours = new Map<InstancedMesh, InstancedMesh['instanceColor']>();
    for (const { mesh, index, extras } of this.copies) {
      if (!saved.has(mesh)) {
        const own = this.originals.get(mesh) as MeshLambertMaterial;
        saved.set(mesh, mesh.material as Material);
        if (mesh instanceof InstancedMesh) {
          colours.set(mesh, mesh.instanceColor);
          mesh.instanceColor = null;
        }
        const flat = new MeshBasicMaterial({
          side: DoubleSide,
          toneMapped: false,
          // Only the cut-outs of a mask may remove pixels, not the colours of a texture.
          map: own.alphaTest > 0 ? own.map : null,
          alphaTest: own.alphaTest,
        });
        mesh.material = extras.ground ? behind(flat) : flat;
      }
      const id = extras.ground ? 0 : extras.instance_id;
      const colour = new Color().setRGB(
        (id & 255) / 255,
        ((id >> 8) & 255) / 255,
        ((id >> 16) & 255) / 255,
        LinearSRGBColorSpace,
      );
      if (mesh instanceof InstancedMesh) mesh.setColorAt(index, colour);
      else (mesh.material as MeshBasicMaterial).color.copy(colour);
    }
    const hidden = [this.surround, this.pins, this.marks, this.selection, this.footprint];
    hidden.forEach((group) => (group.visible = false));
    const shown = this.persp.clone();
    shown.fov = verticalFovDeg(camera);
    shown.aspect = columns / rows;
    shown.position.set(...toWorld(camera.position_m, this.info!.origin_m));
    shown.up.set(...direction(camera.up));
    shown.lookAt(shown.position.clone().add(new Vector3(...direction(camera.forward))));
    shown.updateProjectionMatrix();
    const target = new WebGLRenderTarget(columns, rows);
    this.renderer.setRenderTarget(target);
    this.renderer.render(this.scene, shown);
    const pixels = new Uint8Array(columns * rows * 4);
    this.renderer.readRenderTargetPixels(target, 0, 0, columns, rows, pixels);
    this.renderer.setRenderTarget(null);
    target.dispose();
    hidden.forEach((group) => (group.visible = true));
    for (const [mesh, material] of saved) {
      (mesh.material as Material).dispose();
      mesh.material = material;
      if (mesh instanceof InstancedMesh) mesh.instanceColor = colours.get(mesh)!;
    }
    const ids = new Int32Array(columns * rows);
    for (let row = 0; row < rows; row += 1)
      for (let column = 0; column < columns; column += 1) {
        const at = 4 * ((rows - 1 - row) * columns + column);
        if (pixels[at + 3])
          ids[row * columns + column] =
            pixels[at]! + (pixels[at + 1]! << 8) + (pixels[at + 2]! << 16);
      }
    this.render();
    return { columns, rows, ids };
  }

  setSelected(id: string | undefined) {
    this.selected = id;
    this.selection.children.forEach((c) => (c as LineSegments).geometry.dispose());
    this.selection.clear();
    for (const copy of this.copies)
      if (copy.extras.id === id && !copy.extras.ground && !copy.extras.water)
        this.selection.add(this.outline(copy, SELECT));
    const pinned = this.info?.objects.find((o) => o.id === id && !o.drawn);
    if (pinned) this.selection.add(this.pin(pinned.center_m[0], pinned.center_m[1], SELECT).lines);
    this.render();
  }

  private legendOf(mode: 'class' | 'material') {
    return legend(legendNames(this.info!, mode));
  }

  setMode(mode: Mode) {
    this.mode = mode;
    this.expose();
    if (!this.info) return;
    this.colourSurround();
    const colours = mode === 'natural' ? new Map<string, string>() : this.legendOf(mode);
    const done = new Set<Mesh>();
    for (const { mesh, index, extras } of this.copies) {
      const natural = this.originals.get(mesh) as MeshLambertMaterial;
      if (mode === 'natural') {
        mesh.material = natural;
        continue;
      }
      if (!done.has(mesh)) {
        done.add(mesh);
        if (mesh.material !== natural) (mesh.material as Material).dispose();
        const plain = new MeshLambertMaterial({
          side: DoubleSide,
          flatShading: natural.flatShading,
        });
        mesh.material = extras.ground ? behind(plain) : plain;
      }
      const colour = new Color(colours.get(mode === 'class' ? extras.class : extras.material)!);
      if (mesh instanceof InstancedMesh) {
        mesh.setColorAt(index, colour);
        mesh.instanceColor!.needsUpdate = true;
      } else (mesh.material as MeshLambertMaterial).color.copy(colour);
    }
    if (mode === 'natural')
      for (const { mesh } of this.copies)
        if (mesh instanceof InstancedMesh && mesh.instanceColor) {
          mesh.instanceColor = null;
          (mesh.material as Material).needsUpdate = true;
        }
    this.render();
  }

  /** The camera in use. */
  private get camera() {
    return this.view === 'top' ? this.ortho : this.persp;
  }

  private aspect() {
    return this.canvas.clientWidth / Math.max(this.canvas.clientHeight, 1);
  }

  setView(view: View, keep = false) {
    const info = this.info;
    if (!info) return;
    if (view === 'sensor' && !info.camera) view = 'orbit';
    const same = keep && view === this.view;
    this.view = view;
    this.canvas.dataset['view'] = view;
    this.resize(false);
    if (same && view !== 'sensor') return this.render();
    this.moved = false;
    this.controls?.dispose();
    this.controls = undefined;
    if (view === 'sensor') {
      const camera = info.camera!;
      const position = new Vector3(...toWorld(camera.position_m, info.origin_m));
      this.persp.fov = verticalFovDeg(camera);
      this.persp.aspect = camera.columns / camera.rows;
      this.persp.position.copy(position);
      this.persp.up.set(...direction(camera.up));
      this.persp.lookAt(position.clone().add(new Vector3(...direction(camera.forward))));
      this.depthRange();
      this.persp.updateProjectionMatrix();
      this.render();
      return;
    }
    const target = this.aim();
    const controls = new OrbitControls(this.camera, this.canvas);
    controls.target.copy(target);
    controls.maxPolarAngle = Math.PI / 2 - 0.02;
    controls.enableRotate = view !== 'top';
    controls.screenSpacePanning = view === 'top';
    if (view === 'top') controls.mouseButtons = { LEFT: 2, MIDDLE: 1, RIGHT: 2 };
    controls.update();
    controls.addEventListener('change', () => this.render());
    // A click that only picks an object starts and ends where it was.
    let from = '';
    const pose = () => [...this.camera.position, ...controls.target, this.ortho.zoom].join(' ');
    controls.addEventListener('start', () => (from = pose()));
    controls.addEventListener('end', () => (this.moved ||= pose() !== from));
    this.controls = controls;
    this.depthRange();
    this.render();
  }

  /** Put the camera of the orbit or top view where the whole of what is pictured fills it.
   * Returns what is looked at. */
  private aim() {
    const info = this.info!;
    const { box, centre, radius } = this.bounds();
    // On terrain the middle of what is framed is up there with it.
    const target = new Vector3(centre.x, this.ground ? centre.y : 0, centre.z);
    if (this.view === 'top') {
      const span = box.getSize(new Vector3());
      const half = Math.max(span.z / 2, span.x / 2 / this.aspect(), 3) * 1.15;
      this.fitOrtho(half);
      this.ortho.zoom = 1;
      this.ortho.up.set(0, 0, -1); // north is up the screen
      this.ortho.position.set(target.x, box.max.y + radius * 4, target.z);
      this.ortho.lookAt(target);
      return target;
    }
    this.persp.fov = 40;
    this.persp.aspect = this.aspect();
    this.persp.up.set(0, 1, 0);
    const away = radius / Math.sin((20 * Math.PI) / 180) / Math.min(1, this.aspect());
    // From the south and a little west, looking north.
    const from = new Vector3(-0.25, 0.7, 0.67).normalize();
    // The camera's frame, as far as it lies on the scene: a camera looking near the horizon
    // sees kilometres of ground, which would leave the scene a dot.
    // On terrain the whole box is framed: the hills as much as what stands on them.
    if (this.ground) {
      const [a, b] = [box.min, box.max];
      const all = [0, 1, 2, 3, 4, 5, 6, 7].map(
        (i) => new Vector3(i & 1 ? b.x : a.x, i & 2 ? b.y : a.y, i & 4 ? b.z : a.z),
      );
      return this.fit(all, from, away);
    }
    const corners = info.camera?.footprint_m?.map((c) => {
      const point = new Vector3(...toWorld([c[0], c[1], 0], info.origin_m));
      point.x = Math.min(Math.max(point.x, box.min.x), box.max.x);
      point.z = Math.min(Math.max(point.z, box.min.z), box.max.z);
      return point;
    });
    if (corners) {
      const seen = new Box3().setFromPoints(corners).getSize(new Vector3());
      const all = box.getSize(new Vector3());
      // A frame that only grazes the scene says nothing about where to look.
      if (seen.x > all.x / 4 && seen.z > all.z / 4) return this.fit(corners, from, away);
    }
    this.persp.position.copy(centre).addScaledVector(from, away);
    this.persp.lookAt(centre);
    return centre;
  }

  /** The scene from straight above in natural colour, north up: `widthM` metres of ground
   * around the middle of its objects, as a picture of `width` by `height` pixels. */
  topView(widthM: number, width: number, height: number): HTMLCanvasElement | undefined {
    const info = this.info;
    if (!info) return;
    const middle = (axis: 0 | 1) => {
      const values = info.objects.map((o) => o.center_m[axis]).sort((a, b) => a - b);
      return values[values.length >> 1] ?? 0;
    };
    const centre = new Vector3(...this.onGround(middle(0), middle(1)));
    const { box, radius } = this.bounds();
    const half = widthM / 2;
    const camera = new OrthographicCamera(
      -half,
      half,
      (half * height) / width,
      (-half * height) / width,
      0.1,
      radius * 10 + box.max.y - Math.min(info.terrain?.lowest_m ?? 0, 0),
    );
    camera.up.set(0, 0, -1);
    camera.position.set(centre.x, box.max.y + radius * 4, centre.z);
    camera.lookAt(centre.x, this.ground ? centre.y : 0, centre.z);
    const overlays = [this.pins, this.marks, this.selection, this.footprint];
    const seen = overlays.map((g) => g.visible);
    overlays.forEach((g) => (g.visible = false));
    const mode = this.mode;
    this.setMode('natural');
    // A wide image reaches past where the surroundings have faded out; the ground has no end.
    // Under the bottom of water and valleys too, or it would hide them.
    const under = toWorld([0, 0, this.lowest()], info.origin_m)[1] - 1;
    const beyond = this.endlessGround(widthM, centre, under);
    camera.far = Math.max(camera.far, camera.position.y - under + 1);
    camera.updateProjectionMatrix();
    this.renderer.setPixelRatio(1);
    this.renderer.setSize(width, height, false);
    this.renderer.render(this.scene, camera);
    if (beyond) {
      this.scene.remove(beyond);
      beyond.geometry.dispose();
      (beyond.material as MeshLambertMaterial).dispose();
    }
    const picture = document.createElement('canvas');
    Object.assign(picture, { width, height });
    picture.getContext('2d')!.drawImage(this.canvas, 0, 0, width, height);
    overlays.forEach((g, i) => (g.visible = seen[i]!));
    this.setMode(mode);
    // Back as it was, before the browser shows a frame.
    this.resize(false);
    this.draw();
    return picture;
  }

  /** A plane of the surroundings' colour under everything, or nothing where there is none. */
  private endlessGround(widthM: number, centre: Vector3, y: number) {
    const around = this.surround.children[0] as Mesh | undefined;
    if (!around) return;
    const material = (around.material as MeshLambertMaterial).clone();
    Object.assign(material, { transparent: false, vertexColors: false, depthWrite: true });
    const plane = new Mesh(new PlaneGeometry(2 * widthM, 2 * widthM), material);
    plane.rotation.x = -Math.PI / 2;
    plane.position.set(centre.x, y, centre.z);
    this.scene.add(plane);
    return plane;
  }

  /** Looking from direction `from`, so near that the points (the frame of what is pictured) take
   * 80 % of the picture's width, or of its height if that comes first. Returns what is looked at. */
  private fit(points: Vector3[], from: Vector3, away: number) {
    const centre = new Box3().setFromPoints(points).getCenter(new Vector3());
    const target = centre.clone();
    let distance = away;
    for (let step = 0; step < 8; step += 1) {
      this.persp.position.copy(target).addScaledVector(from, distance);
      this.persp.lookAt(target);
      this.persp.updateMatrixWorld();
      this.persp.updateProjectionMatrix();
      const seen = new Box3().setFromPoints(points.map((p) => p.clone().project(this.persp)));
      const size = seen.getSize(new Vector3());
      const middle = seen.getCenter(new Vector3());
      // What is in the middle of the picture moves to the middle of the frame.
      const half = distance * Math.tan((this.persp.fov * Math.PI) / 360);
      const right = new Vector3().setFromMatrixColumn(this.persp.matrixWorld, 0);
      const up = new Vector3().setFromMatrixColumn(this.persp.matrixWorld, 1);
      target
        .addScaledVector(right, middle.x * half * this.persp.aspect)
        .addScaledVector(up, middle.y * half);
      // The picture is 2 wide and 2 high in these units.
      const fill = Math.max(size.x / 1.6, size.y / 1.6);
      if (!Number.isFinite(fill) || fill <= 0) break;
      distance *= fill;
    }
    this.persp.position.copy(target).addScaledVector(from, distance);
    this.persp.lookAt(target);
    return target;
  }

  private fitOrtho(halfHeight: number) {
    const half = halfHeight * this.aspect();
    Object.assign(this.ortho, { left: -half, right: half, top: halfHeight, bottom: -halfHeight });
    this.ortho.updateProjectionMatrix();
  }

  /** Outline these objects and bring them into the picture, keeping the direction of view. */
  frameObjects(ids: string[]) {
    if (!this.info || !ids.length) return;
    const wanted = new Set(ids);
    if (this.view === 'sensor') this.setView('orbit');
    this.selection.children.forEach((c) => (c as LineSegments).geometry.dispose());
    this.selection.clear();
    for (const copy of this.copies)
      if (copy.extras.id && wanted.has(copy.extras.id) && !copy.extras.ground)
        this.selection.add(this.outline(copy, SELECT));
    for (const o of this.info.objects)
      if (wanted.has(o.id) && !o.drawn)
        this.selection.add(this.pin(o.center_m[0], o.center_m[1], SELECT).lines);
    const box = new Box3().setFromObject(this.selection);
    if (box.isEmpty() || !this.controls) return this.render();
    this.moved = true;
    const centre = box.getCenter(new Vector3());
    // Some of what is around them too, so that one can see where they are.
    const radius = Math.max(box.getSize(new Vector3()).length() / 2, 2) * 1.6;
    const move = centre.clone().sub(this.controls.target);
    if (this.view === 'top') {
      this.camera.position.add(new Vector3(move.x, 0, move.z));
      this.controls.target.add(new Vector3(move.x, 0, move.z));
      const half = Math.min(this.ortho.top, this.ortho.right);
      this.ortho.zoom = half / radius;
      this.ortho.updateProjectionMatrix();
    } else {
      const away = this.persp.position.clone().sub(this.controls.target).normalize();
      const distance = radius / Math.sin((20 * Math.PI) / 180) / Math.min(1, this.aspect());
      this.controls.target.copy(centre);
      this.persp.position.copy(centre).addScaledVector(away, distance);
    }
    this.controls.update();
    this.depthRange();
    this.render();
  }

  /** The height of the lowest thing there is, metres: an object, the ground or the bottom of
   * the water. */
  private lowest() {
    const { water, terrain, bounds_min_m } = this.info!;
    const depths = water?.zones.map((z) => z.depth_m) ?? [];
    const deepest = water ? water.level_m - Math.max(...depths, 0) : 0;
    return Math.min(bounds_min_m[2], terrain?.lowest_m ?? 0, deepest, 0);
  }

  /**
   * Near and far planes. The near plane is as far out as it can be without cutting anything
   * off, for the depth buffer's steps grow as it comes closer: nothing in the picture is
   * nearer than the ground or the nearest object, foreshortened at the picture's corners.
   * (The fading ground reaches behind the camera; its corners say nothing about what is in
   * front.)
   */
  private depthRange() {
    const info = this.info!;
    const camera = this.camera;
    const [w, s, e, n] = info.ground.extent_m;
    const reach = SKIRT * Math.max(e - w, n - s);
    const [west, south, east, north] = [w - reach, s - reach, e + reach, n + reach];
    const bottom = this.lowest();
    const top = Math.max(info.bounds_max_m[2], info.terrain?.highest_m ?? 0, 0);
    const forward = camera.getWorldDirection(new Vector3());
    let nearest = Infinity;
    let far = 0;
    for (const e of [west, east])
      for (const n of [south, north])
        for (const u of [bottom, top]) {
          const d = new Vector3(...toWorld([e, n, u], info.origin_m))
            .sub(camera.position)
            .dot(forward);
          nearest = Math.min(nearest, d);
          far = Math.max(far, d);
        }
    far = Math.max(far * 1.2, 10);
    let near = nearest * 0.5;
    if (camera === this.persp) {
      const [, ground] = toWorld([0, 0, 0], info.origin_m);
      const half = Math.tan((this.persp.fov * Math.PI) / 360);
      const corner = 1 / Math.hypot(1, half, half * this.persp.aspect);
      const { x, y, z } = camera.position;
      const height = this.ground
        ? this.ground.distance(x, y, z)
        : Math.abs(camera.position.y - ground);
      const nearestSolid = this.solids.reduce(
        (d, box) => Math.min(d, box.distanceToPoint(camera.position)),
        height,
      );
      near = nearestSolid * corner * 0.9;
    }
    camera.near = Math.max(near, 0.05);
    camera.far = far;
    camera.updateProjectionMatrix();
  }

  /** Size the drawing buffer to the canvas; in the sensor view the canvas has the image's
      shape, set by the page. */
  resize(redraw = true) {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    if (!width || !height) return;
    const changed = this.canvas.width !== 0 && this.aspectDrawn !== width / height;
    this.aspectDrawn = width / height;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(width, height, false);
    if (this.view === 'orbit') {
      this.persp.aspect = width / height;
      this.persp.updateProjectionMatrix();
    } else if (this.view === 'top') this.fitOrtho(this.ortho.top);
    if (changed && !this.moved && this.controls && this.view !== 'sensor') {
      this.controls.target.copy(this.aim());
      this.controls.update();
    }
    if (redraw) this.render();
  }

  render() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.draw();
    });
  }

  private draw() {
    if (!this.info) return;
    if (this.view === 'orbit') this.depthRange();
    const start = performance.now();
    this.renderer.render(this.scene, this.camera);
    this.lastFrameMs = performance.now() - start;
    this.frames += 1;
    this.canvas.dataset['frames'] = `${this.frames}`;
    this.canvas.dataset['revision'] = this.info.revision;
    this.events.overlay(this.overlay());
  }

  /** Milliseconds a frame takes, the GPU waited for. */
  frameTime(frames = 10) {
    const gl = this.renderer.getContext();
    const pixel = new Uint8Array(4);
    const start = performance.now();
    for (let i = 0; i < frames; i += 1) {
      this.renderer.render(this.scene, this.camera);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    }
    return (performance.now() - start) / frames;
  }

  /** Where a point of the scene (east, north, up) is on the canvas, in CSS pixels. */
  project(enu: Vec3): [number, number] {
    const p = new Vector3(...toWorld(enu, this.info!.origin_m)).project(this.camera);
    const { clientWidth: w, clientHeight: h } = this.canvas;
    return [((p.x + 1) / 2) * w, ((1 - p.y) / 2) * h];
  }

  private overlay(): Overlay {
    const camera = this.camera;
    camera.updateMatrixWorld();
    const forward = camera.getWorldDirection(new Vector3());
    // Where the middle of the view meets the ground.
    const level = this.ground ? this.ground.height(camera.position.x, camera.position.z) : 0;
    const target =
      this.controls?.target.clone() ??
      camera.position.clone().addScaledVector(forward, (level - camera.position.y) / forward.y);
    const step = Math.max(camera.position.distanceTo(target) / 100, 0.01);
    const a = target.clone().project(camera);
    const b = target
      .clone()
      .add(new Vector3(0, 0, -step))
      .project(camera);
    const { clientWidth: w, clientHeight: h } = this.canvas;
    const north = (Math.atan2((b.x - a.x) * w, (b.y - a.y) * h) * 180) / Math.PI;
    const metresPerPixel =
      this.view === 'top'
        ? (this.ortho.top - this.ortho.bottom) / this.ortho.zoom / h
        : (2 * camera.position.distanceTo(target) * Math.tan((this.persp.fov * Math.PI) / 360)) / h;
    return { north, metresPerPixel };
  }

  private pickAt(clientX: number, clientY: number): string | undefined {
    const rect = this.canvas.getBoundingClientRect();
    const at = new Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      1 - ((clientY - rect.top) / rect.height) * 2,
    );
    const ray = new Raycaster();
    ray.setFromCamera(at, this.camera);
    const targets = this.pins.children.filter((c) => c.userData['pin']);
    const pinned = ray.intersectObjects(targets, false)[0];
    if (pinned) return pinned.object.userData['pin'] as string;
    const hit = ray.intersectObject(this.content, true)[0];
    this.spot = undefined;
    if (!hit) return undefined;
    if (this.info!.terrain) {
      const { origin_m } = this.info!;
      this.spot = [hit.point.x + origin_m[0], origin_m[1] - hit.point.z, hit.point.y + origin_m[2]];
    }
    const found = this.copies.find(
      (c) => c.mesh === hit.object && (hit.instanceId ?? 0) === c.index,
    )?.extras;
    if (!found?.water) return found?.id;
    // The depth is that of the bottom straight under the point clicked.
    ray.set(hit.point, new Vector3(0, -1, 0));
    const under = ray.intersectObject(this.content, true).find((h) => {
      const extras = this.copies.find((c) => c.mesh === h.object)?.extras;
      return extras?.depth_m !== undefined;
    });
    const depth = this.copies.find((c) => c.mesh === (under ?? hit).object)?.extras.depth_m;
    return depth === undefined ? undefined : `${WATER}:${depth}`;
  }

  // Keyboard moves.
  orbit(azimuth: number, polar: number) {
    this.moved = true;
    const controls = this.controls;
    if (!controls || this.view === 'top') return this.pan(-azimuth * 5, polar * 5);
    const offset = this.camera.position.clone().sub(controls.target);
    const radius = offset.length();
    const theta = Math.atan2(offset.x, offset.z) + azimuth;
    const phi = Math.min(Math.max(Math.acos(offset.y / radius) + polar, 0.02), Math.PI / 2 - 0.02);
    this.camera.position
      .set(
        radius * Math.sin(phi) * Math.sin(theta),
        radius * Math.cos(phi),
        radius * Math.sin(phi) * Math.cos(theta),
      )
      .add(controls.target);
    this.camera.lookAt(controls.target);
    controls.update();
    this.render();
  }

  /** Move the view by a share of its height: positive right and up. */
  pan(right: number, up: number) {
    this.moved = true;
    const controls = this.controls;
    if (!controls) return;
    const scale = this.overlay().metresPerPixel * this.canvas.clientHeight;
    const camera = this.camera;
    const x = new Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
    const y = new Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
    const move = x.multiplyScalar(right * scale).addScaledVector(y, up * scale);
    camera.position.add(move);
    controls.target.add(move);
    controls.update();
    this.render();
  }

  zoom(factor: number) {
    this.moved = true;
    const controls = this.controls;
    if (!controls) return;
    if (this.view === 'top') {
      this.ortho.zoom /= factor;
      this.ortho.updateProjectionMatrix();
    } else this.camera.position.sub(controls.target).multiplyScalar(factor).add(controls.target);
    controls.update();
    this.render();
  }
}
