import React, { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Html, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type {
  FirefightingUnit,
  MapLayer,
  StaticTerrainGrids,
  WeatherInput,
} from "../types/fireline";

export type VisualTheme = "realistic" | "scientific" | "intelligence";
export type QualityPreset = "low" | "medium" | "high";
export type CameraPreset = "overview" | "drone" | "ground" | "fire" | "topdown";

interface Terrain3DProps {
  secondaryGeoUnit?: string;
  selectedLink?: string;
  connections?: Array<{ source: string; target: string }>;
  onDemand?: boolean;
  staticGrids: StaticTerrainGrids | null;
  fireGrid: number[][] | null;
  riskGrid: number[][] | null;
  units: FirefightingUnit[];
  weather?: Pick<WeatherInput, "wind_speed_mps" | "wind_direction_deg"> | null;
  activeLayer: MapLayer;
  riskOpacity: number;
  exaggeration: number;
  visualTheme: VisualTheme;
  quality: QualityPreset;
  cameraPreset: CameraPreset;
  resetSignal: number;
  selectedCell?: { r: number; c: number } | null;
  selectedGeoUnit?: string | null;
  geoFocusSignal?: number;
  showBoundaries?: boolean;
  onSelectCell?: (row: number, col: number) => void;
  onSelectGeoUnit?: (uid: string) => void;
}

function createForestFloorTexture(): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#e9e5cf";
  ctx.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 2400; i++) {
    const h = (i * 2654435761) >>> 0;
    const x = h % 256;
    const y = (h >>> 8) % 256;
    const sz = 1 + (h % 3);
    ctx.fillStyle =
      i % 3 === 0
        ? "rgba(68,64,60,0.28)"
        : i % 3 === 1
          ? "rgba(34,84,61,0.22)"
          : "rgba(120,113,108,0.22)";
    ctx.fillRect(x, y, sz, sz);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(16, 16);
  tex.needsUpdate = true;
  return tex;
}

// Repeatable variation keeps individual trees anchored between simulation steps.
function randomAt(n: number) {
  n = Math.imul(n ^ (n >>> 16), 0x7feb352d);
  n = Math.imul(n ^ (n >>> 15), 0x846ca68b);
  return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
}

function crownGeometry(pine: boolean) {
  const positions: number[] = [], colors: number[] = [];
  const part = (g: THREE.BufferGeometry, bark = false) => {
    const pos = g.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
      const jitter = randomAt(Math.round(173*x + 789*y + 313*z));
      const f = bark ? 1 : 0.85 + jitter * 0.32;
      positions.push(x*f, y + (bark ? 0 : jitter * 0.055), z*f);
      const light = 0.24 + Math.max(0,y)*0.77 + jitter*0.16;
      colors.push(...(bark ? [0.48,0.21,0.11] : [light,light,light]));
    }
    g.dispose();
  };
  part(new THREE.CylinderGeometry(.022,.04,.65,5).toNonIndexed().translate(0,.17,0),true);
  if (pine) {
    for (let i=0; i<4; i++) {
      part(new THREE.ConeGeometry(.28-i*.043,.52-i*.042,9,1,true)
        .toNonIndexed().rotateY(i*1.7).translate(0,.42+i*.154,0));
    }
  } else {
    for (let i=0; i<5; i++) {
      const a = i*2.4, radius = i===4 ? 0 : .18;
      part(new THREE.IcosahedronGeometry(.26,0).scale(1,1.22,1)
        .translate(radius*Math.cos(a),.46+i*.065,radius*Math.sin(a)));
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position",new THREE.Float32BufferAttribute(positions,3));
  g.setAttribute("color",new THREE.Float32BufferAttribute(colors,3));
  g.computeVertexNormals();
  return g;
}

function createSoftParticleTexture(
  inner: string,
  outer: string,
): THREE.CanvasTexture {
  const canvas = document.createElement("canvas");
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext("2d")!;
  const grad = ctx.createRadialGradient(32, 32, 2, 32, 32, 30);
  grad.addColorStop(0, inner);
  grad.addColorStop(1, outer);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function getHeight(
  elev: number[][] | null,
  r: number,
  c: number,
  minE: number,
  maxE: number,
  exag: number,
): number {
  if (!elev) return 0;
  const val = elev[r]?.[c] ?? minE;
  const norm = maxE > minE ? (val - minE) / (maxE - minE) : 0;
  return norm * 10 * exag;
}

const CameraRig: React.FC<{
  preset: CameraPreset;
  resetSignal: number;
  fireCenter: [number, number, number];
  selectedCell?: { r: number; c: number } | null;
  selectedGeoUnit?: string | null;
  geoFocusSignal?: number;
  controlsOutRef?: React.MutableRefObject<any>;
}> = ({
  preset,
  resetSignal,
  fireCenter,
  selectedCell,
  selectedGeoUnit,
  geoFocusSignal,
  controlsOutRef,
}) => {
  const { camera, size } = useThree();
  const aspect = size.width / Math.max(1, size.height);
  const controlsRef = useRef<any>(null);

  // 1. Focus once when selectedCell explicitly changes
  useEffect(() => {
    if (!selectedCell) return;
    const tx = selectedCell.c - 31.5;
    const tz = selectedCell.r - 31.5;
    camera.position.set(tx + 10, 12, tz + 10);
    if (controlsRef.current) {
      controlsRef.current.target.set(tx, 1.5, tz);
      controlsRef.current.update();
    }
  }, [selectedCell?.r, selectedCell?.c, camera]);

  // 2. Focus once when selectedGeoUnit explicitly changes
  useEffect(() => {
    if (!selectedGeoUnit || selectedCell) return;
    const idx = parseInt(selectedGeoUnit.replace("U", ""), 10) - 1;
    if (!Number.isNaN(idx) && idx >= 0 && idx < 16) {
      const ur = Math.floor(idx / 4);
      const uc = idx % 4;
      const tx = uc * 16 + 7.5 - 31.5;
      const tz = ur * 16 + 7.5 - 31.5;
      camera.position.set(tx + 18, 22, tz + 18);
      if (controlsRef.current) {
        controlsRef.current.target.set(tx, 1.5, tz);
        controlsRef.current.update();
      }
    }
  }, [selectedGeoUnit, geoFocusSignal, camera]);

  // 3. Apply preset / Fit Terrain only when preset or resetSignal explicitly changes (never on fireCenter updates)
  const fireCenterRef = useRef(fireCenter);
  fireCenterRef.current = fireCenter;

  useEffect(() => {
    const fc = fireCenterRef.current;
    let target: [number, number, number] = [0, 1.5, 0];
    if (preset === "topdown") {
      camera.position.set(0, Math.min(145, Math.max(90, 85 / aspect)), 0.01);
    } else if (preset === "drone") {
      camera.position.set(22, 16, 22);
      target = fc;
    } else if (preset === "ground") {
      camera.position.set(fc[0] + 7, fc[1] + 2.2, fc[2] + 7);
      target = fc;
    } else if (preset === "fire") {
      camera.position.set(fc[0] + 12, fc[1] + 9, fc[2] + 12);
      target = fc;
    } else {
      // Fit the near corners as well as the far row on narrow displays.
      const distance = Math.min(155, Math.max(76, 30 + 84 / aspect));
      camera.position.set(0, 5 + distance * .64, 3 + distance * .768);
      target = [0, 5, 3];
    }
    if (controlsRef.current) {
      controlsRef.current.target.set(target[0], target[1], target[2]);
      controlsRef.current.update();
    }
  }, [preset, resetSignal, camera, aspect]);

  return (
    <OrbitControls
      ref={(inst) => {
        controlsRef.current = inst;
        if (controlsOutRef) controlsOutRef.current = inst;
      }}
      autoRotate={false}
      enableDamping
      dampingFactor={0.08}
      zoomToCursor
      screenSpacePanning={false}
      mouseButtons={{
        LEFT: THREE.MOUSE.ROTATE,
        MIDDLE: THREE.MOUSE.DOLLY,
        RIGHT: THREE.MOUSE.PAN,
      }}
      maxPolarAngle={Math.PI / 2.05}
      minDistance={6}
      maxDistance={160}
    />
  );
};

const InstancedTrees: React.FC<{
  staticGrids: StaticTerrainGrids | null;
  fireGrid: number[][] | null;
  minE: number;
  maxE: number;
  exaggeration: number;
  visualTheme: VisualTheme;
  quality: QualityPreset;
}> = ({
  staticGrids,
  fireGrid,
  minE,
  maxE,
  exaggeration,
  visualTheme,
  quality,
}) => {
  const gl = useThree(state => state.gl);
  const pine = useRef<THREE.InstancedMesh>(null);
  const broad = useRef<THREE.InstancedMesh>(null);
  const geometries = useMemo(() => [crownGeometry(true), crownGeometry(false)], []);
  const samples = quality === "high" ? 6 : quality === "medium" ? 4 : 1;
  const trees = useMemo(() => {
    const result = [];
    const elev = staticGrids?.elevation ?? null;
    const height = (r:number,c:number) => getHeight(elev,r,c,minE,maxE,exaggeration);
    for (let r=0; r<64; r++) for (let c=0; c<64; c++) {
      const v = staticGrids?.vegetation_density?.[r]?.[c] ?? 0;
      const cover = staticGrids?.land_cover?.[r]?.[c] ?? "";
      if (!v || staticGrids?.water_barriers?.[r]?.[c] || staticGrids?.road_barriers?.[r]?.[c]
        || staticGrids?.settlement_locations?.[r]?.[c] || /^(grass|grassland|rock|bare|barren|water)$/.test(cover)) continue;
      for (let j=0; j<samples; j++) {
        const seed = ((r*64+c)*8+j)*16;
        const rand = (i:number) => randomAt(seed+i);
        if (rand(1) >= v) continue;
        const x = THREE.MathUtils.clamp(c+rand(2)-.5,0,63);
        const z = THREE.MathUtils.clamp(r+rand(3)-.5,0,63);
        const a = Math.min(62,Math.floor(x)), b = Math.min(62,Math.floor(z));
        const dx=x-a, dz=z-b;
        // Match the two triangles making up this terrain cell.
        const y = dx+dz <= 1
          ? height(b,a)*(1-dx-dz)+height(b,a+1)*dx+height(b+1,a)*dz
          : height(b+1,a+1)*(dx+dz-1)+height(b,a+1)*(1-dz)+height(b+1,a)*(1-dx);
        const shrub = cover.includes("shrub");
        const conifer = !shrub && rand(4)<.64;
        const size = (.74+rand(5)*.68)*(.72+v*.51)*(shrub?.5:conifer?1.15:.87);
        const tint = new THREE.Color().setHSL((conifer?.235:.192)+rand(6)*.05,.43+rand(7)*.28,
          (conifer?.125:.215)+rand(8)*.115);
        const obj = new THREE.Object3D();
        obj.position.set(x-31.5,y-.035,z-31.5);
        obj.rotation.y=rand(9)*Math.PI*2;
        obj.scale.set(size,size*(.84+rand(10)*.36),size);
        obj.updateMatrix();
        result.push({r,c,conifer,matrix:obj.matrix,tint});
      }
    }
    return result;
  },[staticGrids,minE,maxE,exaggeration,samples]);

  useLayoutEffect(() => {
    const meshes = [pine.current!,broad.current!];
    const burned = new THREE.Color("#38261b"), scientific = new THREE.Color("#8594a3");
    for (const m of meshes) m.count=0;
    for (const tree of trees) {
      const m = meshes[tree.conifer?0:1];
      const i = m.count++;
      m.setMatrixAt(i,tree.matrix);
      m.setColorAt(i,fireGrid?.[tree.r]?.[tree.c] ? burned : visualTheme==="scientific"?scientific:tree.tint);
    }
    for (const m of meshes) {
      m.instanceMatrix.needsUpdate=true;
      if (m.instanceColor) m.instanceColor.needsUpdate=true;
      m.computeBoundingSphere();
    }
  },[trees,fireGrid,visualTheme]);
  useLayoutEffect(() => {
    gl.shadowMap.autoUpdate = false;
    gl.shadowMap.needsUpdate = true;
    return () => { gl.shadowMap.autoUpdate = true; };
  },[gl,trees]);
  return <>{[pine,broad].map((ref,i)=>
    <instancedMesh key={i} ref={ref} castShadow receiveShadow raycast={() => {}}
      args={[geometries[i],undefined,Math.max(1,trees.length)]}>
      <meshStandardMaterial vertexColors roughness={1} side={THREE.DoubleSide} />
    </instancedMesh>)}</>;
};

const SmokeParticles: React.FC<{
  burningCells: { r: number; c: number; h: number }[];
  weather?: Pick<WeatherInput, "wind_speed_mps" | "wind_direction_deg"> | null;
  quality: QualityPreset;
}> = ({ burningCells, weather, quality }) => {
  const pointsRef = useRef<THREE.Points>(null);
  const count = Math.min(burningCells.length * 18, quality === "low" ? 120 : quality === "medium" ? 420 : 1200);
  const rgba = useMemo(() => new Float32Array(count*4).fill(1),[count]);

  const positions = useMemo(() => new Float32Array(count * 3), [count]);
  const seeds = useMemo(
    () =>
      Array.from(
        { length: count },
        (_, i) => randomAt(i+134),
      ),
    [count],
  );

  useFrame(({ clock }) => {
    const pts = pointsRef.current;
    if (!pts || burningCells.length === 0) return;
    const pos = pts.geometry.attributes.position as THREE.BufferAttribute;
    const t = clock.getElapsedTime();
    const windRad =
      ((weather?.wind_direction_deg ?? 180) + 180) * (Math.PI / 180);
    const windSpd = (weather?.wind_speed_mps ?? 0) * 0.25;

    for (let i = 0; i < count; i++) {
      const cell = burningCells[i % burningCells.length];
      const phase = (t * (0.12 + .055*seeds[(i+3)%count]) + seeds[i]) % 1.0;
      rgba[4*i+3] = (1-phase)**1.6;
      const spread = .7 + phase*3;
      const x =
        cell.c -
        31.5 +
        Math.sin(windRad) * windSpd * phase * 4.0 +
        (seeds[(i+1)%count] - 0.5) * spread;
      const y = cell.h + 0.8 + phase * 8.5;
      const z =
        cell.r -
        31.5 -
        Math.cos(windRad) * windSpd * phase * 4.0 +
        (seeds[(i + 7) % count] - 0.5) * spread;
      pos.setXYZ(i, x, y, z);
    }
    pos.needsUpdate = true;
    pts.geometry.attributes.color.needsUpdate = true;
  });

  const smokeTex = useMemo(
    () =>
      createSoftParticleTexture("rgba(196,190,175,0.58)", "rgba(30,41,59,0)"),
    [],
  );
  if (burningCells.length === 0) return null;
  return (
    <points ref={pointsRef} frustumCulled={false}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-color" args={[rgba,4]} />
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
      </bufferGeometry>
      <pointsMaterial
        map={smokeTex} vertexColors
        size={5.2}
        transparent
        opacity={0.6}
        depthWrite={false}
      />
    </points>
  );
};

const TerrainMesh: React.FC<Terrain3DProps> = ({
  staticGrids,
  fireGrid,
  riskGrid,
  units,
  weather,
  activeLayer,
  riskOpacity,
  exaggeration,
  visualTheme,
  quality,
  selectedGeoUnit,
  secondaryGeoUnit,
  selectedLink,
  connections,
  onSelectCell,
}) => {
  const elev = staticGrids?.elevation ?? null;
  const veg = staticGrids?.vegetation_density ?? null;
  const water = staticGrids?.water_barriers ?? null;
  const roads = staticGrids?.road_barriers ?? null;
  const settlements = staticGrids?.settlement_locations ?? null;

  const { minE, maxE } = useMemo(() => {
    if (!elev) return { minE: 0, maxE: 1 };
    let mn = Infinity;
    let mx = -Infinity;
    for (let r = 0; r < 64; r++) {
      for (let c = 0; c < 64; c++) {
        const v = elev[r][c];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
    }
    return { minE: mn, maxE: mx };
  }, [elev]);

  const maxRisk = useMemo(() => {
    if (!riskGrid) return 1;
    let mx = 0;
    for (let r = 0; r < 64; r++) {
      for (let c = 0; c < 64; c++) {
        if (riskGrid[r][c] > mx) mx = riskGrid[r][c];
      }
    }
    return mx > 0 ? mx : 1;
  }, [riskGrid]);

  const geometry = useMemo(() => {
    const geo = new THREE.PlaneGeometry(63, 63, 63, 63);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      pos.setY(
        i,
        getHeight(elev, Math.floor(i / 64), i % 64, minE, maxE, exaggeration),
      );
    }
    geo.computeVertexNormals();
    geo.setAttribute(
      "color",
      new THREE.BufferAttribute(new Float32Array(pos.count * 3), 3),
    );
    return geo;
  }, [elev, minE, maxE, exaggeration]);

  useLayoutEffect(() => {
    const pos = geometry.attributes.position;
    const colors = geometry.attributes.color.array;
    const color = new THREE.Color();

    for (let i = 0; i < pos.count; i++) {
      const r = Math.floor(i / 64);
      const c = i % 64;

      const fState = fireGrid?.[r]?.[c] ?? 0;
      if (fState === 1) {
        color.set("#ef4444");
      } else if (fState === 2) {
        color.set("#291509");
      } else if (fState === 3) {
        color.set("#64748b");
      } else if (water?.[r]?.[c] === 1) {
        color.set("#0284c7");
      } else if (roads?.[r]?.[c] === 1) {
        color.set("#475569");
      } else if (settlements?.[r]?.[c] === 1) {
        color.set("#f59e0b");
      } else if (visualTheme === "scientific") {
        const shade =
          0.12 +
          (((elev?.[r]?.[c] ?? minE) - minE) / Math.max(1, maxE - minE)) * 0.16;
        color.setRGB(shade, shade + 0.02, shade + 0.05);
      } else {
        const v = veg?.[r]?.[c] ?? 0;
        const moisture = staticGrids?.moisture?.[r]?.[c];
        const wet =
          moisture == null
            ? 0
            : Math.min(1, moisture > 1 ? moisture / 100 : moisture);
        const cover = staticGrids?.land_cover?.[r]?.[c];
        if (cover === "rock" || cover === "bare") color.set("#88817a");
        else if (cover === "grass" || cover === "grassland")
          color.setRGB(0.35, 0.32 + v * 0.36, 0.08 + wet * 0.17);
        else if (cover === "shrub")
          color.setRGB(0.22, 0.25 + v * 0.37, 0.08 + wet * 0.17);
        else color.setRGB(0.16 - v * 0.1, 0.18 + v * 0.45, 0.09 + wet * 0.17);
      }

      if (
        riskGrid &&
        riskOpacity > 0 &&
        (activeLayer === "ignition" ||
          activeLayer === "propagation" ||
          activeLayer === "vulnerability")
      ) {
        const rv = riskGrid[r]?.[c] ?? 0;
        if (rv > 0) {
          const normR = Math.min(1, rv / (activeLayer === "propagation" && maxRisk > 1 ? 3 : maxRisk));
          const riskColor = new THREE.Color().setRGB(
            1.0,
            0.78 - normR * 0.58,
            0.05,
          );
          color.lerp(riskColor, riskOpacity * (0.35 + 0.65 * normR));
        }
      }

      if (visualTheme === "realistic" && !fState && !water?.[r]?.[c] && !roads?.[r]?.[c] && !settlements?.[r]?.[c] && !riskGrid) {
        const steep = 1 - geometry.attributes.normal.getY(i);
        const density = veg?.[r]?.[c] ?? 0;
        color.set("#9da344").lerp(new THREE.Color("#203d1a"), Math.sqrt(density));
        const wet = staticGrids?.moisture?.[r]?.[c] ?? 0;
        color.offsetHSL(wet*.035,0,-wet*.04);
        const cover = staticGrids?.land_cover?.[r]?.[c] ?? "";
        if (cover.includes("grass")) color.set("#9baf49");
        color.lerp(new THREE.Color("#aca28e"), /rock|bare|barren/.test(cover) ? 1 : THREE.MathUtils.smoothstep(steep,.08,.36));
        color.multiplyScalar(.74 + randomAt(i)*.48);
      }
      // Use the same row-major 16 x 16 bounds as backend get_unit_id.
      const region = "U" + (1 + Math.floor(r / 16) * 4 + Math.floor(c / 16));
      if (region === selectedGeoUnit || region === secondaryGeoUnit) {
        const border = r%16 === 0 || c%16 === 0 || r%16 === 15 || c%16 === 15;
        const tint = region === secondaryGeoUnit ? "#ffae32" : "#29d8ff";
        color.lerp(new THREE.Color(tint), border ? .88 : fState ? .08 : .34);
      }
      colors[i * 3] = color.r;
      colors[i * 3 + 1] = color.g;
      colors[i * 3 + 2] = color.b;
    }

    geometry.attributes.color.needsUpdate = true;
  }, [
    geometry,
    selectedGeoUnit,
    secondaryGeoUnit,
    staticGrids,
    elev,
    veg,
    water,
    roads,
    settlements,
    fireGrid,
    riskGrid,
    activeLayer,
    riskOpacity,
    exaggeration,
    visualTheme,
    minE,
    maxE,
    maxRisk,
  ]);

  const burningCells = useMemo(() => {
    const list: { r: number; c: number; h: number }[] = [];
    if (!fireGrid) return list;
    for (let r = 0; r < 64; r++) {
      for (let c = 0; c < 64; c++) {
        if (fireGrid[r][c] === 1) {
          list.push({
            r,
            c,
            h: getHeight(elev, r, c, minE, maxE, exaggeration),
          });
        }
      }
    }
    return list;
  }, [fireGrid, elev, minE, maxE, exaggeration]);

  const flamesRef = useRef<THREE.InstancedMesh>(null);
  const flameMatrix = useMemo(() => new THREE.Matrix4(),[]);
  useFrame(({clock}) => {
    const flames = flamesRef.current;
    if (!flames || !burningCells.length) return;
    const t = clock.elapsedTime;
    burningCells.forEach((cell,i) => {
      const flicker = .85+.23*Math.sin(t*9+i*31)+.14*Math.sin(t*17+i*7);
      flameMatrix.makeScale(.86,flicker,.86);
      flameMatrix.elements[4] = .17*Math.sin(t*6+i);
      flameMatrix.setPosition(cell.c-31.5,cell.h+flicker*.65,cell.r-31.5);
      flames.setMatrixAt(i,flameMatrix);
    });
    flames.instanceMatrix.needsUpdate=true;
  });
  useLayoutEffect(() => {
    const flames = flamesRef.current;
    if (!flames) return;
    const matrix = new THREE.Matrix4();
    flames.count = burningCells.length;
    burningCells.forEach((cell, i) => {
      flames.setMatrixAt(
        i,
        matrix.makeTranslation(cell.c - 31.5, cell.h + 0.65, cell.r - 31.5),
      );
    });
    flames.instanceMatrix.needsUpdate = true;
    flames.computeBoundingSphere();
  }, [burningCells]);

  const [hoveredCell, setHoveredCell] = React.useState<{
    r: number;
    c: number;
  } | null>(null);

  const groundTex = useMemo(() => createForestFloorTexture(), []);

  return (
    <group>
      <mesh
        geometry={geometry}
        castShadow receiveShadow
        onPointerMove={(e) => {
          e.stopPropagation();
          const pt = e.point;
          const c = Math.max(0, Math.min(63, Math.round(pt.x + 31.5)));
          const r = Math.max(0, Math.min(63, Math.round(pt.z + 31.5)));
          setHoveredCell((prev) =>
            prev && prev.r === r && prev.c === c ? prev : { r, c },
          );
        }}
        onPointerOut={() => setHoveredCell(null)}
        onClick={(e) => {
          if (!onSelectCell) return;
          e.stopPropagation();
          const pt = e.point;
          const c = Math.max(0, Math.min(63, Math.round(pt.x + 31.5)));
          const r = Math.max(0, Math.min(63, Math.round(pt.z + 31.5)));
          onSelectCell(r, c);
        }}
      >
        <meshStandardMaterial
          map={groundTex}
          bumpMap={groundTex} bumpScale={.16}
          vertexColors
          roughness={0.88}
          metalness={0.04}
        />
      </mesh>
      {hoveredCell && (
        <Html
          position={[
            hoveredCell.c - 31.5,
            getHeight(
              elev,
              hoveredCell.r,
              hoveredCell.c,
              minE,
              maxE,
              exaggeration,
            ) + 2.2,
            hoveredCell.r - 31.5,
          ]}
          style={{ pointerEvents: "none" }}
        >
          <div className="unit-tag" style={{ whiteSpace: "nowrap" }}>
            ({hoveredCell.r}, {hoveredCell.c}) •{" "}
            {elev?.[hoveredCell.r]?.[hoveredCell.c]?.toFixed(0)}m • Fire:
            {fireGrid?.[hoveredCell.r]?.[hoveredCell.c] ?? "—"}
            <br />
            {
              staticGrids?.land_cover?.[hoveredCell.r]?.[hoveredCell.c]
            } Fuel{" "}
            {staticGrids?.fuel_density?.[hoveredCell.r]?.[
              hoveredCell.c
            ]?.toFixed(2) ?? "n/a"}{" "}
            Moisture{" "}
            {staticGrids?.moisture?.[hoveredCell.r]?.[hoveredCell.c]?.toFixed(
              2,
            ) ?? "n/a"}{" "}
            Slope{" "}
            {staticGrids?.slope_deg?.[hoveredCell.r]?.[hoveredCell.c]?.toFixed(
              1,
            ) ?? "n/a"}
          </div>
        </Html>
      )}

      <InstancedTrees
        staticGrids={staticGrids}
        fireGrid={fireGrid}
        minE={minE}
        maxE={maxE}
        exaggeration={exaggeration}
        visualTheme={visualTheme}
        quality={quality}
      />

      <instancedMesh ref={flamesRef} args={[undefined, undefined, 4096]}>
        <coneGeometry args={[0.42, 1.55, 8]} />
        <meshBasicMaterial color="#ff951b" />
      </instancedMesh>

      <SmokeParticles
        burningCells={burningCells}
        weather={weather}
        quality={quality}
      />

      {units.map((u) => {
        const h = getHeight(elev, u.row, u.col, minE, maxE, exaggeration);
        const isHeli = u.unit_type.toLowerCase().includes("helicopter");
        const label = "R " + u.unit_id;
        return (
          <group
            key={u.unit_id}
            position={[u.col - 31.5, h + (isHeli ? 2.6 : 0.75), u.row - 31.5]}
          >
            <mesh>
              {isHeli ? (
                <octahedronGeometry args={[0.65]} />
              ) : (
                <cylinderGeometry args={[0.45, 0.45, 1.1, 8]} />
              )}
              <meshStandardMaterial
                color="#38bdf8"
                emissive="#0284c7"
                emissiveIntensity={0.5}
              />
            </mesh>
            <GeoUnitLabelSprite
              uid={label}
              position={[0, 1.3, 0]}
              selected={false}
            />
          </group>
        );
      })}

      {connections?.map(({ source, target }) => {
        const key = source + "-" + target;
        const selected = selectedLink === key;
        return (
          <SpreadArrow
            key={key}
            source={source}
            target={target}
            selected={selected}
            height={10 * exaggeration + 1.8}
            muted={!!selectedLink && !selected}
          />
        );
      })}
    </group>
  );
};

const GeoUnitLabelSprite: React.FC<{
  uid: string;
  position: [number, number, number];
  selected: boolean;
  onSelect?: (uid: string) => void;
}> = ({ uid, position, selected, onSelect }) => {
  const texture = useMemo(() => {
    const canvas = document.createElement("canvas");
    canvas.width = 128;
    canvas.height = 64;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
      ctx.strokeStyle = selected ? "#f59e0b" : "#475569";
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.roundRect(6, 6, 116, 52, 10);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = selected ? "#f59e0b" : "#e2e8f0";
      ctx.font = "bold 28px monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(uid, 64, 33);
    }
    const tex = new THREE.CanvasTexture(canvas);
    tex.needsUpdate = true;
    return tex;
  }, [uid, selected]);

  useEffect(() => () => texture.dispose(), [texture]);

  return (
    <sprite
      position={position}
      scale={[3.6, 1.8, 1]}
      onClick={(e) => {
        e.stopPropagation();
        onSelect?.(uid);
      }}
      onPointerOver={() => {
        document.body.style.cursor = "pointer";
      }}
      onPointerOut={() => {
        document.body.style.cursor = "auto";
      }}
    >
      <spriteMaterial map={texture} transparent depthTest={false} />
    </sprite>
  );
};

// Project a single persistent label layer rather than mounting 16 independent React roots.
function UnitPositions({ layer, grids, height }: {
  layer: React.RefObject<HTMLDivElement | null>;
  grids: StaticTerrainGrids | null;
  height: number;
}) {
  const centers = useMemo(() => {
    const elev = grids?.elevation ?? null;
    const values = elev?.flat() ?? [0];
    const min = Math.min(...values), max = Math.max(...values);
    return Array.from({length:16}, (_,i) => {
      const r = Math.floor(i / 4) * 16 + 8, c = (i % 4) * 16 + 8;
      return new THREE.Vector3(c - 32, getHeight(elev, r, c, min, max, height) + 2.5, r - 32);
    });
  }, [grids, height]);
  const point = useMemo(() => new THREE.Vector3(), []);
  useFrame(({camera,size}) => {
    const buttons = layer.current?.children;
    if (!buttons) return;
    centers.forEach((center,i) => {
      const label = buttons[i] as HTMLElement;
      if (!label) return;
      point.copy(center).project(camera);
      label.style.visibility = Math.abs(point.z) <= 1 ? "visible" : "hidden";
      label.style.transform = "translate(" + Math.round((point.x+1)*size.width/2) +
        "px," + Math.round((1-point.y)*size.height/2) + "px) translate(-50%,-50%)";
    });
  });
  return null;
}

export const Terrain3D: React.FC<Terrain3DProps> = (props) => {
  const surface = useRef<HTMLDivElement>(null);
  const labelLayer = useRef<HTMLDivElement>(null);
  const controlsRefOut = useRef<any>(null);
  useEffect(() => {
    const node = surface.current;
    if (!node) return;
    const tilt = (e: WheelEvent) => {
      if (!e.shiftKey) return;
      e.preventDefault();
      e.stopPropagation();
      const ctrl = controlsRefOut.current;
      if (!ctrl || !ctrl.object) return;
      const cam = ctrl.object as THREE.PerspectiveCamera;
      const offset = cam.position.clone().sub(ctrl.target);
      const sph = new THREE.Spherical().setFromVector3(offset);
      const delta = e.deltaY < 0 ? 0.08 : -0.08;
      sph.phi = Math.max(0.08, Math.min(Math.PI / 2.05, sph.phi + delta));
      offset.setFromSpherical(sph);
      cam.position.copy(ctrl.target).add(offset);
      ctrl.update();
    };
    node.addEventListener("wheel", tilt, { capture: true, passive: false });
    return () => node.removeEventListener("wheel", tilt, true);
  }, []);
  const fireCenter: [number, number, number] = useMemo(() => {
    if (!props.fireGrid) return [0, 1.5, 0];
    let sr = 0,
      sc = 0,
      cnt = 0;
    for (let r = 0; r < 64; r++) {
      for (let c = 0; c < 64; c++) {
        if (props.fireGrid[r][c] === 1) {
          sr += r;
          sc += c;
          cnt++;
        }
      }
    }
    if (cnt === 0) return [0, 1.5, 0];
    const elev = props.staticGrids?.elevation ?? null;
    const values = elev?.flat() ?? [0];
    const h = getHeight(elev,Math.round(sr/cnt),Math.round(sc/cnt),Math.min(...values),Math.max(...values),props.exaggeration);
    return [sc / cnt - 31.5, h + 1, sr / cnt - 31.5];
  }, [props.fireGrid,props.staticGrids,props.exaggeration]);

  return (
    <div
      ref={surface}
      className="terrain-3d-container"
      data-highlight={props.selectedGeoUnit ?? undefined}
      data-target={props.secondaryGeoUnit ?? undefined}
      data-connection={props.selectedLink}
      style={{ cursor: "grab" }}
      onContextMenu={(e) => e.preventDefault()}
    >
      <Canvas
        shadows="percentage"
        frameloop={props.onDemand ? "demand" : "always"}
        dpr={[1, 1.5]}
        camera={{ position: [44, 36, 44], fov: 45 }}
      >
        <color
          attach="background"
          args={[props.visualTheme === "realistic" ? "#0c1016" : "#0b0c0e"]}
        />
        {props.visualTheme === "realistic" && (
          <fogExp2 attach="fog" args={["#0c1016", 0.0035]} />
        )}
        <ambientLight intensity={0.32} />
        <hemisphereLight args={["#c7dfff", "#635342", 1.05]} />
        <directionalLight castShadow position={[-38, 47, 18]} intensity={3.15} color="#fff0cb"
          shadow-mapSize={[2048,2048]} shadow-camera-left={-46} shadow-camera-right={46}
          shadow-camera-top={46} shadow-camera-bottom={-46} shadow-camera-far={145}
          shadow-normalBias={.034} shadow-bias={-.00012} />
        <TerrainMesh {...props} />
        {props.showBoundaries !== false && <UnitPositions layer={labelLayer} grids={props.staticGrids} height={props.exaggeration} />}
        <CameraRig
          preset={props.cameraPreset}
          resetSignal={props.resetSignal}
          fireCenter={fireCenter}
          selectedCell={props.selectedCell}
          selectedGeoUnit={props.selectedLink ? null : props.selectedGeoUnit}
          geoFocusSignal={props.geoFocusSignal}
          controlsOutRef={controlsRefOut}
        />
      </Canvas>
      {props.showBoundaries !== false && <div ref={labelLayer} className="forest-labels">
        {Array.from({length:16}, (_,i) => {
          const uid = "U" + (i + 1);
          return <button key={uid} type="button" className="forest-unit" aria-label={"Forest unit " + uid}
            data-role={props.secondaryGeoUnit === uid ? "target" : props.selectedGeoUnit === uid ? "source" : undefined}
            onClick={() => props.onSelectGeoUnit?.(uid)}>{uid}</button>;
        })}
      </div>}
    </div>
  );
};

const SpreadArrow = React.memo(function SpreadArrow({
  source,
  target,
  height,
  selected,
  muted,
}: {
  source: string;
  target: string;
  height: number;
  selected: boolean;
  muted: boolean;
}) {
  const arrow = useMemo(() => {
    function center(id: string) {
      const i = Number(id.slice(1)) - 1;
      return new THREE.Vector3(
        (i % 4) * 16 - 24,
        height,
        Math.floor(i / 4) * 16 - 24,
      );
    }
    const from = center(source),
      dir = center(target).sub(from);
    const length = dir.length();
    dir.normalize();
    from
      .addScaledVector(dir, 2)
      .add(new THREE.Vector3(-dir.z, 0, dir.x).multiplyScalar(0.55));
    return new THREE.ArrowHelper(
      dir,
      from,
      length - 4,
      selected ? 0xffdf66 : muted ? 0x727880 : 0xff8945,
      selected ? 2.7 : 1.8,
      selected ? 1.7 : 1.1,
    );
  }, [source, target, height, selected, muted]);
  useEffect(() => () => arrow.dispose(), [arrow]);
  return <primitive object={arrow} />;
});
