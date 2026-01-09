import React, { useEffect, useRef, useState, useCallback, useMemo } from 'react';
import { HandLandmarker } from "@mediapipe/tasks-vision";
import { Canvas, useFrame } from '@react-three/fiber';
import { RoundedBox, Grid, Text, Float, OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { createHandLandmarker } from '../services/visionService';
import { AppState, Landmark } from '../types';

// --- MATH & PROJECTION CONSTANTS ---

// Coordinate mapping configuration
const WORLD_SCALE_X = 30; 
const WORLD_SCALE_Y = 20; 
const DEPTH_SCALE = 40; 

/**
 * Projects a normalized 2D landmark (0..1) into 3D World Space.
 * TRANSFORMATION:
 * Inverted Mirror Mode.
 * X: Flipped ((l.x - 0.5) instead of (0.5 - l.x))
 * Y: Standard
 * Z: Standard
 */
const projectToWorld = (landmark: Landmark, handLandmarks: Landmark[]): THREE.Vector3 => {
  const wrist = handLandmarks[0];
  const middleMcp = handLandmarks[9];
  const handSize = Math.sqrt(
    Math.pow(wrist.x - middleMcp.x, 2) + 
    Math.pow(wrist.y - middleMcp.y, 2)
  );
  
  // Calibrate depth based on hand size
  const zBase = (handSize * DEPTH_SCALE) - 5; 

  const x = (landmark.x - 0.5) * WORLD_SCALE_X;
  const y = (0.5 - landmark.y) * WORLD_SCALE_Y;
  // Adjusted Z mapping to feel closer to camera (-25 position)
  const z = zBase + ((landmark.z || 0) * -15) - 5; 

  return new THREE.Vector3(x, y, z);
};

// --- 3D Components ---

interface LineSegmentProps {
  start: THREE.Vector3;
  end: THREE.Vector3;
  thickness: number;
  opacity?: number;
}

// Renders a bone segment
const LineSegment: React.FC<LineSegmentProps> = ({ start, end, thickness, opacity = 1 }) => {
    const ref = useRef<THREE.Mesh>(null);
    useFrame(() => {
        if (ref.current) {
            ref.current.position.copy(start.clone().add(end).multiplyScalar(0.5));
            ref.current.lookAt(end);
            ref.current.scale.z = start.distanceTo(end);
        }
    });
    return (
        <mesh ref={ref}>
            <boxGeometry args={[thickness, thickness, 1]} />
            <meshStandardMaterial color="#ffffff" transparent opacity={opacity} emissive="#ffffff" emissiveIntensity={0.5} />
        </mesh>
    );
};

const HandConnections: React.FC<{ points: THREE.Vector3[] }> = React.memo(({ points }) => {
  const connections = [
    [0, 1], [1, 2], [2, 3], [3, 4], // Thumb
    [0, 5], [5, 6], [6, 7], [7, 8], // Index
    [0, 9], [9, 10], [10, 11], [11, 12], // Middle
    [0, 13], [13, 14], [14, 15], [15, 16], // Ring
    [0, 17], [17, 18], [18, 19], [19, 20], // Pinky
    [5, 9], [9, 13], [13, 17], [0, 5], [0, 17] // Palm
  ];
  
  return (
    <>
      {connections.map(([startIdx, endIdx], i) => (
         <LineSegment key={i} start={points[startIdx]} end={points[endIdx]} thickness={0.15} />
      ))}
    </>
  );
});

// --- INTERACTIVE OBJECTS WITH PHYSICS ---

type ObjectShape = 'box' | 'sphere' | 'pyramid';

interface InteractiveObjectProps {
  handLandmarksRef: React.MutableRefObject<Landmark[][]>;
  position: [number, number, number];
  color: string;
  shape: ObjectShape;
}

const InteractiveObject = ({ handLandmarksRef, position: initialPosition, color, shape }: InteractiveObjectProps) => {
  const meshRef = useRef<THREE.Mesh>(null);
  const [isGrabbed, setIsGrabbed] = useState(false);
  
  // Physics State
  const velocity = useRef(new THREE.Vector3(0, 0, 0));
  const lastPosition = useRef(new THREE.Vector3(...initialPosition));
  
  // Constants
  const GRAVITY = -25; // Gravity strength
  const DRAG = 0.98;   // Air resistance
  const BOUNCE = 0.6;  // Bounciness
  const THROW_MULTIPLIER = 1.5; // Make throws feel stronger

  // Room Boundaries
  const BOUNDS = {
    x: 18,
    y: 9,      // Ceiling height
    floor: -9, // Floor height
    zMin: -15, // Near camera
    zMax: 25   // Far wall
  };

  useFrame((state, delta) => {
    if (!meshRef.current) return;

    const hands = handLandmarksRef.current;
    let grabbedThisFrame = false;
    let grabberPos: THREE.Vector3 | null = null;

    // 1. Detect Grabbing
    hands.forEach((landmarks) => {
      if (landmarks.length < 21) return;

      const indexTip = projectToWorld(landmarks[8], landmarks);
      const thumbTip = projectToWorld(landmarks[4], landmarks);
      
      const pinchCenter = indexTip.clone().add(thumbTip).multiplyScalar(0.5);
      const pinchDist = indexTip.distanceTo(thumbTip);
      const distToObject = pinchCenter.distanceTo(meshRef.current!.position);

      // Grab Logic: Fingers close together + Hand close to object
      // Increased grab radius slightly for easier catching
      if (pinchDist < 2.0 && distToObject < 4.0) {
        grabbedThisFrame = true;
        grabberPos = pinchCenter;
      }
    });

    // 2. Physics Logic
    if (grabbedThisFrame && grabberPos) {
      if (!isGrabbed) setIsGrabbed(true);

      // -- HOLDING STATE --
      // Calculate velocity based on hand movement for the "throw"
      const newPos = grabberPos.clone();
      
      // Calculate instantaneous velocity: (Current - Last) / delta
      // We clamp delta to avoid huge jumps on frame drops
      const safeDelta = Math.min(delta, 0.1); 
      if (safeDelta > 0) {
        const moveVec = newPos.clone().sub(lastPosition.current);
        velocity.current.copy(moveVec.multiplyScalar(1 / safeDelta).multiplyScalar(THROW_MULTIPLIER));
      }

      // Snap object to hand
      meshRef.current.position.lerp(newPos, 20 * delta);
      
      // Reset rotation while holding to align somewhat with hand (optional, keeping it simple)
      meshRef.current.rotation.x = THREE.MathUtils.lerp(meshRef.current.rotation.x, 0, delta * 5);
      meshRef.current.rotation.z = THREE.MathUtils.lerp(meshRef.current.rotation.z, 0, delta * 5);
      
      lastPosition.current.copy(meshRef.current.position);

    } else {
      if (isGrabbed) setIsGrabbed(false);

      // -- FREE FALL STATE --
      
      // Apply Gravity
      velocity.current.y += GRAVITY * delta;
      
      // Apply Drag (Friction)
      velocity.current.multiplyScalar(DRAG);

      // Update Position
      const pos = meshRef.current.position;
      pos.add(velocity.current.clone().multiplyScalar(delta));

      // -- COLLISION DETECTION (Simple AABB) --
      
      // Floor Bounce
      if (pos.y < BOUNDS.floor + 1.5) {
        pos.y = BOUNDS.floor + 1.5;
        velocity.current.y *= -BOUNCE;
        // Add some ground friction
        velocity.current.x *= 0.9;
        velocity.current.z *= 0.9;
      }
      // Ceiling Bounce
      if (pos.y > BOUNDS.y) {
        pos.y = BOUNDS.y;
        velocity.current.y *= -BOUNCE;
      }
      
      // Walls X
      if (pos.x > BOUNDS.x) {
        pos.x = BOUNDS.x;
        velocity.current.x *= -BOUNCE;
      } else if (pos.x < -BOUNDS.x) {
        pos.x = -BOUNDS.x;
        velocity.current.x *= -BOUNCE;
      }

      // Walls Z
      if (pos.z > BOUNDS.zMax) {
        pos.z = BOUNDS.zMax;
        velocity.current.z *= -BOUNCE;
      } else if (pos.z < BOUNDS.zMin) {
        pos.z = BOUNDS.zMin;
        velocity.current.z *= -BOUNCE;
      }

      // Idle Rotation logic based on velocity
      const speed = velocity.current.length();
      meshRef.current.rotation.x += speed * delta * 0.1;
      meshRef.current.rotation.y += speed * delta * 0.1;
      
      lastPosition.current.copy(pos);
    }
  });

  const material = (
    <meshStandardMaterial 
      color={isGrabbed ? "#ffffff" : color} 
      emissive={isGrabbed ? "#ffffff" : color}
      emissiveIntensity={isGrabbed ? 0.8 : 0.2}
      roughness={0.2}
      metalness={0.8}
    />
  );

  return (
    <>
      {shape === 'box' ? (
        <RoundedBox ref={meshRef} position={initialPosition} args={[3, 3, 3]} radius={0.2} smoothness={4}>
          {material}
        </RoundedBox>
      ) : (
        <mesh ref={meshRef} position={initialPosition}>
          {shape === 'sphere' && <sphereGeometry args={[2, 32, 32]} />}
          {shape === 'pyramid' && <coneGeometry args={[2, 3.5, 4]} />}
          {material}
        </mesh>
      )}
    </>
  );
};

const RoomEnvironment = () => {
  return (
    <group>
      {/* Floor */}
      <Grid position={[0, -10, 10]} args={[40, 40]} cellSize={2} cellThickness={1} cellColor="#222" sectionSize={10} sectionThickness={1.5} sectionColor="#00ff9f" fadeDistance={50} />
      
      {/* Ceiling */}
      <Grid position={[0, 10, 10]} args={[40, 40]} cellSize={2} cellThickness={1} cellColor="#222" sectionSize={10} sectionThickness={1.5} sectionColor="#00f3ff" fadeDistance={50} />

      {/* Back Wall (Far positive Z) */}
      <Grid position={[0, 0, 30]} rotation={[Math.PI / 2, 0, 0]} args={[40, 20]} cellSize={2} cellThickness={1} cellColor="#222" sectionSize={10} sectionThickness={1.5} sectionColor="#ff00ff" fadeDistance={40} />

      {/* Left Wall */}
      <Grid position={[-20, 0, 10]} rotation={[0, 0, Math.PI / 2]} args={[20, 40]} cellSize={2} cellThickness={1} cellColor="#111" sectionSize={10} sectionThickness={1} sectionColor="#333" fadeDistance={40} />

      {/* Right Wall */}
      <Grid position={[20, 0, 10]} rotation={[0, 0, Math.PI / 2]} args={[20, 40]} cellSize={2} cellThickness={1} cellColor="#111" sectionSize={10} sectionThickness={1} sectionColor="#333" fadeDistance={40} />
    </group>
  );
};

const VirtualHand: React.FC<{ landmarks: Landmark[] }> = ({ landmarks }) => {
  const points = landmarks.map(l => projectToWorld(l, landmarks));

  return (
    <group>
      {/* Joints */}
      {points.map((pos, i) => {
        const isTip = [4, 8, 12, 16, 20].includes(i);
        return (
          <mesh key={i} position={pos}>
            <sphereGeometry args={[isTip ? 0.3 : 0.2, 12, 12]} />
            <meshBasicMaterial color={isTip ? "#00ff00" : "#aaaaaa"} />
          </mesh>
        );
      })}
      {/* Bones */}
      <HandConnections points={points} />
    </group>
  );
};

const Scene = ({ handLandmarksRef }: { handLandmarksRef: React.MutableRefObject<Landmark[][]> }) => {
  const [hands, setHands] = useState<Landmark[][]>([]);

  useFrame(() => {
    setHands([...handLandmarksRef.current]);
  });

  return (
    <>
      <OrbitControls makeDefault minDistance={10} maxDistance={60} />
      
      {/* Lighting */}
      <ambientLight intensity={0.4} />
      <pointLight position={[0, 0, -10]} intensity={20} color="#ffffff" distance={50} />
      <pointLight position={[0, 9, 10]} intensity={10} color="#00f3ff" distance={30} />
      <pointLight position={[0, -9, 20]} intensity={5} color="#ff00ff" distance={30} />

      <RoomEnvironment />
      
      {/* 
        Interactive Objects scattered closer to camera.
        Camera is at Z = -25.
        Objects are placed between Z = -10 and Z = 5 for easy reach.
      */}
      <InteractiveObject handLandmarksRef={handLandmarksRef} position={[-6, 0, -8]} color="#ff0055" shape="box" />
      <InteractiveObject handLandmarksRef={handLandmarksRef} position={[6, 0, -8]} color="#0055ff" shape="sphere" />
      <InteractiveObject handLandmarksRef={handLandmarksRef} position={[0, -2, -5]} color="#ffff00" shape="pyramid" />

      {hands.map((landmarks, index) => (
        <VirtualHand key={index} landmarks={landmarks} />
      ))}
      
      <Text 
        position={[0, 8, 28]} 
        rotation={[0, Math.PI, 0]} 
        fontSize={2} 
        color="#00ff00" 
        anchorX="center" 
        anchorY="middle"
        font="https://fonts.gstatic.com/s/inter/v12/UcCO3FwrK3iLTeHuS_fvQtMwCp50KnMw2boKoduKmMEVuLyfAZ9hjp-Ek-_EeA.woff"
      >
        GRAVITY ROOM
      </Text>
    </>
  );
};

// --- Main Tracker Component ---

const HandTracker: React.FC = () => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [appState, setAppState] = useState<AppState>(AppState.LOADING_MODEL);
  const [landmarker, setLandmarker] = useState<HandLandmarker | null>(null);
  const requestRef = useRef<number>();
  const handLandmarksRef = useRef<Landmark[][]>([]);

  useEffect(() => {
    const initModel = async () => {
      try {
        const result = await createHandLandmarker();
        setLandmarker(result);
        setAppState(AppState.AWAITING_CAMERA);
      } catch (error) {
        console.error("Failed to load model:", error);
        setAppState(AppState.ERROR);
      }
    };
    initModel();
  }, []);

  const enableCam = useCallback(async () => {
    if (!landmarker) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720, facingMode: "user" }
      });

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.addEventListener('loadeddata', predictWebcam);
        setAppState(AppState.TRACKING);
      }
    } catch (err) {
      setAppState(AppState.ERROR);
    }
  }, [landmarker]);

  const predictWebcam = useCallback(() => {
    if (!landmarker || !videoRef.current) return;
    const video = videoRef.current;
    let startTimeMs = performance.now();

    if (video.currentTime > 0) {
      const results = landmarker.detectForVideo(video, startTimeMs);
      if (results.landmarks) {
        handLandmarksRef.current = results.landmarks;
      } else {
        handLandmarksRef.current = [];
      }
    }
    requestRef.current = requestAnimationFrame(predictWebcam);
  }, [landmarker]);

  useEffect(() => {
    if (appState === AppState.TRACKING) {
      const timeout = setTimeout(() => predictWebcam(), 100);
      return () => {
        clearTimeout(timeout);
        if (requestRef.current) cancelAnimationFrame(requestRef.current);
      };
    }
  }, [appState, predictWebcam]);

  return (
    <div className="relative w-full h-screen bg-black text-white overflow-hidden font-mono">
      <video 
        ref={videoRef} 
        className="absolute opacity-0 pointer-events-none" 
        autoPlay 
        playsInline 
        muted 
        style={{ width: 1, height: 1 }}
      />

      <div className="absolute top-4 left-4 z-50 pointer-events-none select-none">
        <h1 className="text-3xl font-bold tracking-tighter text-green-500 drop-shadow-[0_0_10px_rgba(0,255,0,0.5)]">
          KINECT // PHYSICS
        </h1>
        <p className="text-gray-400 text-sm mt-1">
          {appState === AppState.TRACKING 
            ? "GRAB AND THROW" 
            : "SYSTEM STANDBY"}
        </p>
      </div>

      {appState === AppState.TRACKING && (
        <div className="w-full h-full cursor-auto">
          <Canvas 
            shadows 
            camera={{ position: [0, 0, -25], fov: 60 }} // Camera at back
            dpr={[1, 2]} 
          >
            <Scene handLandmarksRef={handLandmarksRef} />
          </Canvas>
        </div>
      )}

      {appState !== AppState.TRACKING && (
        <div className="absolute inset-0 flex flex-col items-center justify-center bg-black/90 text-white z-40">
           {appState === AppState.LOADING_MODEL && (
             <div className="flex flex-col items-center">
               <div className="w-12 h-12 border-4 border-green-500 border-t-transparent rounded-full animate-spin mb-4 shadow-[0_0_20px_rgba(0,255,0,0.3)]"></div>
               <p className="tracking-widest text-green-500">INITIALIZING PHYSICS...</p>
             </div>
           )}
           {appState === AppState.AWAITING_CAMERA && (
             <button 
              onClick={enableCam}
              className="px-10 py-4 bg-transparent border-2 border-green-500 text-green-500 font-bold rounded-none hover:bg-green-500 hover:text-black transition-all shadow-[0_0_20px_rgba(0,255,0,0.2)] tracking-widest uppercase"
             >
               ENTER ROOM
             </button>
           )}
        </div>
      )}
    </div>
  );
};

export default HandTracker;