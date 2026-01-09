import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import { Landmark } from "../types";

let handLandmarker: HandLandmarker | null = null;

export const createHandLandmarker = async (): Promise<HandLandmarker> => {
  if (handLandmarker) return handLandmarker;

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );

  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
      delegate: "GPU"
    },
    runningMode: "VIDEO",
    numHands: 2
  });

  return handLandmarker;
};

// Helper to calculate distance between two landmarks (3D distance)
export const calculateDistance = (p1: Landmark, p2: Landmark): number => {
  // Simple Euclidean distance
  return Math.sqrt(
    Math.pow(p1.x - p2.x, 2) + 
    Math.pow(p1.y - p2.y, 2) + 
    Math.pow((p1.z || 0) - (p2.z || 0), 2)
  );
};
