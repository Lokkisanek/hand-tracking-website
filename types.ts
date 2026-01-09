// Define basic types for the Landmark data structure used by MediaPipe
export interface Landmark {
  x: number;
  y: number;
  z: number;
  visibility?: number;
}

export interface HandLandmarkerResult {
  landmarks: Landmark[][];
  worldLandmarks: Landmark[][];
  handedness: { index: number; score: number; categoryName: string; displayName: string }[][];
}

export interface GestureAnalysis {
  name: string;
  confidence: number;
  description: string;
}

export enum AppState {
  LOADING_MODEL = 'LOADING_MODEL',
  AWAITING_CAMERA = 'AWAITING_CAMERA',
  TRACKING = 'TRACKING',
  ERROR = 'ERROR'
}
