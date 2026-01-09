import { GoogleGenAI, Type } from "@google/genai";

// Initialize the Gemini Client
// Note: In a production environment, ensure process.env.API_KEY is defined.
const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

export const analyzeHandGesture = async (base64Image: string): Promise<string> => {
  try {
    // We strip the data URL prefix if present to get just the base64 string
    const cleanBase64 = base64Image.replace(/^data:image\/(png|jpeg|jpg);base64,/, '');

    const response = await ai.models.generateContent({
      model: 'gemini-3-flash-preview',
      contents: {
        parts: [
          {
            inlineData: {
              mimeType: 'image/png',
              data: cleanBase64
            }
          },
          {
            text: `Look at this hand gesture. Invent a cool, sci-fi or fantasy "Spell Name" or "Tech Ability" for this pose.
            Examples: "Plasma Cannon", "Void Grip", "Time Freeze", "Nano Shield".
            Return ONLY the name. Maximum 4 words.`
          }
        ]
      },
      config: {
        temperature: 0.8, // Increased creativity
      }
    });

    return response.text || "Unknown Signal";
  } catch (error) {
    console.error("Gemini analysis failed:", error);
    return "Signal Lost";
  }
};