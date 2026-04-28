export type Intent = 'general_chat' | 'prediction' | 'image_generation';

export type PredictionType = 'stock' | 'real_estate';

export interface PredictionResult {
  current_value: number;
  predicted_value: number;
  change_percent: number;
  direction: string;
  confidence_lower: number;
  confidence_upper: number;
  stock_name?: string;
  location?: string;
  prediction_date?: string;
  prediction_period?: string;
}

export interface MessageResponse {
  intent: Intent;
  response_text: string;
  chatbot_response?: string | null;
  prediction_type?: PredictionType | null;
  prediction_result?: PredictionResult | null;
  image_url?: string | null;
  prompt?: string | null;
}

export interface HealthResponse {
  status: string;
  models_loaded: boolean;
  gpu: boolean;
}

export interface ChatTurn {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  response?: MessageResponse;
}
