import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

export interface ModelVerdict {
  title: string;
  prediction: 'Legitimate' | 'Phishing';
  is_phishing: boolean;
  phishing_probability: number;
}

// Keyed by model: "original" (learns the benign template) and "host_only" (template-neutral)
export type ModelVerdicts = Record<string, ModelVerdict>;

export interface PredictionResponse {
  prediction: 'Legitimate' | 'Phishing';
  is_phishing: boolean;
  phishing_probability: number;
  probabilities: number[]; // [Legitimate, Phishing]
  task: string;
  model_version?: string;
  models?: ModelVerdicts;
  disclaimer?: string;
}

export interface AttackResponse {
  family: string;
  depth: number | null;
  seed: number;
  identity: 'preserving' | 'altering';
  note: string;
  original: { URL: string; models: ModelVerdicts };
  mutated: { URL: string; models: ModelVerdicts };
  disclaimer: string;
}

@Injectable({ providedIn: 'root' })
export class PredictionService {
  private http = inject(HttpClient);

  predict(payload: Record<string, string>): Observable<PredictionResponse> {
    return this.http.post<PredictionResponse>('/api/predict', payload);
  }

  attack(url: string, family: string, depth: number, seed: number): Observable<AttackResponse> {
    return this.http.post<AttackResponse>('/api/attack', { URL: url, family, depth, seed });
  }

  // Static file written by experiments/make_report.py; works on GitHub Pages too
  results(): Observable<any> {
    return this.http.get('results.json');
  }
}
