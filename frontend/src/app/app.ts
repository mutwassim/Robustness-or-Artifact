import { Component, OnInit, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { FEATURES } from './feature-schema';
import { PredictionService, PredictionResponse } from './prediction.service';
import { AttackPlayground } from './attack-playground';
import { ResearchResults } from './research-results';

type Tab = 'check' | 'attack' | 'results';

@Component({
  selector: 'app-root',
  imports: [FormsModule, AttackPlayground, ResearchResults],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App implements OnInit {
  private api = inject(PredictionService);

  readonly fields = FEATURES;
  readonly deployedStatic = !['localhost', '127.0.0.1'].includes(window.location.hostname);
  readonly examples = [
    { label: 'Try a safe URL', url: 'https://www.southbankmosaics.com' },
    { label: 'Try a phishing URL', url: 'http://login-apple.com/verify' },
  ];

  readonly tabs: { id: Tab; label: string }[] = [
    { id: 'check', label: 'Check a URL' },
    { id: 'attack', label: 'Attack a URL' },
    { id: 'results', label: 'Findings' },
  ];
  tab = signal<Tab>('check');

  // Hero: measured outputs of the two deployed models for the example below
  // (POST /attack, family "template"); the replay counter restarts the animation.
  heroRun = signal(0);
  templateEvasion = signal<{ model: string; evaded: number }[]>([]);
  testPhishingN = signal<number | null>(null);

  values: Record<string, string> = Object.fromEntries(FEATURES.map(f => [f.name, '']));
  loading = signal(false);
  error = signal('');
  result = signal<PredictionResponse | null>(null);

  ngOnInit() {
    this.api.results().subscribe({
      next: d => {
        const recall: Record<string, number> = d?.template_attack_phish_recall ?? {};
        this.templateEvasion.set(Object.entries(recall).map(([model, r]) => ({ model, evaded: 1 - r })));
        this.testPhishingN.set(d?.test_phishing_n ?? null);
      },
      error: () => this.templateEvasion.set([]),
    });
  }

  modelLabel(model: string) {
    return model === 'LR' ? 'logistic regression' : model;
  }

  replayHero() {
    this.heroRun.update(n => n + 1);
  }

  pct(v: number, digits = 0) {
    return (v * 100).toFixed(digits) + '%';
  }

  // Original-URL model first, then the template-neutral one
  modelKeys(r: PredictionResponse) {
    return ['original', 'host_only'].filter(k => r.models && k in r.models);
  }

  modelName(key: string) {
    return key === 'original' ? 'Model reproduced from the paper' : 'Template-neutral model';
  }

  useExample(url: string) {
    this.values['URL'] = url;
    this.result.set(null);
    this.error.set('');
  }

  submit() {
    this.error.set('');
    this.result.set(null);

    if (this.deployedStatic) {
      this.error.set('This public copy has no model server. Run the project with Docker Compose to check URLs.');
      return;
    }

    const payload: Record<string, string> = {};
    for (const field of this.fields) {
      const value = (this.values[field.name] ?? '').trim();
      if (field.required && !value) {
        this.error.set('Enter a URL to check.');
        return;
      }
      if (field.maxLength && value.length > field.maxLength) {
        this.error.set(`The URL is longer than ${field.maxLength} characters. Shorten it and try again.`);
        return;
      }
      payload[field.name] = value;
    }

    this.loading.set(true);
    this.api.predict(payload).subscribe({
      next: r => {
        this.result.set(r);
        this.loading.set(false);
      },
      error: err => {
        this.error.set(
          `The model server did not answer (${err.status || 'no connection'}). ` +
          `${err.error?.error || 'Check that the backend container is running.'}`
        );
        this.loading.set(false);
      },
    });
  }
}
