import { Component, inject, input, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { AttackResponse, PredictionService } from './prediction.service';

export interface Segment {
  text: string;
  kind: 'same' | 'ins' | 'del';
}

/** Character-level diff (longest common subsequence) of two URLs. */
export function diffUrls(a: string, b: string): { before: Segment[]; after: Segment[] } {
  if (a.length * b.length > 4_000_000) {
    return { before: [{ text: a, kind: 'del' }], after: [{ text: b, kind: 'ins' }] };
  }
  const n = a.length, m = b.length;
  const dp: Uint16Array[] = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  const before: Segment[] = [], after: Segment[] = [];
  const push = (list: Segment[], text: string, kind: Segment['kind']) => {
    const last = list[list.length - 1];
    if (last && last.kind === kind) last.text += text;
    else list.push({ text, kind });
  };
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      push(before, a[i], 'same');
      push(after, b[j], 'same');
      i++; j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      push(before, a[i++], 'del');
    } else {
      push(after, b[j++], 'ins');
    }
  }
  while (i < n) push(before, a[i++], 'del');
  while (j < m) push(after, b[j++], 'ins');
  return { before, after };
}

@Component({
  selector: 'app-attack-playground',
  imports: [FormsModule],
  templateUrl: './attack-playground.html',
})
export class AttackPlayground {
  private api = inject(PredictionService);
  readonly disabled = input(false);

  readonly families = [
    { value: 'template', label: 'Rewrite as a homepage (template mimicry)', depths: false },
    { value: 'subdomain', label: 'Add subdomains', depths: true },
    { value: 'typo', label: 'Introduce typos', depths: true },
    { value: 'tldswap', label: 'Swap the domain ending', depths: true },
    { value: 'homoglyph', label: 'Use look-alike letters', depths: true },
    { value: 'padding', label: 'Pad the path with trust words', depths: true },
    { value: 'path', label: 'Add sensitive path segments', depths: true },
  ];
  readonly presets = [
    { label: 'Disguise a phishing URL', url: 'http://login-apple.com/verify', family: 'template' },
    { label: 'Add subdomains to a safe URL', url: 'https://www.southbankmosaics.com', family: 'subdomain' },
    { label: 'Swap a safe URL’s ending', url: 'https://www.southbankmosaics.com', family: 'tldswap' },
  ];

  url = 'http://login-apple.com/verify';
  family = 'template';
  depth = 1;
  seed = 1337;

  loading = signal(false);
  error = signal('');
  result = signal<AttackResponse | null>(null);
  diff = signal<{ before: Segment[]; after: Segment[] } | null>(null);

  usesDepth() {
    return this.families.find(f => f.value === this.family)?.depths ?? true;
  }

  usePreset(p: { url: string; family: string }) {
    this.url = p.url;
    this.family = p.family;
    this.depth = 1;
    this.result.set(null);
    this.diff.set(null);
  }

  run() {
    this.error.set('');
    this.result.set(null);
    this.diff.set(null);
    if (this.disabled()) {
      this.error.set('This public copy has no model server. Run the project with Docker Compose to attack URLs.');
      return;
    }
    const url = this.url.trim();
    if (!url) {
      this.error.set('Enter a URL to attack.');
      return;
    }
    this.loading.set(true);
    this.api.attack(url, this.family, Number(this.depth), Number(this.seed)).subscribe({
      next: r => {
        this.result.set(r);
        this.diff.set(diffUrls(r.original.URL, r.mutated.URL));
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

  // Original-URL model first, then the template-neutral one
  keys(r: AttackResponse) {
    return ['original', 'host_only'].filter(k => k in r.original.models && k in r.mutated.models);
  }

  modelName(key: string) {
    return key === 'original' ? 'Model reproduced from the paper' : 'Template-neutral model';
  }

  flipped(r: AttackResponse, key: string) {
    return r.original.models[key]?.prediction !== r.mutated.models[key]?.prediction;
  }

  pct(v: number) {
    return (v * 100).toFixed(1) + '%';
  }
}
