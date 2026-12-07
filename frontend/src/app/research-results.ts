import { Component, OnInit, inject, signal } from '@angular/core';
import { PredictionService } from './prediction.service';

@Component({
  selector: 'app-research-results',
  templateUrl: './research-results.html',
})
export class ResearchResults implements OnInit {
  private api = inject(PredictionService);
  data = signal<any>(null);
  error = signal('');

  readonly attackNames: Record<string, string> = {
    clean: 'No attack',
    subdomain: 'Add subdomains',
    typo: 'Typos',
    tldswap: 'Swap the ending',
    homoglyph: 'Look-alike letters',
    template: 'Rewrite as a homepage',
  };

  attackName(family: string) {
    return this.attackNames[family] || family;
  }

  ngOnInit() {
    this.api.results().subscribe({
      next: d => this.data.set(d),
      error: () => this.error.set('The results file is missing. Run python experiments/make_report.py, then reload.'),
    });
  }

  pct(v: number | null | undefined, digits = 1) {
    return v === null || v === undefined ? '—' : (v * 100).toFixed(digits) + '%';
  }

  ci(v: number[] | null | undefined) {
    return v ? `${(Math.max(0, v[0]) * 100).toFixed(1)}–${(v[1] * 100).toFixed(1)}%` : '';
  }

  pvalue(p: number) {
    if (p >= 0.001) return p.toFixed(2);
    const [m, e] = p.toExponential(1).split('e');
    return `${m} × 10${this.superscript(e)}`;
  }

  private superscript(e: string) {
    const map: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
      '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹', '+': '' };
    return e.split('').map(c => map[c] ?? c).join('');
  }

  modelNames(d: any): string[] {
    return Object.keys(d.attacks[0]).filter(k => typeof d.attacks[0][k] === 'object');
  }

  displayModel(name: string) {
    return name === 'LR original URL' ? 'Reproduced model' : name === 'LR host-only' ? 'Template-neutral' : name;
  }

  templateEvasion(d: any): { model: string; evaded: number }[] {
    const recall: Record<string, number> = d.template_attack_phish_recall ?? {};
    return Object.entries(recall).map(([model, r]) => ({
      model: model === 'LR' ? 'logistic regression' : model,
      evaded: 1 - r,
    }));
  }
}
