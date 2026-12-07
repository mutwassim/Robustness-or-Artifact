import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { provideHttpClientTesting } from '@angular/common/http/testing';
import { App } from './app';

describe('App', () => {
  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [App],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    }).compileComponents();
  });

  it('should create the app', () => {
    const fixture = TestBed.createComponent(App);
    expect(fixture.componentInstance).toBeTruthy();
  });

  it('should diff URLs at character level', async () => {
    const { diffUrls } = await import('./attack-playground');
    const d = diffUrls('http://login-apple.com/verify', 'https://www.login-apple.com');
    expect(d.after.filter(s => s.kind === 'ins').map(s => s.text).join('')).toBe('swww.');
    expect(d.before.filter(s => s.kind === 'del').map(s => s.text).join('')).toBe('/verify');
  });

  it('should render title', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const compiled = fixture.nativeElement as HTMLElement;
    expect(compiled.querySelector('h1')?.textContent).toContain('lets it through');
  });

  it('should show the three sections in the navigation', async () => {
    const fixture = TestBed.createComponent(App);
    await fixture.whenStable();
    const tabs = (fixture.nativeElement as HTMLElement).querySelectorAll('.nav button');
    expect(tabs.length).toBe(3);
  });
});
