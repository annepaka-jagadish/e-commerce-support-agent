import { useEffect, useState } from 'react';

type Theme = 'system' | 'light' | 'dark';

const SWATCHES = [
  { name: 'page', cls: 'bg-page border-border' },
  { name: 'surface', cls: 'bg-surface border-border' },
  { name: 'border', cls: 'bg-border border-border' },
  { name: 'text', cls: 'bg-fg border-border' },
  { name: 'muted', cls: 'bg-muted border-border' },
  { name: 'accent', cls: 'bg-accent border-border' },
  { name: 'tint', cls: 'bg-tint border-border' },
] as const;

function applyTheme(theme: Theme) {
  const isDark =
    theme === 'dark' ||
    (theme === 'system' && window.matchMedia('(prefers-color-scheme: dark)').matches);
  document.documentElement.classList.toggle('dark', isDark);
  document.documentElement.style.colorScheme = isDark ? 'dark' : 'light';
}

export default function App() {
  const [theme, setTheme] = useState<Theme>(() => {
    const stored = localStorage.getItem('theme');
    return stored === 'light' || stored === 'dark' ? stored : 'system';
  });

  useEffect(() => {
    if (theme === 'system') localStorage.removeItem('theme');
    else localStorage.setItem('theme', theme);
    applyTheme(theme);
  }, [theme]);

  return (
    <main className="mx-auto max-w-3xl space-y-8 p-8">
      <header className="space-y-1">
        <h1 className="text-2xl font-semibold">Support</h1>
        <p className="text-sm text-muted">Phase 0b — design tokens and theme.</p>
      </header>

      <section className="space-y-3">
        <h2 className="text-sm font-medium text-muted">Tokens</h2>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          {SWATCHES.map((s) => (
            <div key={s.name} className="space-y-1.5">
              <div className={`h-16 rounded-control border ${s.cls}`} />
              <p className="text-xs text-muted">{s.name}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="space-y-3">
        <h2 className="text-sm font-medium text-muted">Theme</h2>
        <div className="flex gap-2">
          {(['system', 'light', 'dark'] as const).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => setTheme(t)}
              aria-pressed={theme === t}
              className={`rounded-control border px-3 py-1.5 text-sm capitalize ${
                theme === t
                  ? 'border-accent bg-tint text-fg'
                  : 'border-border bg-surface text-muted hover:text-fg'
              }`}
            >
              {t}
            </button>
          ))}
        </div>
      </section>

      <section className="space-y-3">
        <h2 className="text-sm font-medium text-muted">Surfaces</h2>
        <div className="space-y-2">
          <div className="rounded-card border border-border bg-surface p-4">
            <p className="text-sm">Surface card, 16px radius.</p>
          </div>
          <input
            className="w-full rounded-control border border-input-border bg-page px-3 py-2 text-sm outline-none"
            placeholder="Input, 10px radius"
          />
        </div>
      </section>
    </main>
  );
}
