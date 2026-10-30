import { describe, expect, it } from 'vitest';
import { renderToStaticMarkup } from 'react-dom/server';

import App from './App';
import { RegimesRiskWorkspace } from './components/regimes/RegimesRiskWorkspace';
import { ModelsWorkspace } from './components/models/ModelsWorkspace';
import { TEST_ASSETS, TEST_CAPABILITIES } from './test/fixtures';

// These are render smoke tests: effects (and therefore network calls) do not run
// in server rendering, so they verify that the component tree renders without
// throwing for the real prop shapes and shows an explicit loading state rather
// than fabricated values. Interaction tests live next to the components that
// own them (PortfolioWorkspace.test.tsx, ReportsWorkspace.test.tsx).
describe('render smoke tests', () => {
  it('renders the app shell with a loading state before data arrives', () => {
    const html = renderToStaticMarkup(<App />);
    expect(html).toContain('LOADING ASSETS AND MODEL CAPABILITIES');
    expect(html).not.toContain('undefined');
  });

  it('opens on the portfolio workspace tab with Reports in the navigation', () => {
    const html = renderToStaticMarkup(<App />);
    expect(html).toContain('1. Portfolio');
    expect(html).toContain('5. Reports');
    expect(html.toLowerCase()).not.toContain('demo mode');
    expect(html.toLowerCase()).not.toContain('copilot');
  });

  it('renders the regime/risk workspace loading states without data', () => {
    const html = renderToStaticMarkup(
      <RegimesRiskWorkspace
        assets={TEST_ASSETS}
        selectedAsset={TEST_ASSETS[0].symbol}
        onAssetChange={() => undefined}
      />,
    );
    expect(html).toContain('COMPUTING HMM FILTERED POSTERIORS');
    expect(html).toContain('COMPUTING RISK ENGINE METRICS');
    // Asset selector is populated from the provided universe only.
    TEST_ASSETS.forEach((asset) => {
      expect(html).toContain(asset.symbol);
    });
  });

  it('renders the comparison workspace with backend-served methods only', () => {
    const html = renderToStaticMarkup(
      <ModelsWorkspace
        assets={TEST_ASSETS}
        models={TEST_CAPABILITIES.models}
        selectedAsset={TEST_ASSETS[0].symbol}
        onAssetChange={() => undefined}
      />,
    );
    TEST_CAPABILITIES.models.forEach((model) => {
      expect(html).toContain(model.name);
    });
    expect(html.toLowerCase()).not.toContain('lora');
    expect(html.toLowerCase()).not.toContain('mixture-of-experts');
  });
});
