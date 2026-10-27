import React, { useState, useRef, useMemo, useEffect } from 'react';
import type { ForecastResult } from '../../types';

interface ForecastChartProps {
  data: ForecastResult | null;
  isLoading: boolean;
  error?: string | null;
  onRetry?: () => void;
}

export const ForecastChart: React.FC<ForecastChartProps> = ({
  data,
  isLoading,
  error,
  onRetry
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const [dimensions, setDimensions] = useState({ width: 900, height: 420 });

  // Legend toggles
  const [showHistory, setShowHistory] = useState(true);
  const [showForecast, setShowForecast] = useState(true);
  const [showBands, setShowBands] = useState(true);
  const [showActuals, setShowActuals] = useState(true);

  // Time Window filter
  const [timeWindow, setTimeWindow] = useState<'1M' | '3M' | '6M' | '1Y' | 'FOCUS' | 'ALL'>('1Y');

  // Hover state
  const [hoverIndex, setHoverIndex] = useState<{
    type: 'history' | 'forecast' | 'actual';
    index: number;
    x: number;
    y: number;
  } | null>(null);

  // Responsive resize
  useEffect(() => {
    if (!containerRef.current) return;
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.contentRect.width > 0) {
          setDimensions({
            width: Math.max(480, entry.contentRect.width),
            height: Math.max(340, Math.min(480, Math.round(entry.contentRect.width * 0.42)))
          });
        }
      }
    });
    observer.observe(containerRef.current);
    return () => observer.disconnect();
  }, []);

  // Filter history by time window
  const filteredHistory = useMemo(() => {
    if (!data || !data.historicalPoints.length) return [];
    const pts = data.historicalPoints;
    switch (timeWindow) {
      case '1M':
        return pts.slice(-22);
      case '3M':
        return pts.slice(-66);
      case '6M':
        return pts.slice(-130);
      case '1Y':
        return pts.slice(-252);
      case 'FOCUS':
        return pts.slice(-Math.min(60, Math.max(20, data.horizonDays * 2)));
      case 'ALL':
      default:
        return pts;
    }
  }, [data, timeWindow]);

  // Combined timeline for coordinate calculation
  const chartMath = useMemo(() => {
    if (!data || filteredHistory.length === 0) return null;

    const hist = filteredHistory;
    const fcast = data.forecastPoints;
    const acts = data.actualPoints || [];

    // Collect all values to determine Y scale
    let minY = Infinity;
    let maxY = -Infinity;

    if (showHistory) {
      hist.forEach(p => {
        if (p.value < minY) minY = p.value;
        if (p.value > maxY) maxY = p.value;
      });
    }

    if (showForecast && fcast.length > 0) {
      fcast.forEach(p => {
        const lower = showBands && p.lower95 !== undefined ? p.lower95 : p.mean;
        const upper = showBands && p.upper95 !== undefined ? p.upper95 : p.mean;
        if (lower < minY) minY = lower;
        if (upper > maxY) maxY = upper;
      });
    }

    if (showActuals && acts.length > 0) {
      acts.forEach(p => {
        if (p.value < minY) minY = p.value;
        if (p.value > maxY) maxY = p.value;
      });
    }

    if (minY === Infinity || maxY === -Infinity) {
      minY = data.lastObservedValue * 0.9;
      maxY = data.lastObservedValue * 1.1;
    }

    // Add 6% padding on Y axis for visual elegance
    const yPad = (maxY - minY) * 0.08 || 10;
    minY -= yPad;
    maxY += yPad;

    // Margins
    const margin = { top: 32, right: 75, bottom: 42, left: 24 };
    const plotWidth = Math.max(100, dimensions.width - margin.left - margin.right);
    const plotHeight = Math.max(100, dimensions.height - margin.top - margin.bottom);

    // Total time steps: length of filtered history + forecast horizon
    const totalPointsCount = hist.length + (showForecast ? fcast.length : 0);
    const getX = (index: number) => margin.left + (index / (Math.max(1, totalPointsCount - 1))) * plotWidth;
    const getY = (val: number) => margin.top + plotHeight - ((val - minY) / (maxY - minY)) * plotHeight;

    // Origin index where history ends and forecast begins
    const originIndex = hist.length - 1;
    const originX = getX(originIndex);

    // Generate SVG path for historical points
    const histPath = hist.reduce((acc, p, i) => {
      const x = getX(i);
      const y = getY(p.value);
      return i === 0 ? `M ${x} ${y}` : `${acc} L ${x} ${y}`;
    }, '');

    // Area fill under history
    const histArea = hist.length > 0 ? `${histPath} L ${getX(hist.length - 1)} ${margin.top + plotHeight} L ${getX(0)} ${margin.top + plotHeight} Z` : '';

    // Generate SVG path for forecast
    let fcastPath = '';
    let bands95Path = '';
    let bands80Path = '';

    if (fcast.length > 0) {
      // Connect from the last historical point
      const lastHist = hist[hist.length - 1];
      const startX = originX;
      const startY = getY(lastHist.value);

      const fcastCoords = fcast.map((p, i) => ({
        x: getX(originIndex + 1 + i),
        y: getY(p.mean),
        l80: p.lower80 ? getY(p.lower80) : getY(p.mean),
        u80: p.upper80 ? getY(p.upper80) : getY(p.mean),
        l95: p.lower95 ? getY(p.lower95) : getY(p.mean),
        u95: p.upper95 ? getY(p.upper95) : getY(p.mean)
      }));

      // Forecast mean line
      fcastPath = `M ${startX} ${startY}` + fcastCoords.map(c => ` L ${c.x} ${c.y}`).join('');

      // 95% Confidence Band
      if (showBands) {
        const top95 = fcastCoords.map(c => `L ${c.x} ${c.u95}`).join(' ');
        const bottom95 = fcastCoords.slice().reverse().map(c => `L ${c.x} ${c.l95}`).join(' ');
        bands95Path = `M ${startX} ${startY} ${top95} ${bottom95} Z`;

        // 80% Confidence Band
        const top80 = fcastCoords.map(c => `L ${c.x} ${c.u80}`).join(' ');
        const bottom80 = fcastCoords.slice().reverse().map(c => `L ${c.x} ${c.l80}`).join(' ');
        bands80Path = `M ${startX} ${startY} ${top80} ${bottom80} Z`;
      }
    }

    // Actual ground truth path if backtesting
    let actsPath = '';
    if (acts.length > 0) {
      const lastHist = hist[hist.length - 1];
      actsPath = `M ${originX} ${getY(lastHist.value)}` + acts.map((p, i) => ` L ${getX(originIndex + 1 + i)} ${getY(p.value)}`).join('');
    }

    // Y Axis Ticks (5 horizontal levels)
    const yTicks = [0, 0.25, 0.5, 0.75, 1.0].map(pct => {
      const val = minY + pct * (maxY - minY);
      return {
        value: val,
        y: getY(val)
      };
    });

    // X Axis Ticks (Sample 5-6 points across timeline)
    const xTicks: Array<{ date: string; x: number }> = [];
    const stepInterval = Math.max(1, Math.floor(totalPointsCount / 6));
    for (let k = 0; k < totalPointsCount; k += stepInterval) {
      let dStr = '';
      if (k < hist.length) {
        dStr = hist[k].date;
      } else if (fcast[k - hist.length]) {
        dStr = fcast[k - hist.length].date;
      }
      if (dStr) {
        xTicks.push({
          date: dStr,
          x: getX(k)
        });
      }
    }

    return {
      margin,
      plotWidth,
      plotHeight,
      minY,
      maxY,
      getX,
      getY,
      originX,
      histPath,
      histArea,
      fcastPath,
      bands95Path,
      bands80Path,
      actsPath,
      yTicks,
      xTicks,
      hist,
      fcast,
      acts,
      originIndex
    };
  }, [data, filteredHistory, dimensions, showHistory, showForecast, showBands, showActuals]);

  // Handle Mouse Hover
  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!chartMath || !containerRef.current) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;

    const { margin, plotWidth, hist, fcast } = chartMath;
    if (mouseX < margin.left || mouseX > margin.left + plotWidth) {
      setHoverIndex(null);
      return;
    }

    const totalCount = hist.length + (showForecast ? fcast.length : 0);
    const relX = (mouseX - margin.left) / plotWidth;
    const nearestIndex = Math.round(relX * (totalCount - 1));

    if (nearestIndex < hist.length) {
      setHoverIndex({
        type: 'history',
        index: nearestIndex,
        x: chartMath.getX(nearestIndex),
        y: mouseY
      });
    } else {
      const fcastIdx = nearestIndex - hist.length;
      if (fcast[fcastIdx]) {
        setHoverIndex({
          type: 'forecast',
          index: fcastIdx,
          x: chartMath.getX(nearestIndex),
          y: mouseY
        });
      }
    }
  };

  const handleMouseLeave = () => {
    setHoverIndex(null);
  };

  // Get active hover information
  const hoveredInfo = useMemo(() => {
    if (!hoverIndex || !chartMath || !data) return null;
    if (hoverIndex.type === 'history') {
      const pt = chartMath.hist[hoverIndex.index];
      if (!pt) return null;
      const diffFromT0 = data.lastObservedValue ? ((pt.value - data.lastObservedValue) / data.lastObservedValue) * 100 : 0;
      return {
        type: 'Historical Observation',
        date: pt.date,
        price: pt.value,
        change: diffFromT0,
        volume: pt.volume
      };
    } else {
      const pt = chartMath.fcast[hoverIndex.index];
      if (!pt) return null;
      const diffFromT0 = data.lastObservedValue ? ((pt.mean - data.lastObservedValue) / data.lastObservedValue) * 100 : 0;
      return {
        type: `Forecast ($T_{+${hoverIndex.index + 1}})`,
        date: pt.date,
        price: pt.mean,
        change: diffFromT0,
        lower80: pt.lower80,
        upper80: pt.upper80,
        lower95: pt.lower95,
        upper95: pt.upper95
      };
    }
  }, [hoverIndex, chartMath, data]);

  return (
    <div
      ref={containerRef}
      style={{
        width: '100%',
        backgroundColor: '#06110c',
        border: '1px solid #26362e',
        borderRadius: '4px',
        position: 'relative',
        display: 'flex',
        flexDirection: 'column',
        overflow: 'hidden'
      }}
    >
      {/* Top Chart Toolbar */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '10px 16px',
          borderBottom: '1px solid #1c2b23',
          backgroundColor: '#0a1711',
          flexWrap: 'wrap',
          gap: '8px'
        }}
      >
        {/* Title & Status */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <span style={{ fontFamily: 'var(--font-mono)', fontSize: '11px', letterSpacing: '0.1em', textTransform: 'uppercase', color: '#8f9a92' }}>
            CHART ENGINE
          </span>
          <span style={{ color: '#26362e' }}>|</span>
          <span style={{ fontSize: '13px', fontWeight: 500, color: '#f1eae1' }}>
            {data ? `${data.asset} · ${data.modelName}` : 'Time-Series Visualizer'}
          </span>
          {data?.isSimulated && (
            <span
              style={{
                fontFamily: 'var(--font-mono)',
                fontSize: '10px',
                padding: '2px 6px',
                borderRadius: '2px',
                backgroundColor: 'rgba(201, 161, 90, 0.12)',
                color: '#c9a15a',
                border: '1px solid rgba(201, 161, 90, 0.3)'
              }}
            >
              SIMULATED PROJECTION
            </span>
          )}
        </div>

        {/* Time Window Buttons */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
          {(['1M', '3M', '6M', '1Y', 'FOCUS', 'ALL'] as const).map(w => (
            <button
              key={w}
              onClick={() => setTimeWindow(w)}
              style={{
                padding: '3px 8px',
                fontSize: '11px',
                fontFamily: 'var(--font-mono)',
                borderRadius: '2px',
                border: '1px solid',
                borderColor: timeWindow === w ? '#a31c1b' : '#26362e',
                backgroundColor: timeWindow === w ? 'rgba(163, 28, 27, 0.2)' : 'transparent',
                color: timeWindow === w ? '#f1eae1' : '#8f9a92',
                cursor: 'pointer',
                transition: 'all 0.12s'
              }}
            >
              {w}
            </button>
          ))}
        </div>
      </div>

      {/* Main Plot Area */}
      <div style={{ position: 'relative', width: '100%', minHeight: '340px' }}>
        {/* Loading Overlay */}
        {isLoading && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              backgroundColor: 'rgba(6, 17, 12, 0.85)',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              zIndex: 10,
              gap: '12px'
            }}
          >
            <div
              style={{
                width: '32px',
                height: '32px',
                border: '2px solid #26362e',
                borderTopColor: '#a31c1b',
                borderRadius: '50%',
                animation: 'spin 0.8s linear infinite'
              }}
            />
            <span style={{ fontFamily: 'var(--font-mono)', fontSize: '12px', color: '#a9bdb1', letterSpacing: '0.05em' }}>
              CALCULATING TIMESFM FORECAST TRAJECTORY...
            </span>
          </div>
        )}

        {/* Error State */}
        {error && !isLoading && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              backgroundColor: 'rgba(6, 17, 12, 0.95)',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              zIndex: 10,
              padding: '24px',
              textAlign: 'center'
            }}
          >
            <div style={{ color: '#a31c1b', fontSize: '14px', fontWeight: 600, marginBottom: '8px' }}>
              Execution Error
            </div>
            <p style={{ color: '#8f9a92', fontSize: '13px', maxWidth: '480px', marginBottom: '16px' }}>
              {error}
            </p>
            {onRetry && (
              <button
                onClick={onRetry}
                style={{
                  padding: '6px 16px',
                  backgroundColor: '#a31c1b',
                  color: '#f1eae1',
                  borderRadius: '3px',
                  fontSize: '12px',
                  fontFamily: 'var(--font-mono)'
                }}
              >
                Retry Analysis
              </button>
            )}
          </div>
        )}

        {/* Empty State */}
        {!data && !isLoading && !error && (
          <div
            style={{
              height: '380px',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#8f9a92',
              gap: '8px'
            }}
          >
            <span style={{ fontFamily: 'var(--font-display)', fontSize: '20px', color: '#a9bdb1' }}>
              No Active Forecast Run
            </span>
            <span style={{ fontSize: '12px', color: '#8f9a92' }}>
              Select an asset, choose an expert model, and click &ldquo;Run Analysis&rdquo;.
            </span>
          </div>
        )}

        {/* SVG Chart */}
        {data && chartMath && (
          <svg
            width={dimensions.width}
            height={dimensions.height}
            onMouseMove={handleMouseMove}
            onMouseLeave={handleMouseLeave}
            style={{ display: 'block', cursor: 'crosshair' }}
          >
            <defs>
              {/* Gradient for historical line area */}
              <linearGradient id="histGradient" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#a9bdb1" stopOpacity="0.12" />
                <stop offset="100%" stopColor="#a9bdb1" stopOpacity="0.0" />
              </linearGradient>

              {/* Gradient for forecast 95% uncertainty band */}
              <linearGradient id="band95Gradient" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#a31c1b" stopOpacity="0.14" />
                <stop offset="100%" stopColor="#a31c1b" stopOpacity="0.04" />
              </linearGradient>

              {/* Gradient for forecast 80% uncertainty band */}
              <linearGradient id="band80Gradient" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#a31c1b" stopOpacity="0.22" />
                <stop offset="100%" stopColor="#a31c1b" stopOpacity="0.10" />
              </linearGradient>
            </defs>

            {/* Horizontal Grid Lines */}
            {chartMath.yTicks.map((t, idx) => (
              <g key={idx}>
                <line
                  x1={chartMath.margin.left}
                  y1={t.y}
                  x2={chartMath.margin.left + chartMath.plotWidth}
                  y2={t.y}
                  stroke="#1c2b23"
                  strokeWidth="1"
                  strokeDasharray="3 3"
                />
                <text
                  x={chartMath.margin.left + chartMath.plotWidth + 8}
                  y={t.y + 4}
                  fill="#8f9a92"
                  fontSize="11"
                  fontFamily="var(--font-mono)"
                >
                  ${t.value.toFixed(2)}
                </text>
              </g>
            ))}

            {/* X-Axis Tick Labels */}
            {chartMath.xTicks.map((xt, idx) => (
              <g key={idx}>
                <line
                  x1={xt.x}
                  y1={chartMath.margin.top}
                  x2={xt.x}
                  y2={chartMath.margin.top + chartMath.plotHeight}
                  stroke="#14211a"
                  strokeWidth="1"
                />
                <text
                  x={xt.x}
                  y={chartMath.margin.top + chartMath.plotHeight + 18}
                  fill="#8f9a92"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                  textAnchor="middle"
                >
                  {xt.date.slice(5)}
                </text>
              </g>
            ))}

            {/* Historical Fill Area */}
            {showHistory && (
              <path d={chartMath.histArea} fill="url(#histGradient)" />
            )}

            {/* 95% Confidence Band */}
            {showForecast && showBands && chartMath.bands95Path && (
              <path d={chartMath.bands95Path} fill="url(#band95Gradient)" stroke="none" />
            )}

            {/* 80% Confidence Band */}
            {showForecast && showBands && chartMath.bands80Path && (
              <path d={chartMath.bands80Path} fill="url(#band80Gradient)" stroke="none" />
            )}

            {/* Historical Price Path */}
            {showHistory && (
              <path
                d={chartMath.histPath}
                fill="none"
                stroke="#a9bdb1"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            )}

            {/* Actual Ground Truth Line (Backtest comparison) */}
            {showActuals && chartMath.actsPath && (
              <path
                d={chartMath.actsPath}
                fill="none"
                stroke="#c9a15a"
                strokeWidth="1.5"
                strokeDasharray="4 3"
              />
            )}

            {/* Forecast Origin Divider Line ($T_0$) */}
            <g>
              <line
                x1={chartMath.originX}
                y1={chartMath.margin.top}
                x2={chartMath.originX}
                y2={chartMath.margin.top + chartMath.plotHeight}
                stroke="#a31c1b"
                strokeWidth="1.2"
                strokeDasharray="4 4"
              />
              <rect
                x={chartMath.originX - 32}
                y={chartMath.margin.top - 20}
                width="64"
                height="16"
                fill="#171717"
                stroke="#26362e"
                rx="2"
              />
              <text
                x={chartMath.originX}
                y={chartMath.margin.top - 8}
                fill="#f1eae1"
                fontSize="9"
                fontFamily="var(--font-mono)"
                textAnchor="middle"
              >
                ORIGIN T₀
              </text>
            </g>

            {/* Forecast Path (Prominent Crimson) */}
            {showForecast && chartMath.fcastPath && (
              <path
                d={chartMath.fcastPath}
                fill="none"
                stroke="#a31c1b"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            )}

            {/* Forecast Endpoint Marker */}
            {showForecast && chartMath.fcast.length > 0 && (
              <g>
                <circle
                  cx={chartMath.getX(chartMath.originIndex + chartMath.fcast.length)}
                  cy={chartMath.getY(chartMath.fcast[chartMath.fcast.length - 1].mean)}
                  r="4.5"
                  fill="#a31c1b"
                  stroke="#f1eae1"
                  strokeWidth="1.5"
                />
              </g>
            )}

            {/* Crosshair & Hover Cursor */}
            {hoverIndex && (
              <g>
                <line
                  x1={hoverIndex.x}
                  y1={chartMath.margin.top}
                  x2={hoverIndex.x}
                  y2={chartMath.margin.top + chartMath.plotHeight}
                  stroke="#f1eae1"
                  strokeWidth="1"
                  strokeDasharray="2 2"
                  opacity="0.65"
                />
              </g>
            )}
          </svg>
        )}

        {/* Floating Tooltip */}
        {hoveredInfo && hoverIndex && chartMath && (
          <div
            style={{
              position: 'absolute',
              left: Math.min(hoverIndex.x + 12, dimensions.width - 240),
              top: Math.max(16, hoverIndex.y - 80),
              backgroundColor: '#171717',
              border: '1px solid #26362e',
              borderRadius: '4px',
              padding: '10px 14px',
              boxShadow: '0 8px 24px rgba(0,0,0,0.6)',
              pointerEvents: 'none',
              zIndex: 20,
              minWidth: '200px'
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
              <span style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92', textTransform: 'uppercase' }}>
                {hoveredInfo.type}
              </span>
              <span style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#a9bdb1' }}>
                {hoveredInfo.date}
              </span>
            </div>

            <div style={{ display: 'flex', alignItems: 'baseline', gap: '8px', marginBottom: '6px' }}>
              <span style={{ fontSize: '18px', fontWeight: 600, color: '#f1eae1', fontFamily: 'var(--font-mono)' }}>
                ${hoveredInfo.price.toFixed(2)}
              </span>
              <span
                style={{
                  fontSize: '11px',
                  fontFamily: 'var(--font-mono)',
                  color: hoveredInfo.change >= 0 ? '#66b895' : '#a31c1b',
                  fontWeight: 500
                }}
              >
                {hoveredInfo.change >= 0 ? '+' : ''}{hoveredInfo.change.toFixed(2)}%
              </span>
            </div>

            {hoveredInfo.lower80 !== undefined && (
              <div style={{ borderTop: '1px solid #26362e', paddingTop: '6px', fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>
                <div>80% Interval: [${hoveredInfo.lower80?.toFixed(2)} - ${hoveredInfo.upper80?.toFixed(2)}]</div>
                <div>95% Interval: [${hoveredInfo.lower95?.toFixed(2)} - ${hoveredInfo.upper95?.toFixed(2)}]</div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Interactive Legend Bar */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '8px 16px',
          borderTop: '1px solid #1c2b23',
          backgroundColor: '#0a1711',
          fontSize: '11px',
          fontFamily: 'var(--font-mono)',
          flexWrap: 'wrap',
          gap: '8px'
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
          {/* Historical Toggle */}
          <button
            onClick={() => setShowHistory(!showHistory)}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              color: showHistory ? '#f1eae1' : '#4a5750',
              cursor: 'pointer'
            }}
          >
            <span style={{ width: '12px', height: '2px', backgroundColor: '#a9bdb1', display: 'inline-block' }} />
            <span>Observed History</span>
          </button>

          {/* Forecast Toggle */}
          <button
            onClick={() => setShowForecast(!showForecast)}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              color: showForecast ? '#f1eae1' : '#4a5750',
              cursor: 'pointer'
            }}
          >
            <span style={{ width: '12px', height: '2.5px', backgroundColor: '#a31c1b', display: 'inline-block' }} />
            <span>TimesFM Forecast Path</span>
          </button>

          {/* Uncertainty Band Toggle */}
          <button
            onClick={() => setShowBands(!showBands)}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '6px',
              color: showBands ? '#f1eae1' : '#4a5750',
              cursor: 'pointer'
            }}
          >
            <span style={{ width: '10px', height: '10px', backgroundColor: 'rgba(163, 28, 27, 0.25)', border: '1px solid #a31c1b', display: 'inline-block' }} />
            <span>80% / 95% Dispersion Bounds</span>
          </button>

          {/* Actuals Ground Truth Toggle */}
          {data?.actualPoints && data.actualPoints.length > 0 && (
            <button
              onClick={() => setShowActuals(!showActuals)}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '6px',
                color: showActuals ? '#f1eae1' : '#4a5750',
                cursor: 'pointer'
              }}
            >
              <span style={{ width: '12px', height: '1.5px', backgroundColor: '#c9a15a', borderStyle: 'dashed', display: 'inline-block' }} />
              <span>Actual Ground Truth (Backtest)</span>
            </button>
          )}
        </div>

        <div style={{ color: '#8f9a92', fontSize: '10px' }}>
          Origin: {data?.historicalEnd || 'N/A'} | Horizon: {data?.horizonDays || 0}D
        </div>
      </div>
    </div>
  );
};
