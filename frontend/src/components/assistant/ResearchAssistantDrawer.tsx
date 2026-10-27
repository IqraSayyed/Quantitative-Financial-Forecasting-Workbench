import React, { useState } from 'react';
import type { AssistantMessage, ForecastResult, RegimeType } from '../../types';
import { apiClient } from '../../api/client';

interface ResearchAssistantDrawerProps {
  isOpen: boolean;
  onClose: () => void;
  activeAsset: string;
  activeModel: string;
  horizonDays: number;
  currentRegime?: RegimeType;
  forecastData: ForecastResult | null;
}

export const ResearchAssistantDrawer: React.FC<ResearchAssistantDrawerProps> = ({
  isOpen,
  onClose,
  activeAsset,
  activeModel,
  horizonDays,
  currentRegime = 'Bull',
  forecastData
}) => {
  const counterRef = React.useRef(0);
  const [messages, setMessages] = useState<AssistantMessage[]>([
    {
      id: 'msg-init',
      role: 'assistant',
      content: `Welcome to the Quantitative Research Copilot. I can synthesize TimesFM model trajectory forecasts, analyze HMM regime state shifts, and evaluate tail-risk distributions for **${activeAsset}**.`,
      timestamp: '09:30 AM',
      isSimulated: true,
      suggestions: [
        `Explain the selected forecast for ${activeAsset}`,
        `Summarise the detected market regime`,
        `Explain the risk metrics in this analysis`,
        `Compare available model outputs`
      ]
    }
  ]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const sendMessage = async (textToSend?: string) => {
    const query = textToSend || input.trim();
    if (!query || isLoading) return;

    counterRef.current += 1;
    const currentId = `usr-${counterRef.current}`;
    const userMsg: AssistantMessage = {
      id: currentId,
      role: 'user',
      content: query,
      timestamp: 'Just now'
    };

    setMessages(prev => [...prev, userMsg]);
    if (!textToSend) setInput('');
    setIsLoading(true);
    setError(null);

    try {
      const res = await apiClient.sendAssistantMessage({
        message: query,
        context: {
          asset: activeAsset,
          modelId: activeModel,
          horizonDays,
          currentRegime,
          lastPrice: forecastData?.lastObservedValue,
          forecastEndpoint: forecastData?.forecastEndpoint,
          percentChange: forecastData?.percentChange
        },
        conversationHistory: messages.map(m => ({
          role: m.role === 'user' ? 'user' : 'assistant',
          content: m.content
        }))
      });

      if (res.success) {
        counterRef.current += 1;
        const asstId = `asst-${counterRef.current}`;
        const assistantMsg: AssistantMessage = {
          id: asstId,
          role: 'assistant',
          content: res.reply,
          timestamp: 'Just now',
          isSimulated: res.isSimulated,
          suggestions: res.suggestions
        };
        setMessages(prev => [...prev, assistantMsg]);
      } else {
        setError(res.error || 'Failed to process assistant request');
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Assistant request failed');
    } finally {
      setIsLoading(false);
    }
  };

  if (!isOpen) return null;

  return (
    <div
      style={{
        position: 'fixed',
        top: 0,
        right: 0,
        bottom: 0,
        width: '420px',
        maxWidth: '100vw',
        backgroundColor: '#0a1711',
        borderLeft: '1px solid #26362e',
        boxShadow: '-8px 0 32px rgba(0, 0, 0, 0.65)',
        zIndex: 1000,
        display: 'flex',
        flexDirection: 'column',
        animation: 'slideIn 0.2s cubic-bezier(0.16, 1, 0.3, 1)'
      }}
    >
      {/* Header */}
      <div
        style={{
          padding: '16px 20px',
          borderBottom: '1px solid #1c2b23',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          backgroundColor: '#06110c'
        }}
      >
        <div>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: '10px', letterSpacing: '0.12em', color: '#8f9a92', textTransform: 'uppercase' }}>
            RESEARCH COPILOT // COPILOT ENGINE
          </div>
          <div style={{ fontSize: '15px', fontWeight: 600, color: '#f1eae1' }}>
            Quantitative Analyst Assistant
          </div>
        </div>

        <button
          onClick={onClose}
          style={{
            fontSize: '18px',
            color: '#8f9a92',
            padding: '4px 8px',
            borderRadius: '2px',
            cursor: 'pointer'
          }}
          title="Close Panel"
        >
          ✕
        </button>
      </div>

      {/* Context Badge */}
      <div
        style={{
          padding: '8px 16px',
          backgroundColor: '#07140e',
          borderBottom: '1px solid #1c2b23',
          fontSize: '11px',
          fontFamily: 'var(--font-mono)',
          color: '#a9bdb1',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between'
        }}
      >
        <span>
          Context: <strong>{activeAsset}</strong> · {activeModel}
        </span>
        <span
          style={{
            padding: '1px 5px',
            borderRadius: '2px',
            backgroundColor: 'rgba(201, 161, 90, 0.15)',
            color: '#c9a15a',
            fontSize: '9px'
          }}
        >
          HEURISTIC RESEARCH MOCK
        </span>
      </div>

      {/* Message Stream */}
      <div
        style={{
          flex: 1,
          overflowY: 'auto',
          padding: '16px 20px',
          display: 'flex',
          flexDirection: 'column',
          gap: '16px'
        }}
      >
        {messages.map(msg => (
          <div
            key={msg.id}
            style={{
              display: 'flex',
              flexDirection: 'column',
              alignItems: msg.role === 'user' ? 'flex-end' : 'flex-start',
              gap: '4px'
            }}
          >
            <div
              style={{
                fontSize: '10px',
                fontFamily: 'var(--font-mono)',
                color: '#8f9a92',
                display: 'flex',
                gap: '8px'
              }}
            >
              <span>{msg.role === 'user' ? 'You' : 'Copilot'}</span>
              <span>{msg.timestamp}</span>
              {msg.isSimulated && (
                <span style={{ color: '#c9a15a' }}>[Simulated]</span>
              )}
            </div>

            <div
              style={{
                maxWidth: '92%',
                padding: '12px 14px',
                borderRadius: '4px',
                backgroundColor: msg.role === 'user' ? '#a31c1b' : '#06110c',
                color: '#f1eae1',
                border: msg.role === 'user' ? '1px solid #be2322' : '1px solid #26362e',
                fontSize: '13px',
                lineHeight: '1.45',
                whiteSpace: 'pre-line'
              }}
            >
              {msg.content}
            </div>

            {/* Suggested Prompts if returned */}
            {msg.suggestions && msg.suggestions.length > 0 && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', marginTop: '8px', width: '100%' }}>
                <span style={{ fontSize: '10px', fontFamily: 'var(--font-mono)', color: '#8f9a92' }}>
                  SUGGESTED EXPLORATIONS:
                </span>
                {msg.suggestions.map((s, idx) => (
                  <button
                    key={idx}
                    onClick={() => sendMessage(s)}
                    style={{
                      textAlign: 'left',
                      padding: '6px 10px',
                      backgroundColor: '#06110c',
                      border: '1px solid #1c2b23',
                      borderRadius: '3px',
                      color: '#a9bdb1',
                      fontSize: '11px',
                      fontFamily: 'var(--font-sans)',
                      cursor: 'pointer',
                      transition: 'border-color 0.15s ease'
                    }}
                  >
                    → {s}
                  </button>
                ))}
              </div>
            )}
          </div>
        ))}

        {isLoading && (
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: '#a9bdb1', fontSize: '12px', fontFamily: 'var(--font-mono)' }}>
            <div style={{ width: '10px', height: '10px', border: '2px solid #a31c1b', borderTopColor: 'transparent', borderRadius: '50%', animation: 'spin 0.8s linear infinite' }} />
            Evaluating time-series & regime dynamics...
          </div>
        )}

        {error && (
          <div style={{ padding: '8px 12px', backgroundColor: '#170c0c', border: '1px solid #a31c1b', color: '#f1eae1', fontSize: '11px', borderRadius: '3px' }}>
            {error}
          </div>
        )}
      </div>

      {/* Input Area */}
      <div style={{ padding: '14px 16px', borderTop: '1px solid #1c2b23', backgroundColor: '#06110c' }}>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            sendMessage();
          }}
          style={{ display: 'flex', gap: '8px' }}
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask regarding forecast, regime, or risk..."
            disabled={isLoading}
            style={{
              flex: 1,
              padding: '8px 12px',
              backgroundColor: '#0a1711',
              border: '1px solid #26362e',
              color: '#f1eae1',
              borderRadius: '3px',
              fontSize: '12px'
            }}
          />
          <button
            type="submit"
            disabled={!input.trim() || isLoading}
            style={{
              padding: '8px 14px',
              backgroundColor: input.trim() ? '#a31c1b' : '#26362e',
              color: '#f1eae1',
              borderRadius: '3px',
              fontSize: '11px',
              fontFamily: 'var(--font-mono)',
              fontWeight: 600,
              cursor: input.trim() ? 'pointer' : 'not-allowed'
            }}
          >
            SEND
          </button>
        </form>
        <div style={{ fontSize: '9px', color: '#8f9a92', marginTop: '6px', textAlign: 'center' }}>
          * Outputs are generated from local quantitative research rules. Connect live LLM endpoint in Settings.
        </div>
      </div>
    </div>
  );
};
