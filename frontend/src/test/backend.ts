// Test-only fake of the FastAPI backend.
//
// Tests install real response bodies (see ./fixtures) against the client's
// fetch so component tests exercise the same transport, envelope handling and
// error paths as production. Nothing here is imported by application code.

import { vi } from 'vitest';

export interface FakeRequest {
  method: string;
  path: string;
  body: unknown;
}

type RouteResult = { status?: number; body: unknown };
type Route = (request: FakeRequest) => RouteResult;

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

/**
 * Installs a fetch stub. Routes are keyed by `"METHOD /path"`; the query string
 * is ignored so `/api/reports/1?horizonDays=30` matches `/api/reports/1`.
 */
export function installBackend(routes: Record<string, Route>) {
  const calls: FakeRequest[] = [];

  const fetchMock = vi.fn(async (input: string | URL | Request, init: RequestInit = {}) => {
    const rawUrl = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
    const parsed = new URL(rawUrl);
    const request: FakeRequest = {
      method: (init.method ?? 'GET').toUpperCase(),
      path: parsed.pathname,
      body: init.body ? JSON.parse(String(init.body)) : null,
    };
    calls.push(request);

    const route = routes[`${request.method} ${request.path}`];
    if (!route) {
      return jsonResponse(
        { error: { code: 'not_found', message: `No test fixture for ${request.method} ${request.path}` } },
        404,
      );
    }
    const result = route(request);
    return jsonResponse(result.body, result.status ?? 200);
  });

  vi.stubGlobal('fetch', fetchMock);
  return { fetchMock, calls };
}

/** Fails every request as an unreachable backend, like a stopped server. */
export function installOfflineBackend() {
  const fetchMock = vi.fn().mockRejectedValue(new TypeError('fetch failed'));
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

export function failure(code: string, message: string, status = 500): Route {
  return () => ({ status, body: { error: { code, message } } });
}

export function ok(body: unknown): Route {
  return () => ({ body });
}
