import { CancelResponse, ConversationPage, QueryExecutionResult, ResidentRecord } from '../types/resident';

/** Thin client for the Python resident-query API (proxied to /api by Vite in development). */

export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

/** The question was stopped (by the user): not an error, never retried. */
export class QueryCancelled extends Error {
  constructor() {
    super('The question was stopped.');
  }
}

/**
 * The signed-in user's Cognito ACCESS token and facility. Sent with EVERY request; the backend passes them on to
 * snf_mcp, which verifies the token and checks the facility. Inside the Care App web the host app calls
 * setCredentials with its current (auto-refreshed) token and selected facility; the standalone page has dev fields.
 */
let credentials: { token: string; facilityId: string } | null = null;

export function setCredentials(token: string, facilityId: string): void {
  const t = token.trim().replace(/^Bearer\s+/i, '');
  credentials = t && facilityId.trim() ? { token: t, facilityId: facilityId.trim() } : null;
}

export function hasCredentials(): boolean {
  return credentials !== null;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  const signedIn: Record<string, string> = credentials
    ? { Authorization: `Bearer ${credentials.token}`, 'x-facility-id': credentials.facilityId }
    : {};
  try {
    res = await fetch(path, { ...init, headers: { 'Content-Type': 'application/json', ...signedIn, ...(init?.headers || {}) } });
  } catch {
    if (init?.signal?.aborted) throw new QueryCancelled();
    throw new ApiError('Cannot reach the server. Check that the backend is running.', 0);
  }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new ApiError(body.error || `Request failed (${res.status})`, res.status);
  return body as T;
}

export interface ApiMeta {
  totalResidents: number;
  llmEnabled: boolean;
  model: string | null;
  dataBrowserEnabled: boolean;
}

/** Wait `ms`, or end early with QueryCancelled when `signal` aborts. */
function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(new QueryCancelled());
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener('abort', () => {
      clearTimeout(timer);
      reject(new QueryCancelled());
    }, { once: true });
  });
}

/**
 * Send one message. `requestId` identifies the message: a retry sends the SAME id, so the server answers it once,
 * and it is the id a stop names (cancelQuery). 409 = the previous message is still being answered: retried a few
 * times with the same id. `signal` aborts the wait (and any retry) at once: QueryCancelled.
 * `sessionId` is only used when the server's conversation memory is off.
 */
async function sendQuery(query: string, requestId: string, sessionId?: string, signal?: AbortSignal): Promise<QueryExecutionResult> {
  const body = JSON.stringify({ query, request_id: requestId, ...(sessionId ? { session_id: sessionId } : {}) });
  for (let attempt = 0; ; attempt++) {
    try {
      const result = await request<QueryExecutionResult | { cancelled: true }>('/api/query', { method: 'POST', body, signal });
      if ('cancelled' in result && result.cancelled) throw new QueryCancelled(); // stopped on the server first
      return result as QueryExecutionResult;
    } catch (err) {
      const retriable = err instanceof ApiError && (err.status === 409 || (err.status === 0 && attempt === 0));
      if (!retriable || attempt >= 3) throw err;
      await sleep(1500 * (attempt + 1), signal);
    }
  }
}

/** Ask the server to stop the user's running question `requestId` (keepalive: still sent if the page closes). */
function cancelQuery(requestId: string): Promise<CancelResponse> {
  return request<CancelResponse>('/api/query/cancel', {
    method: 'POST',
    body: JSON.stringify({ request_id: requestId }),
    keepalive: true
  });
}

export const api = {
  query: sendQuery,
  cancelQuery,
  /** The user's ONE conversation (found by the server from the login): latest turns, or older than `before`. */
  conversation: (before?: number | null) =>
    request<ConversationPage>(`/api/conversation${before ? `?before=${before}` : ''}`),
  meta: () => request<ApiMeta>('/api/meta'),
  residents: () => request<{ residents: ResidentRecord[] }>('/api/residents')
};

function randomId(prefix: string): string {
  return typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? `${prefix}-${crypto.randomUUID()}`
    : `${prefix}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

/** A new id for one message (stays the same across its retries). */
export const newRequestId = () => randomId('req');

/** Follow-up context for one page view, used only when the server has no conversation memory. Nothing is stored. */
export const newSessionId = () => randomId('s');
