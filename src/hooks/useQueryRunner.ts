import { useCallback, useRef, useState } from 'react';
import { ApiError, QueryCancelled, api, newRequestId } from '../api/client';
import { QueryExecutionResult } from '../types/resident';

/** How one question ended. */
export type RunOutcome =
  | { kind: 'answered'; result: QueryExecutionResult }
  | { kind: 'stopped' }
  | { kind: 'failed'; message: string };

interface ActiveRun {
  requestId: string;
  controller: AbortController;
}

/**
 * Runs one question at a time and lets the user stop it.
 *
 * stop(): asks the server to stop THIS question (by its request id) and waits for the answer:
 *   • "cancelled" / "unknown" → the wait in the browser ends at once (the run resolves as "stopped");
 *   • "finished" → too late: the answer is already on its way, so the run keeps waiting and resolves as "answered";
 *   • the stop request fails (network) → the wait ends anyway; the server also stops on the disconnect.
 * A response for a question that is no longer the active one never changes the state of a newer one.
 */
export function useQueryRunner(sessionId: string | undefined) {
  const [running, setRunning] = useState(false);
  const [stopping, setStopping] = useState(false);
  const active = useRef<ActiveRun | null>(null);

  const run = useCallback(
    async (text: string): Promise<RunOutcome> => {
      const current: ActiveRun = { requestId: newRequestId(), controller: new AbortController() };
      active.current = current;
      setRunning(true);
      setStopping(false);
      try {
        const result = await api.query(text, current.requestId, sessionId, current.controller.signal);
        return { kind: 'answered', result };
      } catch (err) {
        if (err instanceof QueryCancelled) return { kind: 'stopped' };
        return { kind: 'failed', message: err instanceof ApiError ? err.message : 'Something went wrong. Please try again.' };
      } finally {
        if (active.current === current) {
          active.current = null;
          setRunning(false);
          setStopping(false);
        }
      }
    },
    [sessionId]
  );

  const stop = useCallback(async () => {
    const current = active.current;
    if (!current || current.controller.signal.aborted) return;
    setStopping(true);
    try {
      const { state } = await api.cancelQuery(current.requestId);
      if (state === 'finished') return; // the answer arrives through the pending request
    } catch {
      /* the stop request failed: end the wait anyway (the server also stops when the request is dropped) */
    }
    current.controller.abort();
  }, []);

  return { running, stopping, run, stop };
}
