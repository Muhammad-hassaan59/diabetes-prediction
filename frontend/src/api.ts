import type { Metadata, Prediction } from "./types";
const base = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(
    message: string,
    public fields: { field: string; message: string }[] = [],
    public retryable = false,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${base}${path}`, { ...init, cache: "no-store" });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError")
      throw error;
    throw new ApiError(
      "The service could not be reached. Check your connection and try again.",
      [],
      true,
    );
  }
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new ApiError(
      response.status === 422
        ? "Check the highlighted answers."
        : response.status === 503
          ? "The model service is unavailable or busy. Please try again shortly."
          : "The request could not be completed. Please retry.",
      payload.error?.fields || [],
      response.status >= 500 && response.status < 600,
    );
  }
  return response.json() as Promise<T>;
}
function waitForRetry(delay: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    signal?.throwIfAborted();
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, delay);
    function onAbort() {
      clearTimeout(timer);
      reject(signal?.reason);
    }
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export async function fetchWithRetry<T>(
  operation: () => Promise<T>,
  signal?: AbortSignal,
): Promise<T> {
  for (let attempt = 1; ; attempt++) {
    signal?.throwIfAborted();
    try {
      return await operation();
    } catch (error) {
      if (!(error instanceof ApiError && error.retryable) || attempt === 5)
        throw error;
      await waitForRetry(500 * 2 ** (attempt - 1), signal);
    }
  }
}

export const api = {
  metadata: (signal?: AbortSignal) =>
    fetchWithRetry(() => request<Metadata>("/metadata", { signal }), signal),
  predict: (input: Record<string, number>, signal?: AbortSignal) =>
    request<Prediction>("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
      signal,
    }),
};
