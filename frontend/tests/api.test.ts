import { afterEach, expect, it, vi } from "vitest";
import { api } from "../src/api";
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});
it("serializes raw numeric JSON and uses a relative API path", async () => {
  const fetch = vi
    .fn()
    .mockResolvedValue({ ok: true, json: async () => ({ probability: 0.5 }) });
  vi.stubGlobal("fetch", fetch);
  await api.predict({ BMI: 25 });
  expect(fetch).toHaveBeenCalledWith(
    "/api/predict",
    expect.objectContaining({ body: '{"BMI":25}', cache: "no-store" }),
  );
});
it("gives actionable network and unavailable-service errors", async () => {
  vi.useFakeTimers();
  const fetch = vi.fn().mockRejectedValue(new TypeError("failed"));
  vi.stubGlobal("fetch", fetch);
  const networkError = expect(api.metadata()).rejects.toThrow(
    "could not be reached",
  );
  await vi.advanceTimersByTimeAsync(7500);
  await networkError;
  expect(fetch).toHaveBeenCalledTimes(5);

  fetch.mockClear().mockResolvedValue({
    ok: false,
    status: 503,
    json: async () => ({}),
  });
  const serviceError = expect(api.metadata()).rejects.toThrow(
    "unavailable or busy",
  );
  await vi.advanceTimersByTimeAsync(7500);
  await serviceError;
  expect(fetch).toHaveBeenCalledTimes(5);
});

it("returns a client error immediately", async () => {
  const fetch = vi.fn().mockResolvedValue({
    ok: false,
    status: 422,
    json: async () => ({}),
  });
  vi.stubGlobal("fetch", fetch);
  await expect(api.metadata()).rejects.toThrow(
    "Check the highlighted answers.",
  );
  expect(fetch).toHaveBeenCalledTimes(1);
});

it("cancels a pending metadata retry on abort", async () => {
  vi.useFakeTimers();
  const fetch = vi.fn().mockRejectedValue(new TypeError("failed"));
  vi.stubGlobal("fetch", fetch);
  const controller = new AbortController();
  const error = expect(api.metadata(controller.signal)).rejects.toMatchObject({
    name: "AbortError",
  });
  await vi.advanceTimersByTimeAsync(100);
  controller.abort();
  await error;
  await vi.advanceTimersByTimeAsync(7500);
  expect(fetch).toHaveBeenCalledTimes(1);
});
